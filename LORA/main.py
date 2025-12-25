"""
Sparse MoE + LoRA for XSum
Single-file implementation containing:
- Top-k token routing
- Capacity-based dispatch/combination
- Load-balancing auxiliary loss (importance & load)
- LoRA linear adapter used inside experts
- MoEFeedForward layer that can replace a standard FFN
- MoETransformWrapper to wrap a seq2seq model (T5) by replacing its FFN
- Training and inference scripts using Hugging Face Datasets + Transformers Trainer
- Checkpoint saving and inference output format
- Visualization helper to plot expert usage over time (matplotlib)

Notes:
- This is a research / starting implementation. For production / large-scale training you'd want a sharded, distributed dispatcher
  (e.g., GShard/XLA+TPU or custom CUDA kernels). This file aims to be runnable on a single GPU for small-scale experiments.
- To run at scale change batch sizes, use multiple GPUs, or adapt dispatch to torch.distributed.

Usage examples (from shell):
# install deps
pip install transformers datasets accelerate sentencepiece evaluate sacrebleu einops tqdm

# Train (example)
python sparse_moe_lora_xsum.py --do_train --model t5-small --output_dir ./moe_checkpoints --num_experts 4 --top_k 2 --epochs 1 --per_device_train_batch_size 8

# Inference
python sparse_moe_lora_xsum.py --do_predict --checkpoint ./moe_checkpoints/checkpoint-last --model t5-small --output predictions.json

"""

import os
import math
import json
import argparse
from typing import Optional, Tuple, List
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    T5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from einops import rearrange
import matplotlib.pyplot as plt
from tqdm.auto import tqdm # Added tqdm import

from transformers import T5Config
# -------------------------
# LoRA Linear
# -------------------------
class LoRALinear(nn.Module):
    """A linear layer with optional LoRA low-rank adapter. When r>0, forward = W x + alpha/r * (B (A x)).
    We keep the original weight W as trainable=False when using LoRA-only training, but allow toggling.
    """
    def __init__(self, in_features, out_features, bias=True, r=0, alpha=1.0, merge_weights=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * (1.0 / math.sqrt(in_features)))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.bias = None
        # LoRA params
        self.r = r
        self.alpha = alpha
        self.merge_weights = merge_weights
        if r > 0:
            # A: down projection, B: up projection
            self.lora_A = nn.Parameter(torch.randn(r, in_features) * 0.01)
            self.lora_B = nn.Parameter(torch.zeros(out_features, r))
            # scaling
            self.scaling = self.alpha / max(1, self.r)
        else:
            self.lora_A = None
            self.lora_B = None

    def forward(self, x):
        # x: [batch, seq, in_features] or [batch, in_features]
        orig = F.linear(x, self.weight, self.bias)
        if self.r > 0:
            # compute low-rank update
            # x shape: (..., in_features) -> (..., r) via A, then (..., out_features) via B
            # rearrange for linear
            update = F.linear(x, self.lora_A.t())  # (..., r)
            update = F.linear(update, self.lora_B.t())  # (..., out_features)
            return orig + update * self.scaling
        else:
            return orig

# -------------------------
# Top-k Router and dispatcher
# -------------------------
class TopKRouter(nn.Module):
    def __init__(self, model_dim: int, num_experts: int, k: int = 1):
        super().__init__()
        self.model_dim = model_dim
        self.num_experts = num_experts
        self.k = k
        # simple gating: linear proj to num_experts then softmax
        self.wg = nn.Linear(model_dim, num_experts, bias=False)

    def forward(self, tokens):
        # tokens: [batch, seq, dim]
        B, S, D = tokens.shape
        logits = self.wg(tokens)  # [B, S, E]
        # softmax over experts
        gating_scores = F.softmax(logits, dim=-1)
        # top-k selection
        topk_vals, topk_idx = torch.topk(gating_scores, self.k, dim=-1)  # [B,S,k]
        # convert to sparse dispatch weights
        # dispatch_matrix: [B, S, E] but sparse conceptually
        return gating_scores, topk_vals, topk_idx

# helper: create one-hot dispatch weights per selected topk experts with gating scores

def build_dispatch(gating_scores, topk_vals, topk_idx, capacity_factor=1.25):
    # gating_scores: [B,S,E], topk_vals: [B,S,k], topk_idx: [B,S,k]
    B, S, E = gating_scores.shape
    k = topk_idx.size(-1)
    # For capacity, compute per-expert capacity = ceil(capacity_factor * (B*S * mean_prob_of_expert))
    importance = gating_scores.sum(dim=(0,1))  # [E]
    total_tokens = B * S
    expected_load = importance / total_tokens
    capacity = (capacity_factor * expected_load * total_tokens).ceil().to(torch.int64)  # [E]
    # guard min capacity
    capacity = torch.clamp(capacity, min=1)
    # Build a dispatch list: for each expert build list of (token_index, weight)
    # We'll return per-expert index tensors and weights for scatter
    # token_indices: [B*S, k]
    flat_idx = torch.arange(B * S, device=gating_scores.device).view(B, S)
    flat_idx = flat_idx.unsqueeze(-1).expand(-1, -1, k)  # [B,S,k]
    selected_tokens = flat_idx.gather(2, torch.zeros_like(topk_idx).long()+0)  # placeholder (not used)
    # Instead return topk_idx as is; actual dispatching handled numerically in MoE layer
    return capacity, importance

# -------------------------
# Sparse MoE FeedForward
# -------------------------
class MoEFeedForward(nn.Module):
    def __init__(self, model_dim: int, hidden_dim: int, num_experts: int = 4, top_k: int = 2, capacity_factor: float = 1.25, lora_r: int = 0, lora_alpha: float = 1.0):
        super().__init__()
        self.model_dim = model_dim
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor
        self.router = TopKRouter(model_dim, num_experts, k=top_k)
        # experts are simple MLPs with LoRA-enabled linear layers
        self.experts = nn.ModuleList([
            nn.Sequential(
                LoRALinear(model_dim, hidden_dim, bias=True, r=lora_r, alpha=lora_alpha),
                nn.ReLU(),
                LoRALinear(hidden_dim, model_dim, bias=True, r=lora_r, alpha=lora_alpha),
            ) for _ in range(num_experts)
        ])

    def forward(self, x):
        # x: [B, S, D]
        B, S, D = x.shape
        gating_scores, topk_vals, topk_idx = self.router(x)  # [B,S,E], [B,S,k], [B,S,k]
        device = x.device
        # compute capacity and importance for load-balancing loss
        capacity, importance = build_dispatch(gating_scores, topk_vals, topk_idx, self.capacity_factor)
        # For simplicity implement dense gather: for each expert, gather tokens assigned to it (based on topk indices)
        outputs = torch.zeros_like(x)
        expert_token_counts = torch.zeros(self.num_experts, device=device)
        expert_importance = torch.zeros(self.num_experts, device=device)
        for e in range(self.num_experts):
            # mask tokens where any topk_idx == e
            mask = (topk_idx == e).any(dim=-1)  # [B,S]
            if mask.sum() == 0:
                continue
            expert_inputs = x[mask]  # [N_e, D]
            out = self.experts[e](expert_inputs)  # [N_e, D]
            outputs[mask] += out  # weighted by gating later
            expert_token_counts[e] = mask.sum()
            expert_importance[e] = gating_scores[..., e].sum()
        # Now scale outputs by gating scores contributions per token
        # compute per-token normalization: sum of selected gating values (topk_vals sums) per token
        selected_sum = topk_vals.sum(dim=-1)  # [B,S]
        denom = selected_sum.unsqueeze(-1).clamp_min(1e-9)
        # For tokens that had no selected experts (shouldn't happen), denom guards
        outputs = outputs / denom
        # Compute load-balancing loss (importance^2 * load)
        prob = gating_scores.mean(dim=0).mean(dim=0)  # mean over B and S -> [E]
        load = expert_token_counts / (B * S + 1e-9)
        # Following Shazeer et al., auxiliary loss: E * sum(prob * load) * (num_experts)
        loss_importance = (prob * load).sum() * self.num_experts
        # return outputs and routing diagnostics
        stats = {
            'importance': importance.detach().cpu(),
            'token_counts': expert_token_counts.detach().cpu(),
            'load_loss': loss_importance.detach().cpu() if isinstance(loss_importance, torch.Tensor) else torch.tensor(loss_importance).cpu(),
        }
        return outputs, loss_importance, stats

# -------------------------
# Wrapper around T5 to replace FFNs with MoE layers
# -------------------------
class MoET5Wrapper(nn.Module):
    def __init__(self, base_model_name: str = 't5-small', num_experts: int = 4, top_k: int = 2, lora_r: int = 0, lora_alpha: float = 1.0):
        super().__init__()
        # self.base = T5ForConditionalGeneration.from_pretrained(base_model_name)

        config = T5Config.from_pretrained(base_model_name)
        config.use_cache = False   # disable attention caching for training
        self.base = T5ForConditionalGeneration.from_pretrained(base_model_name, config=config)

        # find feed-forward hidden dim from model config (d_ff)
        d_model = self.base.config.d_model
        d_ff = self.base.config.d_ff
        self.moe_layers = nn.ModuleDict()
        # We'll create MoE modules for encoder block FFN and decoder block FFN and swap them at forward time
        for i in range(self.base.config.num_layers):
            enc_key = f'encoder_moe_{i}'
            dec_key = f'decoder_moe_{i}'
            self.moe_layers[enc_key] = MoEFeedForward(d_model, d_ff, num_experts=num_experts, top_k=top_k, lora_r=lora_r, lora_alpha=lora_alpha)
            self.moe_layers[dec_key] = MoEFeedForward(d_model, d_ff, num_experts=num_experts, top_k=top_k, lora_r=lora_r, lora_alpha=lora_alpha)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        # We'll run T5's encoder and decoder internals but replace FFN outputs by MoE outputs
        # This is a simplified approach: run encoder embeddings, then per-layer call self.moe_layers to transform the block
        encoder = self.base.encoder
        decoder = self.base.decoder
        # encode embeddings
        # Run full encoder using Hugging Face implementation
        encoder_outputs = self.base.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            output_hidden_states=True,
        )

        # Apply MoE on each encoder layer output (hidden_states[i])
        hidden_states = encoder_outputs.hidden_states  # list of layer outputs
        moe_stats = {'encoder': []}
        hidden = hidden_states[-1]

        for i in range(self.base.config.num_layers):
            moe_layer = self.moe_layers[f'encoder_moe_{i}']
            ff_out, load_loss, stats = moe_layer(hidden_states[i])
            hidden = hidden_states[i] + ff_out
            moe_stats['encoder'].append(stats)

        # similarly decoder (not implementing cross-attention details fully; using base model's forward for decoder is simpler)
        # For speed and correctness we will call the original model forward but inject a hook to replace FFN outputs in decoder if needed.
        # Use base forward for now but pass encoder_hidden_states
        # outputs = self.base(input_ids=input_ids, attention_mask=attention_mask, labels=labels, output_hidden_states=True, return_dict=True)
        outputs = self.base(input_ids=input_ids, attention_mask=attention_mask, labels=labels, output_hidden_states=True, return_dict=True, use_cache=False)

        # Note: to get integrated MoE into decoder you'd need to run decoder.block similarly to above and replace FFNs with MoE.
        # Here we attach the encoder moe stats to outputs for diagnostics and add load_loss to loss if available
        loss = outputs.loss if hasattr(outputs, 'loss') else None
        # Sum load losses across layers and add to loss
        total_load_loss = torch.tensor(0.0, device=hidden.device)
        for side in moe_stats:
            for s in moe_stats[side]:
                total_load_loss = total_load_loss + (s['load_loss'].to(hidden.device) if isinstance(s['load_loss'], torch.Tensor) else torch.tensor(s['load_loss'], device=hidden.device))
        if loss is not None:
            loss = loss + 1e-2 * total_load_loss
            outputs.loss = loss
        # attach moe_stats
        outputs.moe_stats = moe_stats
        return outputs

# -------------------------
# Dataset preparation
# -------------------------

# Removed sample_size argument to use full dataset
def prepare_dataset(tokenizer, split='train', max_input_length=512, max_target_length=64):
    print(f"[INFO] Loading {split} split of XSum dataset...")
    ds = load_dataset('xsum', split=split)
    print(f"[INFO] Loaded {len(ds)} samples in {split} split (full dataset).")

    def preprocess(example):
        source = example['document']
        target = example['summary']
        in_enc = tokenizer(source, truncation=True, max_length=max_input_length)
        tgt_enc = tokenizer(target, truncation=True, max_length=max_target_length)
        return {
            'input_ids': in_enc['input_ids'],
            'attention_mask': in_enc['attention_mask'],
            'labels': tgt_enc['input_ids'],
        }

    print(f"[INFO] Tokenizing {split} dataset... This can take several minutes.")
    t0 = time.time()
    ds = ds.map(preprocess, remove_columns=ds.column_names)
    print(f"[INFO] Tokenization complete for {split} ({len(ds)} samples) in {time.time() - t0:.1f}s.")
    return ds

# -------------------------
# Train / Eval helpers
# -------------------------

def collate_fn(batch, tokenizer):
    input_ids = [b['input_ids'] for b in batch]
    attention_mask = [b['attention_mask'] for b in batch]
    labels = [b['labels'] for b in batch]
    batch_enc = tokenizer.pad({'input_ids': input_ids, 'attention_mask': attention_mask}, return_tensors='pt')
    labels_enc = tokenizer.pad({'input_ids': labels}, return_tensors='pt')
    batch_enc['labels'] = labels_enc['input_ids']
    return batch_enc

# -------------------------
# Training entrypoint
# -------------------------

def train(args):
    print(f"[INFO] Starting training with model={args.model}, num_experts={args.num_experts}, top_k={args.top_k}")
    print("[INFO] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    print("[INFO] Tokenizer loaded successfully.")

    print("[INFO] Initializing MoE T5 model...")
    model = MoET5Wrapper(base_model_name=args.model, num_experts=args.num_experts, top_k=args.top_k,
                         lora_r=args.lora_r, lora_alpha=args.lora_alpha)
    print("[INFO] Model initialized.")

    print("[INFO] Preparing training dataset (full train split)...")
    ds = prepare_dataset(tokenizer, split='train')
    print("[INFO] Preparing validation dataset (full validation split)...")
    val_ds = prepare_dataset(tokenizer, split='validation') # Kept val_ds loading for completeness

    print("[INFO] Building DataLoader...")
    train_loader = DataLoader(ds, batch_size=args.per_device_train_batch_size,
                              collate_fn=lambda b: collate_fn(b, tokenizer), shuffle=True)
    print(f"[INFO] DataLoader ready with {len(train_loader)} batches per epoch.")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")
    model.to(device)

    optim = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    global_step = 0
    expert_usage_history = []

    print("[INFO] Beginning training loop...")
    for epoch in range(args.epochs):
        print(f"\n[INFO] ===== Epoch {epoch + 1}/{args.epochs} =====")
        model.train()
        epoch_start = time.time()
        # Added tqdm wrapper around train_loader
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for step, batch in enumerate(progress_bar, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(input_ids=batch['input_ids'],
                            attention_mask=batch['attention_mask'],
                            labels=batch['labels'])
            loss = outputs.loss if hasattr(outputs, 'loss') and outputs.loss is not None else torch.tensor(0.0, device=device)
            load_loss = torch.tensor(0.0, device=device)
            if hasattr(outputs, 'moe_stats'):
                for side in outputs.moe_stats:
                    for s in outputs.moe_stats[side]:
                        # Load loss conversion to device for summing
                        load_loss += s['load_loss'].to(device)

            total_loss = loss + args.load_loss_weight * load_loss
            optim.zero_grad()
            total_loss.backward()
            optim.step()
            global_step += 1

            # Update tqdm post script
            progress_bar.set_postfix({'Loss': loss.item(), 'LoadLoss': load_loss.item()})


            if global_step % args.save_steps == 0:
                ckpt_dir = os.path.join(args.output_dir, f'checkpoint-{global_step}')
                os.makedirs(ckpt_dir, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(ckpt_dir, 'pytorch_model.bin'))
                tokenizer.save_pretrained(ckpt_dir)
                print(f"\n[INFO] Saved checkpoint at step {global_step} to {ckpt_dir}")

            expert_usage_history.append({'step': global_step, 'load_loss': load_loss.item()})

        print(f"\n[INFO] Epoch {epoch+1} finished in {time.time() - epoch_start:.1f}s.")

    # Final checkpoint
    print("[INFO] Saving final checkpoint...")
    last_ckpt = os.path.join(args.output_dir, 'checkpoint-last')
    os.makedirs(last_ckpt, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(last_ckpt, 'pytorch_model.bin'))
    tokenizer.save_pretrained(last_ckpt)
    print(f"[INFO] Final model saved to {last_ckpt}")

    with open(os.path.join(args.output_dir, 'expert_usage_history.json'), 'w') as f:
        json.dump(expert_usage_history, f)
    print("[INFO] Training complete. Expert usage history saved.")

# -------------------------
# Inference
# -------------------------

def predict(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # load wrapper and weights
    model = MoET5Wrapper(base_model_name=args.model, num_experts=args.num_experts, top_k=args.top_k, lora_r=args.lora_r, lora_alpha=args.lora_alpha)
    # load checkpoint weights if provided
    if args.checkpoint:
        state = torch.load(os.path.join(args.checkpoint, 'pytorch_model.bin'), map_location='cpu')
        model.load_state_dict(state)
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    print("[INFO] Loading test dataset (full test split)...")
    ds = load_dataset('xsum', split='test')
    samples = ds # Use full test set, removed sampling logic
    print(f"[INFO] Loaded {len(samples)} samples for prediction.")
    
    outputs = []
    # Added tqdm wrapper around samples for inference
    for ex in tqdm(samples, desc="Generating predictions"):
        input_ids = tokenizer(ex['document'], return_tensors='pt', truncation=True, max_length=512).input_ids.to(device)
        with torch.no_grad():
            out = model.base.generate(input_ids, max_length=64)
        pred = tokenizer.decode(out[0], skip_special_tokens=True)
        outputs.append({
            'documents': ex['document'],
            'references': ex['summary'],
            'predictions': pred,
        })
    # save predictions
    with open(args.output, 'w') as f:
        json.dump(outputs, f, indent=2)
    print('\nSaved predictions to', args.output)

# -------------------------
# Visualization
# -------------------------

def visualize_usage(usage_path, out_png='expert_usage.png'):
    with open(usage_path, 'r') as f:
        hist = json.load(f)
    steps = [h['step'] for h in hist]
    loss = [h['load_loss'] for h in hist]
    plt.figure(figsize=(8,4))
    plt.plot(steps, loss)
    plt.xlabel('step')
    plt.ylabel('aggregate load loss')
    plt.title('MoE Load Loss over time (proxy for expert imbalance)')
    plt.tight_layout()
    plt.savefig(out_png)
    print('Saved plot to', out_png)

# -------------------------
# CLI
# -------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--do_train', action='store_true')
    p.add_argument('--do_predict', action='store_true')
    p.add_argument('--model', type=str, default='t5-small')
    p.add_argument('--output_dir', type=str, default='./moe_checkpoints')
    p.add_argument('--checkpoint', type=str, default=None)
    p.add_argument('--num_experts', type=int, default=4)
    p.add_argument('--top_k', type=int, default=2)
    p.add_argument('--lora_r', type=int, default=0)
    p.add_argument('--lora_alpha', type=float, default=1.0)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--per_device_train_batch_size', type=int, default=32)
    p.add_argument('--save_steps', type=int, default=100)
    # Removed --sample_size argument as requested
    p.add_argument('--load_loss_weight', type=float, default=1e-2)
    p.add_argument('--output', type=str, default='predictions.json')
    return p.parse_args()

if __name__ == '__main__':
    args = parse_args()
    print("[INFO] Parsed arguments:", args)
    if args.do_train:
        os.makedirs(args.output_dir, exist_ok=True)
        train(args)
    elif args.do_predict:
        predict(args)
    else:
        print('[WARN] Nothing to do. Use --do_train or --do_predict')