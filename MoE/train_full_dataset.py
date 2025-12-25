import torch as th
import torch.nn as tnn
from torch.utils.data import DataLoader as DataLoad, Dataset as TensorDataset
from torch.cuda.amp import autocast, GradScaler
from transformers import AutoTokenizer as Tokenizer, DataCollatorWithPadding
from datasets import load_dataset as fetch_data
import numpy as np
from tqdm import tqdm as progress_bar
import argparse as ap
import os
import json
from moe_transformer import MixtureOfExpertsTransformer # Renamed import
import gc
from dataclasses import dataclass
from typing import Dict, List

@dataclass
class SequenceBatchCollator:
    """Custom data collator for sequence-to-sequence tasks with dynamic padding"""
    token_processor: Tokenizer
    pad_flag: bool = True
    max_source_length: int = 256
    max_target_length: int = 48
    
    def __call__(self, features_list: List[Dict]) -> Dict[str, th.Tensor]:
        # Separate input and label features
        source_inputs = [{'input_ids': f['source_ids'], 'attention_mask': f['source_mask']} for f in features_list]
        target_inputs = [{'input_ids': f['target_ids'], 'attention_mask': f['target_mask']} for f in features_list]
        
        # Pad source sequences
        source_batch = self.token_processor.pad(
            source_inputs,
            padding=True,
            max_length=self.max_source_length,
            return_tensors='pt'
        )
        
        # Pad target sequences
        target_batch = self.token_processor.pad(
            target_inputs,
            padding=True,
            max_length=self.max_target_length,
            return_tensors='pt'
        )
        
        return {
            'source_ids': source_batch['input_ids'],
            'source_mask': source_batch['attention_mask'],
            'target_ids': target_batch['input_ids'],
            'target_mask': target_batch['attention_mask']
        }


class TokenizedCorpus(TensorDataset):
    """Dataset that tokenizes and caches Seq2Seq data for efficient loading"""
    def __init__(self, data_partition, token_processor, max_source_length=256, max_target_length=48, max_samples_limit=None):
        self.token_processor = token_processor
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        
        # Apply dataset size limit
        if max_samples_limit:
            data_partition = data_partition.select(range(min(max_samples_limit, len(data_partition))))
        
        print(f"Preparing {len(data_partition)} examples...")
        self.cached_data = []
        
        # Process in chunks to leverage batch tokenization speed
        chunk_size = 1000
        for i in progress_bar(range(0, len(data_partition), chunk_size), desc="Tokenizing Chunks"):
            chunk = data_partition[i:min(i + chunk_size, len(data_partition))]
            
            # Tokenize source documents
            source_encoded = token_processor(
                chunk['document'],
                max_length=max_source_length,
                truncation=True,
                return_attention_mask=True
            )
            
            # Tokenize target summaries
            target_encoded = token_processor(
                chunk['summary'],
                max_length=max_target_length,
                truncation=True,
                return_attention_mask=True
            )
            
            # Store processed data items
            for j in range(len(chunk['document'])):
                self.cached_data.append({
                    'source_ids': source_encoded['input_ids'][j],
                    'source_mask': source_encoded['attention_mask'][j],
                    'target_ids': target_encoded['input_ids'][j],
                    'target_mask': target_encoded['attention_mask'][j]
                })
        
        print(f"Preparation complete! {len(self.cached_data)} items stored.")
    
    def __len__(self):
        return len(self.cached_data)
    
    def __getitem__(self, index):
        return self.cached_data[index]


def compute_padding_mask(attn_mask_tensor):
    """Generates a boolean key padding mask from an attention mask (0 -> True)"""
    return attn_mask_tensor == 0


def cleanup_gpu():
    """Forces garbage collection and clears CUDA cache"""
    gc.collect()
    th.cuda.empty_cache()


def execute_training_step(model_nn, data_loader, optim, schd, scaler, compute_device, 
                          lb_scale=0.01, clip_value=1.0, grad_accum_steps=1,
                          current_epoch=0):
    """Optimized training routine for a single epoch."""
    model_nn.train()
    total_loss_accum = 0.0
    total_lm_loss_accum = 0.0
    total_lb_loss_accum = 0.0
    batch_counter = 0
    
    optim.zero_grad()
    
    # Progress bar setup
    p_bar = progress_bar(
        data_loader, 
        desc=f"Cycle {current_epoch+1} [Optimize]",
        total=len(data_loader),
        bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}'
    )
    
    for b_idx, batch_data in enumerate(p_bar):
        # Data transfer to device
        src_ids = batch_data['source_ids'].to(compute_device)
        src_mask = batch_data['source_mask'].to(compute_device)
        tgt_ids = batch_data['target_ids'].to(compute_device)
        tgt_mask = batch_data['target_mask'].to(compute_device)
        
        # Prepare decoder input (shift right) and labels
        dec_in_ids = tgt_ids[:, :-1]
        dec_mask = tgt_mask[:, :-1]
        labels = tgt_ids[:, 1:]
        
        # Generate padding masks for Transformer layers
        src_pad_mask = compute_padding_mask(src_mask)
        tgt_pad_mask = compute_padding_mask(dec_mask)
        
        # Forward pass using mixed precision
        with autocast():
            logits, lb_term = model_nn(
                src_ids,
                dec_in_ids,
                src_key_padding_mask=src_pad_mask,
                tgt_key_padding_mask=tgt_pad_mask
            )
            
            # Language Modeling (Cross Entropy) Loss
            lm_loss = tnn.CrossEntropyLoss(ignore_index=model_nn.padding_token_id)(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1)
            )
            
            # Combine losses
            current_loss = lm_loss
            if lb_term is not None and model_nn.use_load_balancing:
                current_loss = current_loss + lb_scale * lb_term
            
            # Scale loss for accumulation
            current_loss = current_loss / grad_accum_steps
        
        # Backward pass
        scaler.scale(current_loss).backward()
        
        # Optimization step
        if (b_idx + 1) % grad_accum_steps == 0:
            # Unscale gradients before clipping
            scaler.unscale_(optim)
            
            # Gradient clipping
            tnn.utils.clip_grad_norm_(model_nn.parameters(), clip_value)
            
            # Update parameters and scaler
            scaler.step(optim)
            scaler.update()
            optim.zero_grad()
            
            if schd is not None:
                schd.step()
        
        # Accumulate metrics
        total_loss_accum += current_loss.item() * grad_accum_steps
        total_lm_loss_accum += lm_loss.item()
        if lb_term is not None:
            total_lb_loss_accum += lb_term.item()
        batch_counter += 1
        
        # Update progress bar
        p_bar.set_postfix({
            'total_loss': f"{current_loss.item() * grad_accum_steps:.4f}",
            'lm_loss': f"{lm_loss.item():.4f}",
            'lb_loss': f"{lb_term.item() if lb_term is not None else 0.0:.4f}",
            'rate': f"{optim.param_groups[0]['lr']:.2e}"
        })
        
        # Periodic memory cleanup
        if b_idx % 100 == 0 and b_idx > 0:
            cleanup_gpu()
        
        # Explicit tensor deletion (memory optimization)
        del src_ids, src_mask, tgt_ids, tgt_mask, dec_in_ids, dec_mask, labels, logits, current_loss, lm_loss
        if lb_term is not None:
            del lb_term
    
    # Calculate averages
    if batch_counter > 0:
        avg_loss = total_loss_accum / batch_counter
        avg_lm_loss = total_lm_loss_accum / batch_counter
        avg_lb_loss = total_lb_loss_accum / batch_counter
    else:
        avg_loss, avg_lm_loss, avg_lb_loss = 0, 0, 0
    
    return avg_loss, avg_lm_loss, avg_lb_loss


def assess_performance(model_nn, data_loader, compute_device):
    """Optimized validation routine."""
    model_nn.eval()
    total_val_loss = 0.0
    batch_counter = 0
    
    with th.no_grad():
        p_bar = progress_bar(
            data_loader, 
            desc="Evaluation",
            total=len(data_loader),
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}'
        )
        
        for b_idx, batch_data in enumerate(p_bar):
            # Data transfer
            src_ids = batch_data['source_ids'].to(compute_device)
            src_mask = batch_data['source_mask'].to(compute_device)
            tgt_ids = batch_data['target_ids'].to(compute_device)
            # tgt_mask = batch_data['target_mask'].to(compute_device) # Unused
            
            # Prepare decoder input and labels
            dec_in_ids = tgt_ids[:, :-1]
            # dec_mask = tgt_mask[:, :-1] # Unused
            labels = tgt_ids[:, 1:]
            
            # Generate padding masks
            src_pad_mask = compute_padding_mask(src_mask)
            # tgt_pad_mask = compute_padding_mask(dec_mask) # Unused
            
            # Forward pass with mixed precision
            with autocast():
                logits, _ = model_nn(
                    src_ids,
                    dec_in_ids,
                    src_key_padding_mask=src_pad_mask,
                    # tgt_key_padding_mask=tgt_pad_mask # Note: mask not passed to validation/inference
                )
                
                # Compute loss
                loss = tnn.CrossEntropyLoss(ignore_index=model_nn.padding_token_id)(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1)
                )
            
            total_val_loss += loss.item()
            batch_counter += 1
            
            # Update progress bar
            p_bar.set_postfix({'validation_loss': f"{loss.item():.4f}"})
            
            # Periodic cleanup
            if b_idx % 50 == 0 and b_idx > 0:
                cleanup_gpu()
            
            # Explicit tensor deletion
            del src_ids, src_mask, tgt_ids, dec_in_ids, labels, logits, loss
    
    avg_loss = total_val_loss / batch_counter if batch_counter > 0 else 0
    return avg_loss


def initialize_and_run(config):
    """Master function for setup and execution of the training job."""
    
    # Set up environment
    compute_device = th.device('cuda' if th.cuda.is_available() else 'cpu')
    th.manual_seed(config.seed)
    np.random.seed(config.seed)
    if th.cuda.is_available(): 
        th.cuda.manual_seed_all(config.seed)
    
    print(f"Compute backend: {compute_device}")
    if th.cuda.is_available():
        print(f"GPU device: {th.cuda.get_device_name(0)}")
        print(f"VRAM capacity: {th.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Load Tokenizer
    print("\nLoading text processor...")
    token_processor = Tokenizer.from_pretrained('facebook/bart-base')
    if token_processor.pad_token is None: 
        token_processor.pad_token = token_processor.eos_token
    
    # Data Preparation
    print("\nFetching data partitions (XSum)...")
    dataset_raw = fetch_data('xsum')
    
    # Create tokenized dataset objects
    train_corpus = TokenizedCorpus(
        dataset_raw['train'], 
        token_processor, 
        config.max_src_len, 
        config.max_tgt_len,
        max_samples_limit=config.max_train_samples
    )
    
    val_corpus = TokenizedCorpus(
        dataset_raw['validation'], 
        token_processor, 
        config.max_src_len, 
        config.max_tgt_len,
        max_samples_limit=config.max_val_samples
    )
    
    # Create batch collator
    batch_collator = SequenceBatchCollator(
        token_processor=token_processor,
        max_source_length=config.max_src_len,
        max_target_length=config.max_tgt_len
    )
    
    # Create DataLoaders
    train_data_loader = DataLoad(
        train_corpus, 
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=batch_collator,
        num_workers=config.num_workers,
        pin_memory=True,
        persistent_workers=config.num_workers > 0
    )
    
    val_data_loader = DataLoad(
        val_corpus, 
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=batch_collator,
        num_workers=config.num_workers,
        pin_memory=True,
        persistent_workers=config.num_workers > 0
    )
    
    print(f"\nDataLoader metrics:")
    print(f"  Train: {len(train_corpus)} samples, {len(train_data_loader)} batches")
    print(f"  Validation: {len(val_corpus)} samples, {len(val_data_loader)} batches")
    
    # Model Initialization
    print("\nInstantiating Mixture of Experts Transformer...")
    model_instance = MixtureOfExpertsTransformer(
        vocabulary_size=token_processor.vocab_size,
        model_dim=config.d_model,
        n_heads=config.nhead,
        n_enc_layers=config.num_encoder_layers,
        n_dec_layers=config.num_decoder_layers,
        ffn_dim=config.d_ff,
        num_experts=config.num_experts,
        top_k=config.top_k,
        router_type=config.router_type,
        dropout=config.dropout,
        max_seq_len=config.max_src_len,
        use_load_balancing=config.use_load_balancing,
        pad_id=token_processor.pad_token_id,
        attention_type=config.attention_type,
        n_kv_groups=config.n_kv_heads
    ).to(compute_device)
    
    total_params = sum(p.numel() for p in model_instance.parameters())
    trainable_params = sum(p.numel() for p in model_instance.parameters() if p.requires_grad)
    print(f"Total model parameters: {total_params:,}")
    print(f"Active trainable parameters: {trainable_params:,}")

    # Optimizer, Scheduler, Scaler Setup
    optim = th.optim.AdamW(
        model_instance.parameters(), 
        lr=config.learning_rate, 
        weight_decay=config.weight_decay
    )
    
    scaler = GradScaler()
    
    # Compute schedule steps
    steps_per_cycle = len(train_data_loader) // config.gradient_accumulation_steps
    total_steps = steps_per_cycle * config.num_epochs
    
    schd = th.optim.lr_scheduler.OneCycleLR(
        optim, 
        max_lr=config.learning_rate, 
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy='cos'
    )
    
    print(f"\nOptimization schedule:")
    print(f"  Accumulation steps: {config.gradient_accumulation_steps}")
    print(f"  Steps per training cycle: {steps_per_cycle}")
    print(f"  Total optimization steps: {total_steps}")

    # Training state initialization
    current_cycle = 0
    best_loss_on_eval = float('inf')
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Resume from checkpoint
    if config.resume_from:
        print(f"\nLoading saved state from: {config.resume_from}")
        saved_state = th.load(config.resume_from)
        model_instance.load_state_dict(saved_state['model_state_dict'])
        optim.load_state_dict(saved_state['optimizer_state_dict'])
        schd.load_state_dict(saved_state['scheduler_state_dict'])
        current_cycle = saved_state['epoch'] + 1
        best_loss_on_eval = saved_state.get('best_val_loss', float('inf'))
        print(f"Resumed from training cycle {current_cycle}")

    # Main Training Loop
    print("\n" + "="*80)
    print("COMMENCING TRAINING EXECUTION")
    print("="*80 + "\n")
    
    for cycle in range(current_cycle, config.num_epochs):
        print(f"\n{'='*80}")
        print(f"Training Cycle {cycle + 1}/{config.num_epochs}")
        print(f"{'='*80}\n")
        
        # Execute training
        train_loss, train_lm_loss, train_lb_loss = execute_training_step(
            model_instance, train_data_loader, optim, schd, scaler, compute_device,
            config.load_balance_weight, config.grad_clip, config.gradient_accumulation_steps, cycle
        )
        
        cleanup_gpu()
        
        # Execute validation
        val_loss = assess_performance(model_instance, val_data_loader, compute_device)
        
        print(f"\nCycle {cycle + 1} Summary:")
        print(f"  Average Train Loss: {train_loss:.4f} (LM: {train_lm_loss:.4f}, LB: {train_lb_loss:.4f})")
        print(f"  Average Validation Loss: {val_loss:.4f}")
        
        # Checkpoint Saving Logic
        lb_tag = "LB_Active" if config.use_load_balancing else "LB_Inactive"
        config_id = f"{config.router_type}_{lb_tag}_{config.attention_type}"
        
        current_state = {
            'epoch': cycle,
            'model_state_dict': model_instance.state_dict(),
            'optimizer_state_dict': optim.state_dict(),
            'scheduler_state_dict': schd.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'best_val_loss': best_loss_on_eval,
            'args': vars(config)
        }
        
        # Save most recent state
        latest_path = os.path.join(config.output_dir, f'recent_state_{config_id}.pt')
        th.save(current_state, latest_path)
        
        # Save best model based on validation loss
        if val_loss < best_loss_on_eval:
            best_loss_on_eval = val_loss
            best_path = os.path.join(config.output_dir, f'optimal_model_{config_id}.pt')
            th.save(current_state, best_path)
            print(f"✓ New best model state saved! (Validation Loss: {val_loss:.4f})")
        
        cleanup_gpu()

    print("\n" + "="*80)
    print("TRAINING PROCESS ENDED!")
    print("="*80)
    print(f"Overall optimal validation loss: {best_loss_on_eval:.4f}")


if __name__ == '__main__':
    parser = ap.ArgumentParser(description='Mixture of Experts Transformer Training Utility')
    
    # Model architecture parameters
    parser.add_argument('--d_model', type=int, default=256, help='Dimensionality of model embeddings')
    parser.add_argument('--nhead', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--num_encoder_layers', type=int, default=4, help='Number of encoder blocks')
    parser.add_argument('--num_decoder_layers', type=int, default=4, help='Number of decoder blocks')
    parser.add_argument('--d_ff', type=int, default=1024, help='Inner dimension of FFN/Experts')
    parser.add_argument('--num_experts', type=int, default=8, help='Total number of experts per MoE layer')
    parser.add_argument('--top_k', type=int, default=2, help='Number of top experts to select')
    parser.add_argument('--router_type', type=str, default='topk', choices=['topk', 'hash'], help='Routing mechanism')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--attention_type', type=str, default='mha', choices=['mha', 'gqa'], help='Attention mechanism type')
    parser.add_argument('--n_kv_heads', type=int, default=2, help='Number of KV heads (for GQA)')
    
    # Optimization and data parameters
    parser.add_argument('--batch_size', type=int, default=128, help='Effective batch size per device')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=2, help='Steps to accumulate gradients')
    parser.add_argument('--num_epochs', type=int, default=5, help='Total training cycles')
    parser.add_argument('--learning_rate', type=float, default=5e-4, help='Peak learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='L2 regularization strength')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='Maximum gradient norm')
    parser.add_argument('--max_src_len', type=int, default=256, help='Maximum source sequence length')
    parser.add_argument('--max_tgt_len', type=int, default=48, help='Maximum target sequence length')
    parser.add_argument('--load_balance_weight', type=float, default=0.01, help='Weighting factor for MoE load balancing loss')
    parser.add_argument('--disable_load_balancing', action='store_true', help='Flag to deactivate load balancing loss')
    
    # Data I/O and utility
    parser.add_argument('--num_workers', type=int, default=4, help='Dataloader worker processes')
    parser.add_argument('--max_train_samples', type=int, default=None, help='Limit training samples (debugging)')
    parser.add_argument('--max_val_samples', type=int, default=None, help='Limit validation samples')
    parser.add_argument('--output_dir', type=str, default='./experiment_artifacts', help='Root output directory')
    parser.add_argument('--resume_from', type=str, default=None, help='Path to checkpoint file for resuming')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    
    configuration = parser.parse_args()
    configuration.use_load_balancing = not configuration.disable_load_balancing
    
    initialize_and_run(configuration)