import torch as th
import torch.nn as tnn
import torch.nn.functional as tnf
import math
from typing import Optional, Tuple
# Assuming 'SparseMoELayer' is defined in 'moe_layer.py' from the previous context
from moe_layer import SparseMoELayer as MoEBlock

class SinusoidalPositionEmbeddings(tnn.Module):
    def __init__(self, feature_dim: int, max_seq_length: int = 5000, drop_rate: float = 0.1):
        super().__init__()
        self.drop_layer = tnn.Dropout(p=drop_rate)
        
        time_index = th.arange(max_seq_length).unsqueeze(1)
        # Calculate the frequency divisor term (1 / 10000^(2i/d_model))
        freq_term = th.exp(th.arange(0, feature_dim, 2) * (-math.log(10000.0) / feature_dim))
        
        # Initialize positional encoding matrix
        pe_matrix = th.zeros(max_seq_length, 1, feature_dim)
        pe_matrix[:, 0, 0::2] = th.sin(time_index * freq_term) # Even indices: sin
        pe_matrix[:, 0, 1::2] = th.cos(time_index * freq_term) # Odd indices: cos
        
        # Register as a buffer so it's part of the state dict but not a parameter
        self.register_buffer('position_embeds', pe_matrix)
        
    def forward(self, input_tensor: th.Tensor) -> th.Tensor:
        """
        Applies positional encoding and dropout.
        Args:
            input_tensor: [batch_size, seq_len, d_model]
        """
        # Add PE to input. Use transpose to align (seq_len, batch_size, d_model) with (seq_len, 1, d_model)
        seq_len = input_tensor.size(1)
        # Note: input_tensor's shape is [B, S, D], pe's shape is [S, 1, D]
        # We need PE to broadcast correctly. Slicing PE to match sequence length is key.
        # Transposing pe from [S, 1, D] to [1, S, D] works better for batch_first input
        pe_to_add = self.position_embeds[:seq_len].transpose(0, 1) # [1, S, D]
        
        input_tensor = input_tensor + pe_to_add
        return self.drop_layer(input_tensor)


class MultiQueryAttention(tnn.Module):
    """Grouped Query Attention (GQA) implementation"""
    def __init__(self, model_dim: int, num_query_heads: int, num_kv_groups: int, drop_rate: float = 0.1):
        super().__init__()
        assert model_dim % num_query_heads == 0
        assert num_query_heads % num_kv_groups == 0
        
        self.model_dim = model_dim
        self.num_query_heads = num_query_heads
        self.num_kv_groups = num_kv_groups
        self.head_size = model_dim // num_query_heads
        self.kv_group_size = num_query_heads // num_kv_groups
        
        # Projection layers
        self.proj_q = tnn.Linear(model_dim, model_dim, bias=False)
        self.proj_k = tnn.Linear(model_dim, self.num_kv_groups * self.head_size, bias=False)
        self.proj_v = tnn.Linear(model_dim, self.num_kv_groups * self.head_size, bias=False)
        self.proj_out = tnn.Linear(model_dim, model_dim, bias=False)
        self.drop_layer = tnn.Dropout(drop_rate)

    def _expand_kv_heads(self, kv_tensor: th.Tensor) -> th.Tensor:
        """Expands K/V heads to match the number of Query heads (GQA mechanism)"""
        if self.kv_group_size == 1:
            return kv_tensor
        
        batch_size, seq_len, _ = kv_tensor.shape
        
        # Reshape to [B, S, N_KV_HEADS, H_DIM]
        kv_tensor = kv_tensor.view(batch_size, seq_len, self.num_kv_groups, self.head_size)
        # Repeat/Interleave along the head dimension (dim=2)
        kv_tensor = kv_tensor.repeat_interleave(self.kv_group_size, dim=2)
        # Reshape back to [B, S, N_Q_HEADS * H_DIM]
        kv_tensor = kv_tensor.view(batch_size, seq_len, self.num_query_heads * self.head_size)
        return kv_tensor

    def forward(self, q_input, k_input, v_input, mask_attn=None, mask_key_padding=None):
        batch_size = q_input.size(0)
        q_len = q_input.size(1)
        kv_len = k_input.size(1)
        
        # Project and reshape to [B, H, S, D_H]
        q = self.proj_q(q_input).view(batch_size, q_len, self.num_query_heads, self.head_size).transpose(1, 2)
        k = self.proj_k(k_input).view(batch_size, kv_len, self.num_kv_groups, self.head_size).transpose(1, 2)
        v = self.proj_v(v_input).view(batch_size, kv_len, self.num_kv_groups, self.head_size).transpose(1, 2)
        
        # Expand K and V heads to match Q heads
        # This is the core GQA part, repeating K and V across the head dimension (dim=1)
        k = k.repeat_interleave(self.kv_group_size, dim=1)
        v = v.repeat_interleave(self.kv_group_size, dim=1)

        # Compute Attention Scores (Q * K^T / sqrt(D_H))
        scores = th.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_size)
        
        # Apply masks
        if mask_attn is not None:
            scores = scores + mask_attn
        
        if mask_key_padding is not None:
            # Expand mask to [B, 1, 1, S_KV] and fill with negative infinity
            scores = scores.masked_fill(mask_key_padding.unsqueeze(1).unsqueeze(2), float('-inf'))
        
        # Softmax and Dropout
        attention_weights = tnf.softmax(scores, dim=-1)
        attention_weights = self.drop_layer(attention_weights)
        
        # Compute output (Attention * V)
        context_output = th.matmul(attention_weights, v)
        
        # Concatenate heads (transpose back) and project
        # [B, H, S, D_H] -> [B, S, H, D_H] -> [B, S, D_MODEL]
        final_output = context_output.transpose(1, 2).contiguous().view(batch_size, q_len, self.model_dim)
        final_output = self.proj_out(final_output)
        
        return final_output, attention_weights


class EncoderBlockWithMoE(tnn.Module):
    """Transformer Encoder Layer where the FFN is replaced by MoE"""
    def __init__(
        self, 
        model_dim: int, 
        n_heads: int, 
        ffn_dim: int,
        num_experts: int,
        top_k_select: int,
        router_algo: str,
        drop_rate: float,
        enable_lb: bool,
        attn_mech: str = 'mha',
        kv_groups: Optional[int] = None
    ):
        super().__init__()
        
        # 1. Attention mechanism setup
        self.attn_mech = attn_mech
        if attn_mech == 'gqa':
            self.attn_unit = MultiQueryAttention(model_dim, n_heads, kv_groups, drop_rate)
        else:
            # Default PyTorch MultiheadAttention (MHA)
            self.attn_unit = tnn.MultiheadAttention(model_dim, n_heads, dropout=drop_rate, batch_first=True)
        
        # 2. MoE layer (replaces standard FFN)
        self.moe_unit = MoEBlock(model_dim, ffn_dim, num_experts, top_k_select, router_algo, drop_rate, enable_lb)
        
        # 3. Normalization & Dropout
        self.norm_pre_moe = tnn.LayerNorm(model_dim)
        self.norm_pre_attn = tnn.LayerNorm(model_dim)
        self.drop_layer = tnn.Dropout(drop_rate)
        
    def forward(self, src_data, mask_self_attn=None, mask_key_padding=None):
        # 1. Self Attention Sub-layer (Pre-norm residual style)
        
        # MHA requires K/V inputs, which are 'src_data' for self-attention
        if self.attn_mech == 'gqa':
            attn_output, _ = self.attn_unit(src_data, src_data, src_data, mask_attn=mask_self_attn, mask_key_padding=mask_key_padding)
        else:
            attn_output, _ = self.attn_unit(src_data, src_data, src_data, attn_mask=mask_self_attn, key_padding_mask=mask_key_padding)
        
        # Add & Norm (Residual connection)
        src_data = src_data + self.drop_layer(attn_output)
        src_data = self.norm_pre_attn(src_data)
        
        # 2. MoE Sub-layer (Pre-norm residual style)
        moe_output, load_balance_loss = self.moe_unit(src_data)
        
        # Add & Norm (Residual connection)
        src_data = src_data + self.drop_layer(moe_output)
        src_data = self.norm_pre_moe(src_data) # Note: order of norms matters in different Transformer styles
        
        return src_data, load_balance_loss


class DecoderBlockWithMoE(tnn.Module):
    """Transformer Decoder Layer with MoE replacing FFN"""
    def __init__(
        self, 
        model_dim: int, 
        n_heads: int, 
        ffn_dim: int,
        num_experts: int,
        top_k_select: int,
        router_algo: str,
        drop_rate: float,
        enable_lb: bool,
        attn_mech: str = 'mha',
        kv_groups: Optional[int] = None
    ):
        super().__init__()
        
        # 1. Attention mechanisms
        self.attn_mech = attn_mech
        
        # Masked Self-Attention
        if attn_mech == 'gqa':
            self.self_attn = MultiQueryAttention(model_dim, n_heads, kv_groups, drop_rate)
            self.cross_attn = MultiQueryAttention(model_dim, n_heads, kv_groups, drop_rate)
        else:
            self.self_attn = tnn.MultiheadAttention(model_dim, n_heads, dropout=drop_rate, batch_first=True)
            self.cross_attn = tnn.MultiheadAttention(model_dim, n_heads, dropout=drop_rate, batch_first=True)
        
        # 2. MoE layer (replaces FFN)
        self.moe_unit = MoEBlock(model_dim, ffn_dim, num_experts, top_k_select, router_algo, drop_rate, enable_lb)
        
        # 3. Normalization & Dropout
        self.norm_post_self = tnn.LayerNorm(model_dim)
        self.norm_post_cross = tnn.LayerNorm(model_dim)
        self.norm_post_moe = tnn.LayerNorm(model_dim)
        self.drop_layer = tnn.Dropout(drop_rate)
        
    def forward(self, tgt_data, mem_data, mask_self=None, mask_cross=None, mask_tgt_pad=None, mask_mem_pad=None):
        # 1. Masked Self-Attention Sub-layer
        if self.attn_mech == 'gqa':
            tgt_output, _ = self.self_attn(tgt_data, tgt_data, tgt_data, mask_attn=mask_self, mask_key_padding=mask_tgt_pad)
        else:
            tgt_output, _ = self.self_attn(tgt_data, tgt_data, tgt_data, attn_mask=mask_self, key_padding_mask=mask_tgt_pad)
            
        tgt_data = tgt_data + self.drop_layer(tgt_output)
        tgt_data = self.norm_post_self(tgt_data)
        
        # 2. Cross-Attention Sub-layer
        if self.attn_mech == 'gqa':
            cross_output, _ = self.cross_attn(tgt_data, mem_data, mem_data, mask_attn=mask_cross, mask_key_padding=mask_mem_pad)
        else:
            cross_output, _ = self.cross_attn(tgt_data, mem_data, mem_data, attn_mask=mask_cross, key_padding_mask=mask_mem_pad)
            
        tgt_data = tgt_data + self.drop_layer(cross_output)
        tgt_data = self.norm_post_cross(tgt_data)
        
        # 3. MoE Sub-layer
        moe_output, load_balance_loss = self.moe_unit(tgt_data)
        
        tgt_data = tgt_data + self.drop_layer(moe_output)
        tgt_data = self.norm_post_moe(tgt_data)
        
        return tgt_data, load_balance_loss


class MixtureOfExpertsTransformer(tnn.Module):
    def __init__(
        self,
        vocabulary_size: int,
        model_dim: int,
        n_heads: int,
        n_enc_layers: int,
        n_dec_layers: int,
        ffn_dim: int,
        num_experts: int,
        top_k: int,
        router_type: str,
        dropout: float,
        max_seq_len: int,
        use_load_balancing: bool,
        pad_id: int,
        attention_type: str = 'mha',
        n_kv_groups: Optional[int] = None
    ):
        super().__init__()
        
        self.model_dim = model_dim
        self.padding_token_id = pad_id
        self.use_load_balancing = use_load_balancing
        
        # Embeddings
        self.source_embed = tnn.Embedding(vocabulary_size, model_dim, padding_idx=pad_id)
        self.target_embed = tnn.Embedding(vocabulary_size, model_dim, padding_idx=pad_id)
        
        # Positional Encodings
        self.pos_enc_src = SinusoidalPositionEmbeddings(model_dim, max_seq_len, dropout)
        self.pos_enc_tgt = SinusoidalPositionEmbeddings(model_dim, max_seq_len, dropout)
        
        # Encoder Stack
        self.encoder_stack = tnn.ModuleList([
            EncoderBlockWithMoE(
                model_dim, n_heads, ffn_dim, num_experts, top_k, router_type, dropout, 
                use_load_balancing, attention_type, n_kv_groups
            ) for _ in range(n_enc_layers)
        ])
        
        # Decoder Stack
        self.decoder_stack = tnn.ModuleList([
            DecoderBlockWithMoE(
                model_dim, n_heads, ffn_dim, num_experts, top_k, router_type, dropout, 
                use_load_balancing, attention_type, n_kv_groups
            ) for _ in range(n_dec_layers)
        ])
        
        # Final Output Layer
        self.output_map = tnn.Linear(model_dim, vocabulary_size)
        self._initialize_params()
        
    def _initialize_params(self):
        """Initializes parameters using Xavier uniform distribution."""
        for p in self.parameters():
            if p.dim() > 1:
                tnn.init.xavier_uniform_(p)
                
    def create_causal_mask(self, size: int) -> th.Tensor:
        """Generates a square subsequent (causal) mask."""
        # Upper triangle matrix (including diagonal=1)
        mask = th.triu(th.ones(size, size), diagonal=1)
        return mask.masked_fill(mask == 1, float('-inf'))
    
    def forward(self, source, target, src_padding_mask=None, tgt_padding_mask=None):
        target_len = target.size(1)
        # Create causal mask for the decoder self-attention
        target_causal_mask = self.create_causal_mask(target_len).to(target.device)
        
        # Encode
        memory_tensor, enc_lb_loss = self.encode_stage(source, src_padding_mask)
        # Decode
        output_tensor, dec_lb_loss = self.decode_stage(target, memory_tensor, target_causal_mask, src_padding_mask, tgt_padding_mask)
        
        # Final projection
        logits = self.output_map(output_tensor)
        
        # Aggregate load balancing losses
        total_lb_loss = 0
        if enc_lb_loss is not None: total_lb_loss += enc_lb_loss
        if dec_lb_loss is not None: total_lb_loss += dec_lb_loss
            
        return logits, total_lb_loss if total_lb_loss != 0 else None
    
    def encode_stage(self, source_input, source_padding_mask=None):
        # 1. Embed and scale
        encoded_data = self.source_embed(source_input) * math.sqrt(self.model_dim)
        # 2. Add position embeddings
        encoded_data = self.pos_enc_src(encoded_data)
        
        total_lb_loss = 0
        # 3. Pass through encoder stack
        for layer in self.encoder_stack:
            encoded_data, lb_loss = layer(encoded_data, mask_key_padding=source_padding_mask)
            if lb_loss is not None: total_lb_loss += lb_loss
        
        # Return final memory and total encoder load balancing loss
        return encoded_data, total_lb_loss if total_lb_loss != 0 else None
    
    def decode_stage(self, target_input, memory_input, tgt_mask=None, memory_padding_mask=None, tgt_padding_mask=None):
        # 1. Embed and scale
        decoded_data = self.target_embed(target_input) * math.sqrt(self.model_dim)
        # 2. Add position embeddings
        decoded_data = self.pos_enc_tgt(decoded_data)
        
        total_lb_loss = 0
        # 3. Pass through decoder stack
        for layer in self.decoder_stack:
            decoded_data, lb_loss = layer(
                decoded_data, memory_input, 
                mask_self=tgt_mask, 
                mask_cross=None, # Cross-attention mask is usually handled by key_padding_mask
                mask_tgt_pad=tgt_padding_mask, 
                mask_mem_pad=memory_padding_mask
            )
            if lb_loss is not None: total_lb_loss += lb_loss
        
        # Return final output and total decoder load balancing loss
        return decoded_data, total_lb_loss if total_lb_loss != 0 else None

    def query_unit_utilization(self):
        """Retrieves expert usage statistics from all MoE blocks."""
        usage_data = {'encoder_units': [], 'decoder_units': []}
        for layer in self.encoder_stack:
            usage_data['encoder_units'].append(layer.moe_unit.retrieve_usage_stats())
        for layer in self.decoder_stack:
            usage_data['decoder_units'].append(layer.moe_unit.retrieve_usage_stats())
        return usage_data
    
    def clear_unit_counters(self):
        """Resets expert usage tracking in all MoE blocks."""
        for layer in self.encoder_stack:
            layer.moe_unit.clear_usage_stats()
        for layer in self.decoder_stack:
            layer.moe_unit.clear_usage_stats()