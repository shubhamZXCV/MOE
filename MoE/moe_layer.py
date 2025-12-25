import torch as th
import torch.nn as tnn
import torch.nn.functional as tnf
from typing import Optional, Tuple
import math

class Subnetwork(tnn.Module):
    """Feed-forward sub-network (Expert)"""
    def __init__(self, embedding_dim: int, hidden_dim: int, drop_rate: float = 0.1):
        super().__init__()
        # Input to Hidden layer
        self.transform_in = tnn.Linear(embedding_dim, hidden_dim)
        # Hidden to Output layer
        self.transform_out = tnn.Linear(hidden_dim, embedding_dim)
        self.dropout_layer = tnn.Dropout(drop_rate)
        
    def forward(self, x: th.Tensor) -> th.Tensor:
        # ReLU activation applied after first transform
        hidden_state = tnf.relu(self.transform_in(x))
        return self.transform_out(self.dropout_layer(hidden_state))


class HashSelector(tnn.Module):
    """Input-feature-based static routing mechanism"""
    def __init__(self, embedding_dim: int, num_units: int, selection_count: int = 2):
        super().__init__()
        self.num_units = num_units
        self.k_count = selection_count
        self.embed_dim = embedding_dim
        
    def forward(self, x: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        """
        Args:
            x: [batch_size, sequence_length, embedding_dim]
        Returns:
            unit_indices: [batch_size, sequence_length, selection_count]
            unit_weights: [batch_size, sequence_length, selection_count]
        """
        batch_size, seq_len, _ = x.shape
        
        # Determine hash value (simple feature summation)
        sum_features = th.sum(x, dim=-1).abs()  # [batch_size, sequence_length]
        # Map sum to expert index using modulo operation
        hash_result = (sum_features * 1000).long() % self.num_units
        
        # Create top_k indices by adding offsets
        selected_indices = []
        for offset in range(self.k_count):
            indices = (hash_result + offset) % self.num_units
            selected_indices.append(indices)
        
        unit_indices = th.stack(selected_indices, dim=-1)  # [batch_size, sequence_length, selection_count]
        
        # Assign uniform weights
        unit_weights = th.ones_like(unit_indices, dtype=x.dtype) / self.k_count
        
        return unit_indices, unit_weights


class TopKGate(tnn.Module):
    """Learned dynamic Top-K gating mechanism"""
    def __init__(self, embedding_dim: int, num_units: int, selection_count: int = 2):
        super().__init__()
        self.num_units = num_units
        self.k_count = selection_count
        # Linear layer (Gate) to map token embedding to expert scores
        self.score_gate = tnn.Linear(embedding_dim, num_units, bias=False)
        
    def forward(self, x: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        """
        Args:
            x: [batch_size, sequence_length, embedding_dim]
        Returns:
            unit_indices: [batch_size, sequence_length, selection_count]
            unit_weights: [batch_size, sequence_length, selection_count]
        """
        # Compute raw scores (logits)
        raw_scores = self.score_gate(x)  # [batch_size, sequence_length, num_units]
        
        # Apply Softmax to get probabilities
        probabilities = tnf.softmax(raw_scores, dim=-1)
        
        # Select top-k experts based on probability
        unit_weights, unit_indices = th.topk(probabilities, self.k_count, dim=-1)
        
        # Renormalize the selected weights
        unit_weights = unit_weights / unit_weights.sum(dim=-1, keepdim=True)
        
        return unit_indices, unit_weights


class LoadMonitor:
    """Utility for computing the load-balancing penalty."""
    def __init__(self, total_units: int):
        self.total_units = total_units
        
    def calculate_balance_penalty(
        self, 
        unit_indices: th.Tensor, 
        unit_weights: th.Tensor
    ) -> th.Tensor:
        """
        Calculates a loss term to promote even usage across all expert units.
        
        Args:
            unit_indices: [batch_size, seq_len, top_k] - indices of selected units
            unit_weights: [batch_size, seq_len, top_k] - corresponding gating weights
        Returns:
            penalty: scalar tensor
        """
        batch_size, seq_len, k_count = unit_indices.shape
        
        # Zero tensor to track accumulated weights per expert
        unit_utilization = th.zeros(
            self.total_units, 
            device=unit_indices.device, 
            dtype=unit_weights.dtype
        )
        
        # Scatter accumulated weights based on indices
        for k in range(k_count):
            unit_utilization.scatter_add_(
                0, 
                unit_indices[:, :, k].flatten(), 
                unit_weights[:, :, k].flatten()
            )
        
        # Normalize by total tokens
        total_tokens = batch_size * seq_len
        normalized_usage = unit_utilization / total_tokens
        
        # Compute variance (loss is proportional to variance)
        mean_usage = normalized_usage.mean()
        penalty = ((normalized_usage - mean_usage) ** 2).mean()
        
        # Scale penalty for stability/hyperparameter tuning
        return penalty * self.total_units


class DispersedFFN(tnn.Module):
    """Dispersed Feed-Forward Network (Sparse MoE) Layer"""
    def __init__(
        self, 
        embedding_dim: int, 
        internal_dim: int, 
        num_units: int, 
        k_selected: int = 2,
        selector_mode: str = 'topk',  # 'topk' or 'hash'
        drop_rate: float = 0.1,
        enable_balancing: bool = True
    ):
        super().__init__()
        self.embed_dim = embedding_dim
        self.num_units = num_units
        self.k_selected = k_selected
        self.enable_balancing = enable_balancing
        
        # Instantiate expert subnetworks
        self.subnetworks = tnn.ModuleList([
            Subnetwork(embedding_dim, internal_dim, drop_rate) for _ in range(num_units)
        ])
        
        # Instantiate router/selector
        if selector_mode == 'topk':
            self.selector = TopKGate(embedding_dim, num_units, k_selected)
        elif selector_mode == 'hash':
            self.selector = HashSelector(embedding_dim, num_units, k_selected)
        else:
            raise ValueError(f"Invalid selector mode: {selector_mode}")
        
        # Instantiate load balancer
        self.monitor = LoadMonitor(num_units)
        
        # Runtime usage tracking (for monitoring, not training)
        self.register_buffer('unit_utilization_count', th.zeros(num_units))
        self.register_buffer('total_processed_tokens', th.zeros(1))
        
    def forward(self, x: th.Tensor) -> Tuple[th.Tensor, Optional[th.Tensor]]:
        """
        Args:
            x: [batch_size, seq_len, embedding_dim]
        Returns:
            output_tensor: [batch_size, seq_len, embedding_dim]
            balance_penalty: scalar tensor or None
        """
        batch_size, seq_len, embed_dim = x.shape
        
        # 1. Route tokens
        unit_indices, unit_weights = self.selector(x)  # Both [B, S, K]
        
        # 2. Update usage statistics (only for evaluation/monitoring)
        if not self.training:
            with th.no_grad():
                for k in range(self.k_selected):
                    unique_indices, counts = th.unique(unit_indices[:, :, k], return_counts=True)
                    self.unit_utilization_count.scatter_add_(0, unique_indices, counts.float())
                self.total_processed_tokens += batch_size * seq_len
        
        # 3. Flatten tensors for centralized processing
        flat_input = x.view(-1, embed_dim)  # [Total_Tokens, D]
        flat_indices = unit_indices.view(-1, self.k_selected)  # [Total_Tokens, K]
        flat_weights = unit_weights.view(-1, self.k_selected)  # [Total_Tokens, K]
        
        # 4. Initialize final output tensor
        final_output = th.zeros_like(flat_input)
        
        # 5. Process tokens through assigned subnetworks
        for unit_id in range(self.num_units):
            # Find tokens routed to this specific unit_id
            unit_mask = (flat_indices == unit_id)  # [Total_Tokens, K]
            # Get token indices (row) and k-position (col) for assignment
            token_rows, k_positions = th.where(unit_mask)
            
            if len(token_rows) == 0:
                continue
            
            # Input subset for this subnetwork
            unit_input_subset = flat_input[token_rows]  # [Num_Tokens_for_Unit, D]
            
            # Subnetwork forward pass
            unit_output_subset = self.subnetworks[unit_id](unit_input_subset)  # [Num_Tokens_for_Unit, D]
            
            # Get corresponding gating weights
            assigned_weights = flat_weights[token_rows, k_positions].unsqueeze(-1)  # [Num_Tokens_for_Unit, 1]
            
            # Accumulate weighted output back into the final tensor
            final_output.index_add_(0, token_rows, unit_output_subset * assigned_weights)
        
        # 6. Reshape output back to original dimensions
        output_tensor = final_output.view(batch_size, seq_len, embed_dim)
        
        # 7. Compute Load Balancing Loss
        balance_penalty = None
        if self.enable_balancing and self.training:
            balance_penalty = self.monitor.calculate_balance_penalty(
                unit_indices, unit_weights
            )
        
        return output_tensor, balance_penalty
    
    def retrieve_usage_stats(self):
        """Returns normalized utilization statistics for each expert unit."""
        if self.total_processed_tokens > 0:
            # Normalize by total tokens * k_selected (total slots used)
            return (self.unit_utilization_count / (self.total_processed_tokens * self.k_selected)).cpu().numpy()
        return th.zeros(self.num_units).numpy()
    
    def clear_usage_stats(self):
        """Resets expert utilization counters."""
        self.unit_utilization_count.zero_()
        self.total_processed_tokens.zero_()