# Import statements
import torch
import torch.nn as nn
from torch.nn import functional as F
from typing import Optional, Tuple, Dict

# ============================================================================
# LAYER NORMALIZATION
# ============================================================================

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.hidden_size = hidden_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x

# ============================================================================
# ROTARY POSITIONAL EMBEDDING (RoPE)
# ============================================================================

class LlamaRotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE)
    Note: Only half dimensions for RoPE
    """

    def __init__(self, dim: int, max_position_embeddings: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim  # This will be head_dim//2 for RoPE
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # Compute inverse frequencies
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Build position indices
        self._set_cos_sin_cache(
            seq_len=max_position_embeddings,
            device=self.inv_freq.device,
            dtype=torch.get_default_dtype()
        )

    def _set_cos_sin_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    def forward(self, seq_len: int, device: torch.device):
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=device, dtype=torch.get_default_dtype())

        return (
            self.cos_cached[:seq_len],
            self.sin_cached[:seq_len],
        )

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embedding to query and key tensors."""
    # q, k: [batch_size, num_heads, seq_len, head_dim]
    # cos, sin: [seq_len, head_dim//2]
    cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, head_dim//2]
    sin = sin.unsqueeze(0).unsqueeze(0)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

# ============================================================================
# MULTI-HEAD LATENT ATTENTION (MLHA)
# ============================================================================
class MultiHeadLatentAttention(nn.Module):
    """
    Multi-Head Latent Attention with low-rank factorization
    Note: RoPE is applied to latent dimensions, not full dimensions
    """

    def __init__(self, hidden_size: int, num_heads: int, compression_ratio: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.compression_ratio = compression_ratio
        self.latent_dim = hidden_size // compression_ratio

        # For proper reshaping, we need dimensions divisible by num_heads
        # Each head will get half the head_dim for content, half for position
        assert self.head_dim % 2 == 0, f"head_dim must be even, got {self.head_dim}"
        self.half_head_dim = self.head_dim // 2

        # Total dimensions for half projections
        self.kqv_half_dim = self.num_heads * self.half_head_dim

        # Compressed KV Projection (shared compression)
        self.kv_proj_d = nn.Linear(hidden_size, self.latent_dim, bias=False)

        # Compressed Q Projection
        self.q_proj_d = nn.Linear(hidden_size, self.latent_dim, bias=False)

        # Uncompress KQV Projections (output half dimensions)
        self.k_proj_u = nn.Linear(self.latent_dim, self.kqv_half_dim, bias=False)
        self.q_proj_u = nn.Linear(self.latent_dim, self.kqv_half_dim, bias=False)
        self.v_proj_u = nn.Linear(self.latent_dim, hidden_size, bias=False)

        # RoPE components (applied to LATENT dimensions)
        # K RoPE is built from X (uncompressed keys)
        self.rope_k = nn.Linear(hidden_size, self.kqv_half_dim, bias=False)
        # Q RoPE is built from q_proj_d (compressed queries)
        self.rope_q = nn.Linear(self.latent_dim, self.kqv_half_dim, bias=False)

        # Output projection
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # RoPE Embeddings - Only half size for RoPE components
        self.rotary_emb = LlamaRotaryEmbedding(self.half_head_dim)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        # Compressed KV Projections
        kv_d = self.kv_proj_d(x)  # [bs, seq_len, latent_dim]

        # Compressed Q Projections
        q_d = self.q_proj_d(x)  # [bs, seq_len, latent_dim]

        # Uncompress KQV Projections
        k_proj_2 = self.k_proj_u(kv_d)  # [bs, seq_len, kqv_half_dim]
        q_proj_2 = self.q_proj_u(q_d)   # [bs, seq_len, kqv_half_dim]
        v = self.v_proj_u(kv_d)         # [bs, seq_len, hidden_size]

        # Generate RoPE Components
        # K is built from X, Q is built from q_d
        k_rope_2 = self.rope_k(x)       # [bs, seq_len, kqv_half_dim]
        q_rope_2 = self.rope_q(q_d)     # [bs, seq_len, kqv_half_dim]

        # Reshape components for heads before RoPE
        k_proj_2 = k_proj_2.view(batch_size, seq_len, self.num_heads, self.half_head_dim)
        k_rope_2 = k_rope_2.view(batch_size, seq_len, self.num_heads, self.half_head_dim)
        q_proj_2 = q_proj_2.view(batch_size, seq_len, self.num_heads, self.half_head_dim)
        q_rope_2 = q_rope_2.view(batch_size, seq_len, self.num_heads, self.half_head_dim)

        # Transpose for RoPE application: [bs, num_heads, seq_len, half_head_dim]
        k_proj_2 = k_proj_2.transpose(1, 2)
        k_rope_2 = k_rope_2.transpose(1, 2)
        q_proj_2 = q_proj_2.transpose(1, 2)
        q_rope_2 = q_rope_2.transpose(1, 2)

        # Apply RoPE to positional aware components
        cos, sin = self.rotary_emb(seq_len, x.device)
        k_rope_2, _ = apply_rotary_emb(k_rope_2, k_rope_2, cos, sin)
        q_rope_2, _ = apply_rotary_emb(q_rope_2, q_rope_2, cos, sin)

        # Concatenate content and position: [bs, num_heads, seq_len, head_dim]
        k = torch.cat([k_proj_2, k_rope_2], dim=-1)
        q = torch.cat([q_proj_2, q_rope_2], dim=-1)

        # Reshape V: [bs, num_heads, seq_len, head_dim]
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=True
        )

        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.hidden_size)

        return self.o_proj(attn_output)

# ============================================================================
# MIXTURE OF EXPERTS (MoE)
# ============================================================================

class SiLUActivation(nn.Module):
    """SiLU (Swish) activation function"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x)

class DeepSeekExpertLayer(nn.Module):
    """Single Expert in MoE - Standard FFN"""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = SiLUActivation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: down(act(gate(x)) * up(x))
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class DeepSeekMoE(nn.Module):
    """Mixture of Experts with Loss-Free Load Balancing"""

    def __init__(self, hidden_size: int, intermediate_size: int,
                 num_experts: int = 8, num_shared_experts: int = 1, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.num_routed_experts = num_experts - num_shared_experts
        self.top_k = top_k
        self.hidden_size = hidden_size

        # Shared experts
        self.shared_experts = nn.ModuleList([
            DeepSeekExpertLayer(hidden_size, intermediate_size)
            for _ in range(self.num_shared_experts)
        ])

        # Routed experts
        self.routed_experts = nn.ModuleList([
            DeepSeekExpertLayer(hidden_size, intermediate_size)
            for _ in range(self.num_routed_experts)
        ])

        # Router components
        self.router = nn.Linear(hidden_size, self.num_routed_experts, bias=False)
        self.routing_bias = nn.Parameter(torch.zeros(self.num_routed_experts))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_size = x.shape

        # Process through shared experts
        shared_output = sum(expert(x) for expert in self.shared_experts)
        if self.num_shared_experts > 1:
            shared_output = shared_output / self.num_shared_experts

        # Calculate routing scores
        routing_logits = self.router(x) + self.routing_bias

        # Get top-k experts per token (using sigmoid before topk as in reference)
        routing_probs = torch.sigmoid(routing_logits)
        scores, indices = torch.topk(routing_probs, self.top_k, dim=-1)

        # Normalize the top-k scores
        scores = scores / scores.sum(dim=-1, keepdim=True)

        # Process through selected experts
        combined_output = torch.zeros_like(x)
        for k in range(self.top_k):
            expert_indices = indices[..., k]
            expert_scores = scores[..., k:k+1]

            # Process each expert
            for i in range(self.num_routed_experts):
                mask = (expert_indices == i)
                if mask.any():
                    expert_input = x[mask]
                    expert_output = self.routed_experts[i](expert_input)
                    combined_output[mask] += expert_output * expert_scores[mask]

        # Combine shared and routed outputs
        final_output = shared_output + combined_output

        return final_output

    def update_bias_terms(self, expert_load: torch.Tensor):
        """
        Update routing bias based on expert load
        expert_load: tensor of shape [num_routed_experts] with load per expert
        """
        # Target load is uniform distribution
        target_load = 1.0 / self.num_routed_experts
        load_diff = expert_load - target_load

        # Dynamic update rate based on the magnitude of load imbalance
        update_rate = 0.1 * torch.abs(load_diff)

        # Update the routing bias using the dynamic update rate
        with torch.no_grad():
            self.routing_bias.data -= update_rate * load_diff

# ============================================================================
# DECODER LAYER
# ============================================================================

class LlamaDecoderLayer(nn.Module):
    """Transformer decoder layer with MLHA and MoE"""

    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int,
                 compression_ratio: int, num_experts: int, num_shared_experts: int, top_k: int):
        super().__init__()
        self.hidden_size = hidden_size

        # MLHA instead of standard attention
        self.self_attn = MultiHeadLatentAttention(hidden_size, num_heads, compression_ratio)

        # Layer norms
        self.input_layernorm = RMSNorm(hidden_size)
        self.post_attention_layernorm = RMSNorm(hidden_size)

        # MoE instead of standard MLP
        self.mlp = DeepSeekMoE(hidden_size, intermediate_size,
                               num_experts, num_shared_experts, top_k)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Self-attention
        residual = x
        x = self.self_attn(self.input_layernorm(x), attention_mask)
        x = x + residual

        # Feedforward
        residual = x
        x = self.mlp(self.post_attention_layernorm(x))
        x = x + residual

        return x

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

class DeepSeekConfig:
    """Configuration class for DeepSeek-V3"""

    def __init__(
        self,
        vocab_size: int = 49152,
        hidden_size: int = 576,
        intermediate_size: int = 1536,
        num_hidden_layers: int = 30,
        num_attention_heads: int = 9,
        max_position_embeddings: int = 2048,
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 10000.0,
        compression_ratio: int = 8,
        num_experts: int = 8,
        num_shared_experts: int = 1,
        top_k_experts: int = 2,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = True,
        **kwargs
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.compression_ratio = compression_ratio
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.top_k_experts = top_k_experts
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.tie_word_embeddings = tie_word_embeddings

        # Validate dimensions for MLHA
        head_dim = hidden_size // num_attention_heads
        assert head_dim % 2 == 0, (
            f"head_dim must be even for MLHA. Got hidden_size={hidden_size}, "
            f"num_heads={num_attention_heads}, head_dim={head_dim}. "
            f"Try hidden_size=768, num_heads=12 (head_dim=64) or "
            f"hidden_size=768, num_heads=8 (head_dim=96)"
        )

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

class DeepSeekModel(nn.Module):
    """DeepSeek-V3 base model"""

    def __init__(self, config: DeepSeekConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            LlamaDecoderLayer(
                config.hidden_size,
                config.num_attention_heads,
                config.intermediate_size,
                config.compression_ratio,
                config.num_experts,
                config.num_shared_experts,
                config.top_k_experts
            ) for _ in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        std = 0.02
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Embed tokens
        hidden_states = self.embed_tokens(input_ids)

        # Apply transformer layers
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(hidden_states, attention_mask)

        # Final layer norm
        hidden_states = self.norm(hidden_states)

        return hidden_states

class DeepSeekForCausalLM(nn.Module):
    """DeepSeek-V3 model with language modeling head"""

    def __init__(self, config: DeepSeekConfig):
        super().__init__()
        self.config = config
        self.model = DeepSeekModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Tie weights between embedding and lm_head if specified
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        # Forward pass through model
        hidden_states = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # Compute logits
        logits = self.lm_head(hidden_states)

        # Compute loss if labels provided
        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)

            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        return loss, logits

    def generate(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> torch.LongTensor:
        """Simple generation with sampling"""
        self.eval()

        for _ in range(max_new_tokens):
            # Forward pass
            with torch.no_grad():
                _, logits = self.forward(input_ids)

            # Get logits for last token
            next_token_logits = logits[:, -1, :] / temperature

            # Apply top-k filtering
            if top_k is not None:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')

            # Apply top-p (nucleus) filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = float('-inf')

            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=-1)

            # Stop if EOS token generated
            if next_token.item() == self.config.eos_token_id:
                break

        return input_ids

    def calculate_expert_load(self, input_ids: torch.Tensor) -> Dict[int, torch.Tensor]:
        """Calculate expert load for each layer for load balancing"""
        expert_loads = {}

        # Track routing decisions for each layer
        for layer_idx, layer in enumerate(self.model.layers):
            if hasattr(layer.mlp, 'routed_experts'):
                # Calculate expert load
                expert_load = torch.zeros(layer.mlp.num_routed_experts, device=input_ids.device)

                # Get routing logits
                hidden_states = self.model.embed_tokens(input_ids)
                for i in range(layer_idx + 1):
                    hidden_states = self.model.layers[i](hidden_states)

                routing_logits = layer.mlp.router(hidden_states) + layer.mlp.routing_bias
                routing_probs = torch.sigmoid(routing_logits)
                _, indices = torch.topk(routing_probs, layer.mlp.top_k, dim=-1)

                # Count expert usage
                for i in range(layer.mlp.num_routed_experts):
                    expert_load[i] = (indices == i).sum().float()

                # Normalize by total tokens
                expert_load = expert_load / (input_ids.size(0) * input_ids.size(1) * layer.mlp.top_k)
                expert_loads[layer_idx] = expert_load

        return expert_loads

    def update_expert_load_balancing(self, input_ids: torch.Tensor):
        """Update routing bias for all MoE layers based on current batch"""
        expert_loads = self.calculate_expert_load(input_ids)

        for layer_idx, expert_load in expert_loads.items():
            self.model.layers[layer_idx].mlp.update_bias_terms(expert_load)

def count_parameters(model):
    """Count total and trainable parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

if __name__ == "__main__":
    # ============================================================================
    # TEST MODEL
    # ============================================================================

    # Test model initialization
    config = DeepSeekConfig(
        # Same as SmolLM2
        vocab_size=49152,
        hidden_size=576,
        num_hidden_layers=30,
        num_attention_heads=9,
        intermediate_size=1536,

        # DeepSeek MoE (but small)
        num_experts=3,
        num_shared_experts=1,
        top_k_experts=1,

        # Smaller FFN only inside MoE
        # moe_intermediate_size=1024,

        # MLHA
        compression_ratio=8,

        # Positional encoding
        max_position_embeddings=2048,
        rope_theta=10000.0,
        # tie_word_embeddings=True,
    )

    model = DeepSeekForCausalLM(config)

    total_params, trainable_params = count_parameters(model)
    print(f"DeepSeek-V3 Model initialized")
    print(f"Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    print(f"Trainable parameters: {trainable_params:,}")

    # Test forward pass
    batch_size = 2
    seq_length = 32
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length))

    print(f"\nTesting forward pass with input shape: {input_ids.shape}")
    loss, logits = model(input_ids, labels=input_ids)
    print(f"Output logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    print("\nDeepSeek-V3 architecture verified successfully!")