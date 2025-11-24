# Import statements
import math
import time
import torch
from transformers import AutoTokenizer

# Import model and config
from model import DeepSeekConfig, DeepSeekForCausalLM

# Device configuration
device = 'cpu'
if torch.cuda.is_available():
    device = 'cuda'
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = 'mps'
print(f"Using device: {device}")

# Seed for reproducibility
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

# Dataloader
class DataLoaderLite:
    """Data loader that loads tokens from a text file and provides batches for training"""

    def __init__(self, B, T, data_path='input.txt'):
        self.B = B
        self.T = T

        # Load tokens from disk
        with open(data_path, 'r') as f:
            text = f.read()

        # Use SmolLM2 tokenizer (compatible vocab size)
        enc = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
        tokens = enc.encode(text)
        self.tokens = torch.tensor(tokens)
        print(f'Loaded {len(self.tokens)} tokens')
        print(f'Batch size = {B * T} tokens')
        print(f'1 Step = {len(self.tokens) // (B * T)} batches\n')

        # State
        self.current_position = 0

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position: self.current_position + B * T + 1]
        x = (buf[:-1]).view(B, T)  # inputs
        y = (buf[1:]).view(B, T)   # targets

        # Advance position
        self.current_position += B * T

        # Reset if out of bounds
        if self.current_position + (B * T + 1) > len(self.tokens):
            self.current_position = 0

        return x, y

# ============================================================================
# TRAINING SETUP
# ============================================================================

# Clear garbage/cache
import gc
gc.collect()
torch.cuda.empty_cache()

# Torch setup
torch.set_default_dtype(torch.bfloat16)  # All new tensors use BF16
torch.set_float32_matmul_precision('high')  # Matrix multiplication precision

# Model configuration
config = DeepSeekConfig(
    vocab_size=49152,  # Same as SmolLM2
    hidden_size=576,
    num_hidden_layers=30,
    num_attention_heads=9,
    intermediate_size=1536,
    num_experts=3,  # DeepSeek MoE but small
    num_shared_experts=1,
    top_k_experts=1,
    compression_ratio=8,  # MLHA
    max_position_embeddings=2048,  # Positional encoding
    rope_theta=10000.0,
)

# Initialize model
print("Initializing SmolLM2 x DeepSeek model...")
model = DeepSeekForCausalLM(config)
model = model.to(device, dtype=torch.bfloat16)
model = torch.compile(model)  # Compile after BF16, to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")

# Data loader
train_loader = DataLoaderLite(B=2, T=512, data_path='data/shakespeare-text/input.txt')

# Optimizer configuration
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=5e-4,  # Peak learning rate (will be scaled by scheduler)
    betas=(0.9, 0.95),  # Beta values optimized for transformers
    eps=1e-8,
    weight_decay=0.1  # L2 regularization
)

# Training configuration
total_steps = 10000
warmup_steps = 1000  # 10% warmup
save_interval = 500  # Model checkpoint
balance_interval = 200  # Update expert balancing

# Scheduler configuration
max_steps = total_steps
max_lr = 5e-4
min_lr = 5e-5  # 10% of peak LR

# Learning rate scheduler
def get_lr(step):
    """Cosine annealing with warmup"""
    # Warmup phase
    if step < warmup_steps:
        return max_lr * step / warmup_steps

    # Cosine annealing phase
    if step > max_steps:
        return min_lr

    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)

# ============================================================================
# TRAINING LOOP
# ============================================================================

print("Starting training...")

# Training loop
for step in range(1, total_steps + 1):
    t0 = time.time()

    # Get batch
    x, y = train_loader.next_batch()
    x, y = x.to(device), y.to(device)

    # Forward pass with mixed precision
    optimizer.zero_grad()
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        loss, logits = model(x, labels=y)

    # Backward pass
    loss.backward()

    # Update learning rate
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    # Optimizer step
    optimizer.step()

    # Update expert load balancing (loss-free)
    if step % balance_interval == 0:
        model.update_expert_load_balancing(x)

    # Synchronize for accurate timing
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t1 = time.time()
    dt = (t1 - t0) * 1000
    tokens_per_sec = (train_loader.B * train_loader.T) / (t1 - t0)

    # Step progress
    print(f'[TRAIN] Step {step:5d}/{total_steps} | Loss: {loss.item():2.3f} | LR: {lr:.6f} | dt: {dt:4.2f}ms | tok/sec: {tokens_per_sec:4.2f}')

    # Save checkpoint periodically
    if step % save_interval == 0:
        torch.save({
            'step': step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss.item(),
        }, 'model/smollm2-deepseek/checkpoint.pth')
        print(f'[SAVE] Checkpoint saved at step {step}')

print("Training completed!")

# Save final model weights
torch.save(model.state_dict(), 'model/smollm2-deepseek/model.pth')

# ============================================================================
# GENERATE OUTPUT
# ============================================================================

# Tokenizer and prompts
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
prompts = [
    "To be or not to be",
    "Romeo and Juliet",
    "What light through yonder window breaks",
    "All the world's a stage",
    "Fair is foul, and foul is fair"
]

# Model
model.eval()
outputs = []

# Response generation
for idx, prompt in enumerate(prompts, 1):
    print(f"Prompt {idx}: {prompt}")
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=50,
            temperature=0.8,
            top_k=50,
            top_p=0.9
        )

    generated_text = tokenizer.decode(output[0])
    outputs.append(generated_text)
    print(f"Output: {generated_text}\n")