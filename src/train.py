# IMPORTS
import time
import math
import torch
from model import SmolLM2Config, SmolLM2ForCausalLM

# DEVICE
device = 'cpu'
if torch.cuda.is_available():
    device = 'cuda'
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = 'mps'
print(f"Using device: {device}")

# SEED
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

# DATALOADER
from transformers import AutoTokenizer
class DataLoaderLite:
    """
    A data loader that loads tokens from a text file and provides batches for training.
    """

    def __init__(self, B, T):
        self.B = B
        self.T = T

        # at init load tokens from disk and store them in memory
        with open('data/shakespeare-text/input.txt', 'r') as f:
            text = f.read()
        enc = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")  # SmolLM2-135M model
        tokens = enc.encode(text)
        self.tokens = torch.tensor(tokens)
        print(f'Loaded {len(self.tokens)} tokens')
        print(f'Batch size = {B * T} tokens')
        # print(f'1 epoch = {len(self.tokens) // (B * T)} batches')
        print(f'1 Step = {len(self.tokens) // (B * T)} batches\n')

        # state
        self.current_position = 0

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position: self.current_position + B * T + 1]
        x = (buf[:-1]).view(B, T) # inputs
        y = (buf[1:]).view(B, T) # targets
        # advance the position in the tensor
        self.current_position += B*T
        # if loading the next batch would be out of bounds, reset
        if self.current_position + (B * T + 1) > len(self.tokens):
            self.current_position = 0
        return x, y

# FOR SAMPLE RESPONSE

# Encoder
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")  # SmolLM2-135M model

# Sample prompt
prompt = "To be or not to be"
input = tokenizer.encode(prompt, return_tensors="pt").to(device)

# MODEL / DATALOADER
torch.set_float32_matmul_precision('high')  # Speedup (Matrix multiplication)

model = SmolLM2ForCausalLM(SmolLM2Config())
model.to(device)
model = torch.compile(model)  # Speedup (Linux-based compile)

train_loader = DataLoaderLite(B = 2, T = 1024)
# optimizer = torch.optim.AdamW(model.parameters(), lr = 3e-4)

# OPTIMIZER / SCHEDULER

# Optimizer configuration
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=5e-4,  # Peak learning rate (will be scaled by scheduler)
    betas=(0.9, 0.95),  # Beta values optimized for transformers
    eps=1e-8,
    weight_decay=0.1  # L2 regularization
)

# Training configuration
total_steps = 5000
warmup_steps = 500  # 10% warmup
save_interval = 500  # Model checkpoint

# Learning rate scheduler: Cosine annealing with warmup
max_steps = total_steps
min_lr = 5e-5  # 10% of peak lr

def get_lr(step):
    # Warmup phase
    if step < warmup_steps:
        return 5e-4 * step / warmup_steps

    # Cosine annealing phase
    if step > max_steps:
        return min_lr

    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (5e-4 - min_lr)

# TRAINING LOOP
for step in range(1, total_steps):
    t0 = time.time()

    x, y = train_loader.next_batch()
    x, y = x.to(device), y.to(device)
    optimizer.zero_grad()
    with torch.autocast(device_type=device, dtype=torch.bfloat16):  # Speedup (Data type)
        loss, logits = model(x, labels=y)
    loss.backward()

    # Update learning rate according to schedule
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # Gradient clipping for stability
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    torch.cuda.synchronize()
    t1 = time.time()
    dt = (t1 - t0) * 1000
    tokens_per_sec = (train_loader.B * train_loader.T) / (t1 - t0)
    print(f'[TRAIN] Step {step} | Loss: {loss.item():.3f} | LR: {lr:.6f} | dt: {dt:.2f}ms | tok/sec: {tokens_per_sec: .2f}')

    if step % save_interval == 0:
        # Save model checkpoint periodically
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'step': step,
            'loss': loss.item(),
        }, f'model/smollm2-135m/checkpoint.pth')
        print(f'[SAVE] Checkpoint saved at step {step}')

        # Generate sample response
        output = model.generate(input, max_new_tokens=30)
        print('Sample response:', tokenizer.decode(output[0]))
