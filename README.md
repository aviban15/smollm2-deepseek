# SmolLM2 x DeepSeek

A reverse-engineered implementation of SmolLM2 model with DeepSeek architecture in PyTorch. This project combines Hugging Face's SmolLM2 base model with advanced DeepSeek architectural improvements, including Multi-Head Latent Attention (MLHA) and Mixture of Experts (MoE) with loss-free load balancing.

## 🏗️ Architecture Overview

The model enhances the original SmolLM2 architecture with two key DeepSeek innovations:

### 1. Multi-Head Latent Attention (MLHA)
- **Compression Ratio**: 8:1 over standard Grouped Query Attention (GQA)
- **Low-rank factorization**: Reduces computational complexity while maintaining performance
- **RoPE Integration**: Rotary Position Embedding applied to latent dimensions for efficient positional encoding

### 2. Mixture of Experts (MoE) with Lossless Load Balancing
- **Expert Configuration**: 3 total experts (1 shared + 2 routed)
- **Top-K Routing**: Selects top-1 expert per token
- **Loss-free Load Balancing**: Dynamic bias adjustment every 200 steps to ensure uniform expert utilization

## 📊 Model Specifications

| Parameter | Value |
|-----------|-------|
| **Vocabulary Size** | 49,152 |
| **Hidden Size** | 576 |
| **Number of Layers** | 30 |
| **Attention Heads** | 9 |
| **Intermediate Size** | 1,536 |
| **Max Position Embeddings** | 2,048 |
| **Compression Ratio (MLHA)** | 8 |
| **MoE Experts** | 3 (1 shared + 2 routed) |
| **Expert Selection** | Top-1 |
| **Total Parameters** | ~288M |

## 🚀 Implementation Details

### Core Components

#### RMSNorm Layer Normalization
```python
class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization for improved training stability"""
```

#### Rotary Positional Embedding (RoPE)
```python
class LlamaRotaryEmbedding(nn.Module):
    """RoPE implementation with half-dimension optimization"""
```

#### Multi-Head Latent Attention
```python
class MultiHeadLatentAttention(nn.Module):
    """MLHA with compression ratio and RoPE integration"""
```

#### Mixture of Experts
```python
class DeepSeekMoE(nn.Module):
    """MoE with loss-free load balancing and dynamic routing"""
```

### Key Features

- **Mixed Precision Training**: BF16 for memory efficiency
- **Gradient Clipping**: Norm clipping at 1.0 for training stability
- **Cosine Annealing**: Learning rate scheduler with warmup
- **Expert Load Balancing**: Automatic bias adjustment for uniform expert usage
- **Checkpoint Saving**: Model state preservation every 500 steps

## 🎯 Training Configuration

### Hyperparameters
- **Optimizer**: AdamW with β₁=0.9, β₂=0.95
- **Learning Rate**: 5e-4 (peak) with cosine annealing to 5e-5
- **Weight Decay**: 0.1
- **Warmup Steps**: 1,000 (10% of total training)
- **Total Steps**: 10,000
- **Batch Size**: 2
- **Sequence Length**: 512
- **Data**: Tiny Shakespeare text (~340K tokens)

### Training Progress

The model was trained for 10,000 steps with loss progression, learning rate, and tokens per second tracked every step.

#### Training Logs (Every 200 Steps + First 10 Steps)
Note: The time taken is higher in the shown logs due to expert load balancing every 200 steps. Refer to [full logs](logs/training.log) for the complete 10K steps.
```
[TRAIN] Step     1/10000 | Loss: 10.887 | LR: 0.000000 | dt: 11784.67ms | tok/sec: 86.89
[TRAIN] Step     2/10000 | Loss: 10.937 | LR: 0.000001 | dt: 721.19ms | tok/sec: 1419.88
[TRAIN] Step     3/10000 | Loss: 10.897 | LR: 0.000002 | dt: 754.02ms | tok/sec: 1358.06
[TRAIN] Step     4/10000 | Loss: 10.860 | LR: 0.000002 | dt: 759.41ms | tok/sec: 1348.42
[TRAIN] Step     5/10000 | Loss: 10.898 | LR: 0.000003 | dt: 775.91ms | tok/sec: 1319.73
[TRAIN] Step     6/10000 | Loss: 10.919 | LR: 0.000003 | dt: 779.89ms | tok/sec: 1313.01
[TRAIN] Step     7/10000 | Loss: 10.892 | LR: 0.000003 | dt: 764.69ms | tok/sec: 1339.11
[TRAIN] Step     8/10000 | Loss: 10.905 | LR: 0.000004 | dt: 721.11ms | tok/sec: 1420.04
[TRAIN] Step     9/10000 | Loss: 10.912 | LR: 0.000005 | dt: 723.65ms | tok/sec: 1415.04
[TRAIN] Step    10/10000 | Loss: 10.912 | LR: 0.000005 | dt: 725.13ms | tok/sec: 1412.16
[TRAIN] Step   200/10000 | Loss: 6.145 | LR: 0.000100 | dt: 5961.24ms | tok/sec: 171.78
[TRAIN] Step   400/10000 | Loss: 5.557 | LR: 0.000200 | dt: 4585.43ms | tok/sec: 223.32
[TRAIN] Step   600/10000 | Loss: 5.575 | LR: 0.000300 | dt: 4385.70ms | tok/sec: 233.49
[TRAIN] Step   800/10000 | Loss: 5.883 | LR: 0.000400 | dt: 4302.85ms | tok/sec: 237.98
[TRAIN] Step  1000/10000 | Loss: 6.040 | LR: 0.000500 | dt: 4274.95ms | tok/sec: 239.54
[TRAIN] Step  1200/10000 | Loss: 5.088 | LR: 0.000499 | dt: 4495.27ms | tok/sec: 227.79
[TRAIN] Step  1400/10000 | Loss: 4.767 | LR: 0.000498 | dt: 4541.13ms | tok/sec: 225.49
[TRAIN] Step  1600/10000 | Loss: 5.182 | LR: 0.000495 | dt: 4659.02ms | tok/sec: 219.79
[TRAIN] Step  1800/10000 | Loss: 5.238 | LR: 0.000491 | dt: 4291.47ms | tok/sec: 238.61
[TRAIN] Step  2000/10000 | Loss: 5.098 | LR: 0.000486 | dt: 4279.80ms | tok/sec: 239.26
[TRAIN] Step  2200/10000 | Loss: 4.259 | LR: 0.000481 | dt: 4301.20ms | tok/sec: 238.07
[TRAIN] Step  2400/10000 | Loss: 3.877 | LR: 0.000474 | dt: 4277.74ms | tok/sec: 239.38
[TRAIN] Step  2600/10000 | Loss: 4.667 | LR: 0.000466 | dt: 4667.33ms | tok/sec: 219.40
[TRAIN] Step  2800/10000 | Loss: 4.451 | LR: 0.000457 | dt: 4555.92ms | tok/sec: 224.76
[TRAIN] Step  3000/10000 | Loss: 4.948 | LR: 0.000447 | dt: 4358.81ms | tok/sec: 234.93
[TRAIN] Step  3200/10000 | Loss: 3.800 | LR: 0.000437 | dt: 4330.87ms | tok/sec: 236.44
[TRAIN] Step  3400/10000 | Loss: 3.774 | LR: 0.000426 | dt: 4536.92ms | tok/sec: 225.70
[TRAIN] Step  3600/10000 | Loss: 3.786 | LR: 0.000414 | dt: 5241.33ms | tok/sec: 195.37
[TRAIN] Step  3800/10000 | Loss: 3.692 | LR: 0.000401 | dt: 4328.99ms | tok/sec: 236.54
[TRAIN] Step  4000/10000 | Loss: 3.866 | LR: 0.000388 | dt: 4241.23ms | tok/sec: 241.44
[TRAIN] Step  4200/10000 | Loss: 3.218 | LR: 0.000374 | dt: 4242.93ms | tok/sec: 241.34
[TRAIN] Step  4400/10000 | Loss: 3.178 | LR: 0.000359 | dt: 4263.88ms | tok/sec: 240.16
[TRAIN] Step  4600/10000 | Loss: 3.085 | LR: 0.000345 | dt: 4564.12ms | tok/sec: 224.36
[TRAIN] Step  4800/10000 | Loss: 3.615 | LR: 0.000329 | dt: 4242.57ms | tok/sec: 241.36
[TRAIN] Step  5000/10000 | Loss: 3.385 | LR: 0.000314 | dt: 4237.94ms | tok/sec: 241.63
[TRAIN] Step  5200/10000 | Loss: 2.602 | LR: 0.000299 | dt: 4254.68ms | tok/sec: 240.68
[TRAIN] Step  5400/10000 | Loss: 2.492 | LR: 0.000283 | dt: 4298.84ms | tok/sec: 238.20
[TRAIN] Step  5600/10000 | Loss: 2.917 | LR: 0.000267 | dt: 4405.42ms | tok/sec: 232.44
[TRAIN] Step  5800/10000 | Loss: 2.711 | LR: 0.000251 | dt: 4262.48ms | tok/sec: 240.24
[TRAIN] Step  6000/10000 | Loss: 2.671 | LR: 0.000236 | dt: 4345.24ms | tok/sec: 235.66
[TRAIN] Step  6200/10000 | Loss: 2.489 | LR: 0.000221 | dt: 4450.55ms | tok/sec: 230.08
[TRAIN] Step  6400/10000 | Loss: 2.160 | LR: 0.000205 | dt: 4292.19ms | tok/sec: 238.57
[TRAIN] Step  6600/10000 | Loss: 2.187 | LR: 0.000191 | dt: 4804.74ms | tok/sec: 213.12
[TRAIN] Step  6800/10000 | Loss: 2.079 | LR: 0.000176 | dt: 4251.16ms | tok/sec: 240.88
[TRAIN] Step  7000/10000 | Loss: 3.007 | LR: 0.000163 | dt: 4234.37ms | tok/sec: 241.83
[TRAIN] Step  7200/10000 | Loss: 2.346 | LR: 0.000149 | dt: 4473.80ms | tok/sec: 228.89
[TRAIN] Step  7400/10000 | Loss: 2.093 | LR: 0.000136 | dt: 4496.95ms | tok/sec: 227.71
[TRAIN] Step  7600/10000 | Loss: 2.099 | LR: 0.000124 | dt: 4539.62ms | tok/sec: 225.57
[TRAIN] Step  7800/10000 | Loss: 1.802 | LR: 0.000113 | dt: 4240.14ms | tok/sec: 241.50
[TRAIN] Step  8000/10000 | Loss: 2.452 | LR: 0.000103 | dt: 4242.90ms | tok/sec: 241.34
[TRAIN] Step  8200/10000 | Loss: 1.650 | LR: 0.000093 | dt: 4312.58ms | tok/sec: 237.44
[TRAIN] Step  8400/10000 | Loss: 1.999 | LR: 0.000084 | dt: 4418.60ms | tok/sec: 231.75
[TRAIN] Step  8600/10000 | Loss: 1.687 | LR: 0.000076 | dt: 4436.50ms | tok/sec: 230.81
[TRAIN] Step  8800/10000 | Loss: 1.647 | LR: 0.000069 | dt: 4339.66ms | tok/sec: 235.96
[TRAIN] Step  9000/10000 | Loss: 2.204 | LR: 0.000064 | dt: 4573.40ms | tok/sec: 223.90
[TRAIN] Step  9200/10000 | Loss: 1.393 | LR: 0.000059 | dt: 4403.71ms | tok/sec: 232.53
[TRAIN] Step  9400/10000 | Loss: 1.735 | LR: 0.000055 | dt: 4271.06ms | tok/sec: 239.75
[TRAIN] Step  9600/10000 | Loss: 1.622 | LR: 0.000052 | dt: 4585.73ms | tok/sec: 223.30
[TRAIN] Step  9800/10000 | Loss: 1.501 | LR: 0.000051 | dt: 4257.63ms | tok/sec: 240.51
[TRAIN] Step 10000/10000 | Loss: 1.879 | LR: 0.000050 | dt: 4301.52ms | tok/sec: 238.06
```

## 📈 Performance Metrics

### Training Efficiency
- **Tokens/Second**: ~1,300 tok/sec
- **Step Time**: ~0.8 seconds per step
- **Memory Usage**: Optimized with BF16 mixed precision
- **Expert Utilization**: Balanced via loss-free load balancing mechanism

### Model Behavior
- **Loss Convergence**: Smooth decrease from 10.89 to 1.88
- **Learning Rate**: Proper warmup and cosine annealing schedule
- **Expert Load Balancing**: Updated every 200 steps for uniform distribution
- **Gradient Stability**: Maintained through norm clipping

## 🎨 Sample Generation Output

The trained model generates text in Shakespearean style. Example outputs:

**Prompt 1**: "To be or not to be"
```
To be or not to be,Which?
L on with, lord 'ixt and is for of all
 you be oclock
 the name men yet
 a'd have'dg wants w'd to
TA so.
S you ever so me
 that are
```

**Prompt 2**: "Romeo and Juliet"
```
Romeo and Juliet with'- and we have
- them ha,it that,,,,,,,,,As;H,
 were fool,, with part, bring lady more
an, pity not, course on; to wife
all
```

**Prompt 3**: "What light through yonder window breaks"
```
What light through yonder window breaks-- the so you.
Se them.
V,'s kind,.!!' as saysMy
 the of state Why the?
M, the of?
COI, a, present
 all dev him.
VUM
```

**Prompt 4**: "All the world's a stage"
```
All the world's a stage.
G well people for of, you is enemyTo!
, this can not of', the part it forth's;And
 many you someit the; your to alone
ice such mostelyet especially gods
 a-quin
```

**Prompt 5**: "Fair is foul, and foul is fair"
```
Fair is foul, and foul is fair,
st abr her: us fast good, w, they
re can 'aso prime I if be'd two ready
 me the of,;'s proud all, with! are
V, a with king and fire. that
```

## 🛠️ Installation & Usage

### Prerequisites
- Python 3.12+
- PyTorch 2.9.1+
- Transformers 4.57.1+
- UV package manager

### Setup
```bash
# Install dependencies
uv sync

# Clone the repository
git clone <repository-url>
cd smollm2-deepseek
```

### Training & Generation
```python
uv run src/train.py
```

## 📁 Project Structure

```
smollm2-deepseek/
├── src/
│   ├── model.py          # Core model implementation
│   └── train.py          # Training script
├── notebooks/
│   └── model-training.ipynb  # Jupyter notebook with full implementation
├── logs/
│   └── training.log      # Complete training logs
├── docs/
│   └── output.txt        # Sample model outputs
├── pyproject.toml        # Project configuration
└── README.md             # This file
```

## 🔬 Technical Innovations

### Multi-Head Latent Attention (MLHA)
1. **Compression**: Projects input to latent space with 8:1 compression ratio
2. **Content-Position Separation**: Splits attention into content and positional components
3. **Efficient RoPE**: Applies rotary encoding only to half dimensions
4. **Memory Optimization**: Reduces attention computation complexity

### Mixture of Experts (MoE)
1. **Shared-Routed Architecture**: Combines always-active shared experts with routed experts
2. **Dynamic Load Balancing**: Adjusts routing bias based on expert utilization statistics
3. **Loss-Free Balancing**: No additional loss terms, pure bias adjustment
4. **Sigmoid Routing**: Uses sigmoid activation before top-k selection

### Training Optimizations
1. **Mixed Precision**: BF16 training for memory efficiency
2. **Gradient Clipping**: Prevents gradient explosion
3. **Cosine Scheduling**: Smooth learning rate decay
4. **Expert Balancing**: Periodic load distribution optimization

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
