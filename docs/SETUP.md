# Setup Guide

## Prerequisites

### System Requirements

- **OS**: macOS with Apple Silicon (M1/M2/M3/M4)
- **Python**: 3.10 or higher
- **RAM**: 16GB minimum (32GB recommended)
- **Storage**: 10GB free space

### Required Software

1. **Ollama** - For running llama3.2-vision locally
2. **Git** - For cloning the repository
3. **Python 3** - With pip and venv

## Installation

### 1. Install Ollama

```bash
# Using Homebrew
brew install ollama

# Or download from https://ollama.ai
```

### 2. Pull llama3.2-vision Model

```bash
ollama pull llama3.2-vision
```

This will download ~7.8GB. Wait for completion.

### 3. Clone Repository

```bash
git clone https://github.com/hamedyaghoobian/belladonna.git
cd belladonna
```

### 4. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- PyTorch with MPS support
- Diffusers & Transformers
- Ollama Python client
- Image processing libraries

**Note**: Installation may take 5-10 minutes.

## Running Tests

### Start Ollama Server

In a **separate terminal**:

```bash
ollama serve
```

Keep this running while using Belladonna.

### Run VLM Comparison

```bash
source venv/bin/activate

python src/compare_vlm.py \
  --original test_data/original/0.p \
  --poisoned test_data/poisoned/0.p \
  --outdir my_results
```

### View Results

```bash
cat my_results/comparison_results.json
```

## Generating Your Own Poisoned Images

### 1. Prepare Source Images

Create a directory with `.p` pickle files containing:
```python
{
    "img": numpy_array,  # 512x512 RGB image
    "text": "description"
}
```

### 2. Generate Poisoned Version

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python src/gen_poison.py \
  --directory ./my_images \
  --outdir ./my_poisoned \
  --target_name "cat" \
  --eps 0.04
```

Parameters:
- `--target_name`: Concept to poison towards (e.g., "cat", "dog", "car")
- `--eps`: Perturbation strength (0.02-0.10 recommended)

### 3. Compare with VLM

```bash
python src/compare_vlm.py \
  --original my_images/0.p \
  --poisoned my_poisoned/0.p \
  --outdir comparison_results
```

## Troubleshooting

### "Cannot connect to Ollama"

**Solution**: Ensure Ollama server is running
```bash
ollama serve
```

### "Model not found"

**Solution**: Pull the model
```bash
ollama pull llama3.2-vision
```

### Out of Memory

**Solutions**:
1. Close other applications
2. Reduce batch size
3. Use lower epsilon values
4. Restart Python kernel

### MPS Errors

**Solution**: Always use the environment variable
```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python src/gen_poison.py ...
```

### Slow Poison Generation

This is normal. Generating one poisoned image takes ~2-3 minutes on Apple Silicon.

## Advanced Configuration

### Using Different VLMs

Edit `src/compare_vlm.py` and change the model:

```python
response = ollama.chat(
    model='llava',  # or other Ollama models
    messages=[...]
)
```

### Adjusting Optimization

Edit `src/opt.py`:

```python
# Line ~80
for i in range(500):  # Change iteration count
    ...
```

### Custom Prompts

Edit `src/compare_vlm.py`:

```python
prompts = [
    "Your custom prompt here",
    "Another prompt",
]
```

## Next Steps

- Read [FINDINGS.md](FINDINGS.md) for research results
- Experiment with different epsilon values
- Try different source-target concept pairs
- Contribute your findings!

## Getting Help

- **Issues**: https://github.com/hamedyaghoobian/belladonna/issues
- **Discussions**: https://github.com/hamedyaghoobian/belladonna/discussions

## Citation

If you use Belladonna in your research:

```bibtex
@misc{belladonna2024,
  title={Belladonna: Investigating Nightshade Transferability to Vision-Language Models},
  author={Yaghoobian, Hamed},
  year={2024},
  url={https://github.com/hamedyaghoobian/belladonna}
}
```
