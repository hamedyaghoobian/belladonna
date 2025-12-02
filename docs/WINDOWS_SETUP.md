# Windows Setup Guide for Belladonna

This guide helps you set up Belladonna on Windows with NVIDIA GPU support.

## Prerequisites

- Windows 10/11
- NVIDIA GPU with CUDA support (recommended)
- Python 3.10 or 3.11 (3.12+ may have compatibility issues)
- [Ollama for Windows](https://ollama.ai/download/windows)
- Git for Windows

## Installation Steps

### 1. Install Python

Download and install Python 3.10 or 3.11 from [python.org](https://www.python.org/downloads/).

**Important:** During installation, check "Add Python to PATH"

### 2. Install CUDA Toolkit (for NVIDIA GPU)

If you have an NVIDIA GPU, install the CUDA Toolkit:

1. Download from [NVIDIA CUDA Downloads](https://developer.nvidia.com/cuda-downloads)
2. Install CUDA Toolkit 11.8 or 12.1 (recommended for PyTorch compatibility)
3. Restart your computer after installation

### 3. Install Ollama

1. Download Ollama for Windows from [ollama.ai](https://ollama.ai/download/windows)
2. Run the installer
3. Open Command Prompt and verify: `ollama --version`
4. Pull the vision model: `ollama pull llama3.2-vision`

### 4. Clone the Repository

```bash
git clone https://github.com/hamedyaghoobian/belladonna.git
cd belladonna
```

### 5. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it (Command Prompt)
venv\Scripts\activate

# Or activate it (PowerShell)
venv\Scripts\Activate.ps1
```

### 6. Install Dependencies

```bash
# Upgrade pip first
python -m pip install --upgrade pip

# Install PyTorch with CUDA support (for NVIDIA GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Or install CPU-only version (if no NVIDIA GPU)
# pip install torch torchvision

# Install other dependencies
pip install -r requirements.txt
```

## Usage

### Compare Images with VLM

The script now accepts both pickle files (.p) and standard image formats (JPG, PNG, etc.):

```bash
# Using standard image files (JPG, PNG)
python src/compare_vlm.py ^
  --original Data/monet/monetControl/x.jpg ^
  --poisoned Data/monet/monetPoisoned/xPoison.jpg ^
  --outdir results

# Using pickle files
python src/compare_vlm.py ^
  --original test_data/original/0.p ^
  --poisoned test_data/poisoned/0.p ^
  --outdir results
```

**Note:** The `^` character is the line continuation in Windows Command Prompt. In PowerShell, use backtick `` ` `` instead.

### Generate Poisoned Images

The device is now automatically detected (CUDA for NVIDIA, CPU otherwise):

```bash
# Auto-detect device
python src/gen_poison.py ^
  -d Data/monet/monetControl ^
  -od poisoned_output ^
  -t cat

# Or manually specify device
python src/gen_poison.py ^
  -d Data/monet/monetControl ^
  -od poisoned_output ^
  -t cat ^
  --device cuda
```

## Troubleshooting

### "RuntimeError: PyTorch is not linked with support for mps devices"

**Fixed!** The code now automatically detects your device. MPS (Metal Performance Shaders) is only for macOS. On Windows, it will use CUDA (NVIDIA) or CPU.

### "invalid load key, '\xff'" when loading pickle

**Fixed!** The `compare_vlm.py` script now accepts both:
- Pickle files (`.p`) from Nightshade
- Standard image files (`.jpg`, `.png`, `.bmp`, etc.)

You can now directly compare JPG images without converting them to pickle format first.

### CUDA Out of Memory

If you get CUDA out of memory errors:

1. Reduce batch size
2. Use a smaller epsilon value: `-e 0.02`
3. Close other GPU-intensive applications
4. Use CPU instead: `--device cpu`

### Slow Performance on CPU

Poison generation is compute-intensive. On CPU:
- Expect 10-30 minutes per image (vs 2-5 minutes on GPU)
- Consider using a smaller epsilon: `-e 0.02`
- Process fewer images at a time

## Verifying Your Setup

Check if CUDA is available:

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}')"
```

Check Ollama:

```bash
ollama list
```

You should see `llama3.2-vision` in the list.

## Performance Comparison

| Device | Time per Image | Recommended |
|--------|---------------|-------------|
| NVIDIA RTX 3060+ | 2-5 min | ✅ Best |
| NVIDIA GTX 1660+ | 5-10 min | ✅ Good |
| CPU (modern) | 10-30 min | ⚠️ Slow |

## Getting Help

If you encounter issues:

1. Check this troubleshooting guide
2. Verify all prerequisites are installed
3. Check Python version: `python --version` (should be 3.10 or 3.11)
4. Check PyTorch installation: `python -c "import torch; print(torch.__version__)"`
5. Open an issue on GitHub with error details
