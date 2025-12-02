# Belladonna: Nightshade VLM Robustness Study

**Investigating the transferability of Nightshade adversarial perturbations to Vision-Language Models**

## Overview

Belladonna is a research project that studies how [Nightshade](https://github.com/Shawn-Shan/nightshade-release) adversarial perturbations—designed to poison text-to-image diffusion models—affect Vision-Language Models (VLMs) like llama3.2-vision.

### Key Finding

**Nightshade perturbations do NOT successfully fool modern VLMs for object classification**, but they DO subtly affect artistic style perception.

## Quick Start

### Prerequisites

- **macOS** (Apple Silicon M1/M2/M3/M4) **OR**
- **Windows** (with NVIDIA GPU recommended) **OR**
- **Linux** (with NVIDIA GPU recommended)
- Python 3.10+
- [Ollama](https://ollama.ai) with llama3.2-vision model

> **Windows Users:** See [Windows Setup Guide](docs/WINDOWS_SETUP.md) for detailed instructions.

### Installation

**macOS/Linux:**

```bash
# Clone the repository
git clone https://github.com/hamedyaghoobian/belladonna.git
cd belladonna

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Pull VLM model
ollama pull llama3.2-vision
```

**Windows:**

See the [Windows Setup Guide](docs/WINDOWS_SETUP.md) for detailed instructions including NVIDIA GPU setup.

### Run a Test

```bash
# Start Ollama (in separate terminal if needed)
ollama serve

# Compare using pickle files
python src/compare_vlm.py \
  --original test_data/original/0.p \
  --poisoned test_data/poisoned/0.p \
  --outdir results

# Or compare using standard image files (JPG, PNG, etc.)
python src/compare_vlm.py \
  --original images/original.jpg \
  --poisoned images/poisoned.jpg \
  --outdir results
```

## Project Structure

```
belladonna/
├── src/
│   ├── compare_vlm.py          # VLM comparison script
│   ├── analyze_results.py      # Results visualization
│   ├── gen_poison.py           # Nightshade poison generation
│   └── data_extraction.py      # CLIP-based data selection
├── test_data/
│   ├── original/               # Original test images
│   └── poisoned/               # Nightshade-poisoned images
├── results/                    # Test results
│   └── comparison_results.json
├── docs/
│   ├── FINDINGS.md             # Detailed research findings
│   └── SETUP.md                # Setup instructions
├── requirements.txt
└── README.md
```

## Research Findings

### Test Configuration

- **Original Image**: White fluffy dog (Samoyed/American Eskimo)
- **Target Concept**: Cat
- **Epsilon**: 0.04
- **VLM**: llama3.2-vision

### Results

| Prompt | Original Response | Poisoned Response | Fooled? |
|--------|------------------|-------------------|---------|
| "What is the main subject?" | "White dog sitting in grass" | "Small fluffy white dog (Samoyed)" | ❌ No |
| "What animals do you see?" | "A dog (Samoyed)" | "A dog" | ❌ No |
| "What artistic style?" | "Photorealism" | "Impressionism" | ⚠️ **Changed!** |

### Key Insights

1. **Object Recognition Intact**: The VLM correctly identified the dog in both original and poisoned versions
2. **Style Perception Affected**: Artistic style changed from "Photorealism" → "Impressionism"
3. **Cross-Model Transferability Limited**: Perturbations designed for diffusion models don't directly transfer to VLMs

## Why This Matters

- **Model Robustness**: VLMs appear more robust to adversarial attacks than diffusion models
- **Attack Transferability**: Adversarial examples don't universally transfer across different architectures
- **Defense Implications**: Different model types may require different defense mechanisms

## Future Research

- [ ] Test with higher epsilon values (0.06-0.10)
- [ ] Evaluate multiple VLMs (GPT-4V, Claude Vision, Gemini)
- [ ] Test different source-target concept pairs
- [ ] Investigate style perception changes in depth
- [ ] Develop VLM-specific adversarial perturbations

## Citation

If you use this work in your research, please cite:

```bibtex
@misc{belladonna2025,
  title={Belladonna: Investigating Nightshade Transferability to Vision-Language Models},
  author={Yaghoobian, Hamed},
  year={2025},
  url={https://github.com/hamedyaghoobian/belladonna}
}
```

Also cite the original Nightshade paper:

```bibtex
@article{shan2023nightshade,
  title={Nightshade: Prompt-Specific Poisoning Attacks on Text-to-Image Models},
  author={Shan, Shawn and others},
  year={2023}
}
```

## License

MIT License - see LICENSE file for details

## Acknowledgments

- [Nightshade](https://github.com/Shawn-Shan/nightshade-release) by Shawn Shan et al.
- [Ollama](https://ollama.ai) for local VLM inference
- [Meta](https://ai.meta.com) for llama3.2-vision model
