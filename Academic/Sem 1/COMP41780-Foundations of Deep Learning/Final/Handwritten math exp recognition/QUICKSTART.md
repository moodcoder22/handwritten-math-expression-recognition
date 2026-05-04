# Handwritten Mathematical Expression Recognition

Quick reference for setup and development.

## Quick Start

```bash
# Setup environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run notebooks
jupyter notebook glyph/startup_glyph_dataset.ipynb
```

## Project Info

- **Language**: Python 3.8+
- **Framework**: PyTorch
- **Main Task**: Sequence-to-sequence learning for handwritten math expression recognition
- **Data Format**: HDF5 with stroke sequences

## Directory Guide

| Directory | Purpose |
|-----------|---------|
| `glyph/` | Individual symbol/glyph recognition |
| `infix/` | Complete expression recognition (infix notation) |
| `postfix/` | Complete expression recognition (postfix/RPN notation) |

## Key Files

- `README.md` - Full documentation
- `DATASET_README.md` - Detailed data format specifications
- `requirements.txt` - Python dependencies
- `LICENSE` - MIT License

See [README.md](README.md) for complete documentation.
