# Handwritten Mathematical Expression Recognition from Stroke-Based Input Data

A deep learning project for recognizing handwritten mathematical expressions from stroke-based input data using sequence-to-sequence learning with transformer models. This project converts hand-drawn mathematical notation directly into their digital representations.

## Overview

This project tackles the challenge of recognizing handwritten mathematical expressions in real-time from pen stroke input. Using transformer-based neural networks, the system learns to map continuous pen strokes to mathematical symbols and expressions, with support for glyph-level (individual symbols) and expression-level (complete equations) recognition.

### Key Features

- **Multi-level Recognition**: Glyph recognition (individual symbols), infix notation, and postfix notation
- **Sequence-to-Sequence Learning**: Transformer-based encoder-decoder architecture
- **Stroke Data Processing**: Handles 2D coordinate sequences with intelligent padding and preprocessing
- **HDF5 Data Storage**: Efficient large-scale dataset management
- **PyTorch Implementation**: Modular, extensible codebase with proper data pipelines
- **Multiple Model Checkpoints**: Pre-trained models for different recognition levels

## Project Structure

```
.
├── glyph/                              # Glyph (character/symbol) recognition
│   ├── best_glyph_model.pth           # Best trained model
│   ├── checkpoint_epoch_*.pth         # Training checkpoints
│   ├── startup_glyph_dataset.ipynb    # Dataset setup notebook
│   └── datasets/
│       ├── glyph_1k.h5                # Small test dataset (1k samples)
│       └── glyph_80k.h5               # Full training dataset (80k samples)
│
├── infix/                              # Infix notation recognition (a + b)
│   ├── best_infix_model.pth           # Best trained model
│   ├── startup_infix_dataset.ipynb    # Dataset setup notebook
│   └── datasets/
│       ├── infix_1k.h5                # Small test dataset (1k samples)
│       └── infix_88k.h5               # Full training dataset (88k samples)
│
├── postfix/                            # Postfix notation recognition (a b +)
│   ├── best_postfix_model.pth         # Best trained model
│   ├── startup_postfix_dataset.ipynb  # Dataset setup notebook
│   └── datasets/
│       ├── postfix_1k.h5              # Small test dataset (1k samples)
│       └── postfix_208k.h5            # Full training dataset (208k samples)
│
├── DATASET_README.md                   # Detailed dataset documentation
├── README.md                           # This file
├── LICENSE                             # MIT License
└── .gitignore                          # Git ignore rules
```

## Data Format

### Input Data (X)
- **Format**: 2D stroke coordinates as `torch.float32` tensors
- **Shape**: `[sequence_length, VECTOR_SIZE]` (typically 2 for x,y coordinates)
- **Special Tokens**: 
  - `<bos>` (Beginning of Sequence): `[2, 2]`
  - `<eos>` (End of Sequence): `[3, 3]`
  - `<pad>`: `-5` (padding value)

### Output Data (Y)
- **Format**: Tokenized mathematical expressions with special tokens
- **Tokens**: `<bos>`, `<eos>`, symbols (`0-9`, `+`, `-`, `*`, `/`, `.`, `(`, `)`, `=`, `,`)
- **Padding**: `-5` for variable-length sequences

### Storage
- **Format**: HDF5 with lazy loading for memory efficiency
- **Keys**: `X_train`, `Y_train`, `X_valid`, `Y_valid`, `X_test`, `Y_test`
- **Batch Size**: 128 (standardized across all datasets)

## Installation

### Prerequisites
- Python 3.8+
- PyTorch 1.9+
- CUDA (optional, for GPU acceleration)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/moodcoder22/handwritten-math-expression-recognition.git
cd handwritten-math-expression-recognition
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install torch torchvision torchtext h5py numpy matplotlib
```

## Usage

### Training

Each recognition level has its own Jupyter notebook for dataset setup and training:

1. **Glyph Recognition**:
   ```bash
   cd glyph
   jupyter notebook startup_glyph_dataset.ipynb
   ```

2. **Infix Notation Recognition**:
   ```bash
   cd infix
   jupyter notebook startup_infix_dataset.ipynb
   ```

3. **Postfix Notation Recognition**:
   ```bash
   cd postfix
   jupyter notebook startup_postfix_dataset.ipynb
   ```

### Loading Pre-trained Models

```python
import torch

# Load glyph model
glyph_model = torch.load('glyph/best_glyph_model.pth')

# Load infix model
infix_model = torch.load('infix/best_infix_model.pth')

# Load postfix model
postfix_model = torch.load('postfix/best_postfix_model.pth')

# Set to evaluation mode
model.eval()
```

### Inference

```python
with torch.no_grad():
    predictions = model(input_strokes)
```

## Dataset Details

### Glyph Dataset
- **Training**: 80,000 samples
- **Test**: 1,000 samples
- **Description**: Individual mathematical symbols and glyphs

### Infix Dataset
- **Training**: 88,000 samples
- **Test**: 1,000 samples
- **Description**: Complete mathematical expressions in infix notation (standard mathematical notation)

### Postfix Dataset
- **Training**: 208,000 samples
- **Test**: 1,000 samples
- **Description**: Complete mathematical expressions in postfix notation (RPN - Reverse Polish Notation)

For detailed dataset documentation, see [DATASET_README.md](DATASET_README.md).

## Architecture

### Model Components

1. **Encoder**: Processes continuous stroke sequences
2. **Decoder**: Generates tokenized mathematical expressions using transformer architecture
3. **Attention Mechanism**: Multi-head self-attention for capturing symbol relationships
4. **Vocabulary Management**: Custom tokenization with special symbols for mathematical notation

### Key Implementation Details

- **Lazy File Loading**: HDF5 files loaded on-demand during training
- **Dynamic Batching**: Efficient padding via custom collate function
- **Variable Sequence Lengths**: Support for strokes of different lengths
- **SVG Visualization**: Stroke rendering for debugging and visualization

## Model Performance

Each model directory contains checkpoints from different training epochs:
- `checkpoint_epoch_5.pth`
- `checkpoint_epoch_10.pth`
- `checkpoint_epoch_15.pth`
- `checkpoint_epoch_20.pth`
- `best_glyph_model.pth` / `best_infix_model.pth` / `best_postfix_model.pth`

## Code Organization

### Core Concepts

1. **H5Dataset**: Custom PyTorch Dataset with lazy file loading
2. **Collate Functions**: Batch padding with `PAD_VALUE = -5`
3. **SVGPath Visualization**: Render strokes with start (green) and end (red) markers
4. **Vocabulary System**: `torchtext.vocab` for reproducible token ordering

### Development Workflow

The project uses Jupyter notebooks for exploration and development:
- Each module directory contains `startup_*.ipynb` for dataset initialization
- Notebooks demonstrate data loading, preprocessing, model training, and evaluation

## Visualization

The project includes SVG-based stroke visualization:
- **Green markers**: Stroke start points
- **Red markers**: Stroke end points
- **Continuous lines**: Pen trajectories

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this project in your research, please cite:
```bibtex
@project{handwritten_math_recognition_2026,
  title={Handwritten Mathematical Expression Recognition from Stroke-Based Input Data},
  author={Ranjitha Kolar Srinivas},
  year={2026},
  note={COMP41780 - Foundations of Deep Learning, University College Dublin}
}
```

## Acknowledgments

- Built as part of COMP41780 - Foundations of Deep Learning at University College Dublin
- PyTorch and torchtext communities for excellent deep learning frameworks
- Dataset contributors and researchers in handwriting recognition

## Support

For issues, questions, or suggestions, please open an issue on GitHub or contact the project maintainers.

---

**Last Updated**: May 2026
