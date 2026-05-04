# Dataset Instructions for Handwritten Math Expression Recognition

## Overview
This is a PyTorch-based data setup for a project on recognizing handwritten mathematical expressions. The objective is to convert stroke-based input data (x) to mathematical postfix expression (y) using sequence-to-sequence learning with a decoder only transformer.

## Data Architecture & Flow

### Data Format
- **Input (X)**: 2D stroke coordinates stored as `torch.float32` tensors with shape `[sequence_length, VECTOR_SIZE]`. Sequence is prepended with `<bos>` (`[2,...,2]`) and appended with `<eos>` (`[3,...,3]`), padded with `PAD_VALUE = -5`
- **Output (Y)**: Mathematical expression strings tokenized to indices with special tokens `<bos>` (`[2]`), `<eos>` (`[3]`), padded with `PAD_VALUE = -5`
- **Storage**: HDF5 format (`datasets/postfix_208k.h5`) with keys `X_train`, `Y_train`, `X_valid`, `Y_valid`, `X_test`, `Y_test`

### Key Components
1. **H5Dataset**: Custom PyTorch Dataset with lazy file loading for memory efficiency, includes preprocessing methods for both x and y.
2. **Vocabulary**: Mathematical symbols (`0-9`, `+`, `-`, `*`, `/`, `.`, `(`, `)`, `=`, `,`) + special tokens. ',' is replaced with `<eon>` for end of number in display.
3. **Collate Function**: `pad_collate()` handles variable-length sequences with `PAD_VALUE = -5`
4. **SVG Visualization**: `SVGPath` class and `strokes_to_svg()` for rendering stroke data

## Overview of Key Code Snippets

### Dataset Loading
```python
# Always use lazy file opening in H5Dataset.__getitem__()
if self.file is None:
    self.file = h5py.File(self.file_path, 'r')
```

### Data Processing Pipeline
1. Stroke coordinates → `torch.float32` tensors
2. String labels → tokenized with `<bos>` + tokens + `<eos>`
3. Batch padding with `PAD_VALUE = -5` for variable sequences
4. DataLoader batch size: 128 (standard across train/valid/test)

### Vocabulary Management
- Uses `torchtext.vocab` with `OrderedDict` for reproducible token ordering
- Default unknown token handling: `vocab_obj.set_default_index(vocab_obj['<unk>'])`
- Symbol replacements for display: `*` → `×`, `/` → `÷`, `,` → `<eon>`

### Visualization System
- `SVGPath` class filters padding/special tokens before rendering
- `strokes_to_svg()` creates multi-panel visualizations with green (start) and red (end) panels
- Coordinate system expects `x[even_indices], y[odd_indices]` interleaved format

## Development Workflow

### Environment Setup
```python
# Path configuration pattern used throughout
b_paths = [os.path.abspath('.'), os.path.abspath(os.path.join('.', 'datasets'))]
for b_path in b_paths:
    if b_path not in sys.path:
        sys.path.append(b_path)
```

### Data Inspection
- Use `islice(dataloader, N)` for testing small batches
- Random sampling: `item_idx = random.randint(0, len(batch) - 1)`
- Shape verification: Always check `x.shape` and `y.shape` after processing

## Dependencies & Requirements
- Core: `torch`, `h5py`, `torchtext`
- Visualization: `IPython.display.SVG`
- Data: `tqdm`, `collections.Counter`
- File I/O: `pathlib.Path` for cross-platform paths

## File Structure
```
startup_dataset.ipynb    # Main analysis notebook
datasets/
  postfix_208k.h5       # Training data (208k samples)
```

## Common Issues & Solutions
- **Memory**: H5Dataset uses lazy loading - never load entire dataset into memory
- **Padding**: Always use `PAD_VALUE = -5` consistently across collate functions and visualization
- **Coordinates**: SVG rendering expects flattened coordinate pairs in sequence
- **Tokens**: Vocabulary must include all mathematical symbols and special tokens for proper sequence handling