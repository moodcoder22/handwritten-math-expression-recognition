# Contributing to Handwritten Mathematical Expression Recognition

Thank you for your interest in contributing! This document provides guidelines for contributing to this project.

## Getting Started

1. Fork the repository
2. Clone your fork locally
3. Create a new branch for your feature or bugfix
4. Make your changes
5. Test thoroughly
6. Submit a pull request

## Development Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Code Style

- Follow PEP 8 guidelines
- Use meaningful variable and function names
- Add docstrings to functions and classes
- Keep functions focused and modular

## Commit Messages

- Use clear, descriptive commit messages
- Start with a verb (Add, Fix, Update, etc.)
- Keep the subject line under 50 characters
- Add a detailed description if needed

Example:
```
Add data augmentation pipeline for stroke sequences

- Implement rotation and scaling transformations
- Add noise injection for robustness
- Update dataset pipeline to use augmentations
```

## Testing

- Write tests for new features
- Ensure all existing tests pass
- Test with both small (1k) and large datasets when possible

## Documentation

- Update README.md if adding new features
- Document complex algorithms and functions
- Include usage examples in docstrings
- Update DATASET_README.md if changing data formats

## Issues

When reporting issues:
- Provide a clear description
- Include steps to reproduce
- Share relevant code snippets or error traces
- Specify your environment (Python version, PyTorch version, etc.)

## Questions?

Feel free to open an issue with a question tag or reach out to the maintainers.

Thank you for contributing!
