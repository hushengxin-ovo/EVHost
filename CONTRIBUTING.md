# Contributing to EVHost

Thank you for your interest in contributing to EVHost! This document provides guidelines for contributing to the project.

## 🤝 How to Contribute

### Reporting Issues

If you find a bug or have a feature request:

1. **Check existing issues** to avoid duplicates
2. **Create a new issue** with a clear title and description
3. **Include details**:
   - For bugs: steps to reproduce, expected vs actual behavior, error messages
   - For features: use case, proposed solution, alternatives considered

### Contributing Code

1. **Fork the repository** and create a new branch
2. **Make your changes** following our coding standards
3. **Test your changes** thoroughly
4. **Submit a pull request** with a clear description

## 📝 Development Setup

### 1. Clone and Install

```bash
git clone https://github.com/hushengxin-ovo/EVHost.git
cd EVHost
pip install -r requirements.txt
pip install -e .  # Install in editable mode
```

### 2. Download the Model Checkpoint

```bash
bash models/download_models.sh
```

### 3. Run Tests

```bash
# Test prediction script
python scripts/predict_host.py \
    --input data/test_sequences.fasta \
    --embeddings data/test_embeddings.npz \
    --features data/test_features.npz \
    --output test_predictions.csv

# Test example scripts
python examples/simple_prediction.py
```

## 🎨 Coding Standards

### Python Style

- Follow **PEP 8** style guide
- Use **type hints** for function signatures
- Write **docstrings** for all public functions and classes
- Keep functions focused and under 50 lines when possible

### Example

```python
def predict_host(
    sequence: str,
    model: FusionClassifier,
    threshold: float = 0.5
) -> tuple[str, float]:
    """
    Predict viral host from sequence.

    Args:
        sequence: Viral genome sequence
        model: Pre-trained EVHost model
        threshold: Classification threshold (default: 0.5)

    Returns:
        Tuple of (predicted_host, probability)
    """
    # Implementation
    pass
```

### Code Organization

- **src/evhost/** - Core library code
- **scripts/** - Executable scripts for training/prediction
- **examples/** - Simple example scripts for users
- **tests/** - Unit tests (if adding)

## 🧪 Testing Guidelines

### Before Submitting

- [ ] Code runs without errors
- [ ] Existing functionality still works
- [ ] New features have example usage
- [ ] Documentation is updated

### Manual Testing

```bash
# Test on small dataset
python scripts/predict_host.py \
    --input data/test_sequences.fasta \
    --embeddings data/test_embeddings.npz \
    --features data/test_features.npz \
    --output test_output.csv

# Verify output format
head test_output.csv
```

## 📚 Documentation

### Update Documentation When:

- Adding new features
- Changing command-line arguments
- Modifying output formats
- Adding dependencies

### Documentation Files

- **README.md** - Main documentation
- **examples/README.md** - Example usage
- **models/README.md** - Model details
- **data/README.md** - Data format specifications

## 🔄 Pull Request Process

### 1. Before Submitting

- [ ] Branch is up to date with main
- [ ] Code follows style guidelines
- [ ] All tests pass
- [ ] Documentation is updated

### 2. PR Description Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Performance improvement

## Testing
How was this tested?

## Checklist
- [ ] Code follows style guidelines
- [ ] Documentation updated
- [ ] Tests pass
```

### 3. Review Process

- Maintainers will review within 1-2 weeks
- Address review comments
- Once approved, changes will be merged

## 🐛 Bug Fix Guidelines

### Good Bug Fixes

- **Minimal changes** - Only fix the specific issue
- **Add test case** - Prevent regression
- **Document the fix** - Explain what was wrong

### Example

```python
# Before (bug)
def load_sequences(file_path):
    with open(file_path) as f:  # Missing error handling
        return f.read()

# After (fixed)
def load_sequences(file_path: str) -> str:
    """Load sequences from FASTA file."""
    try:
        with open(file_path) as f:
            return f.read()
    except FileNotFoundError:
        raise ValueError(f"File not found: {file_path}")
```

## ✨ Feature Guidelines

### Before Adding Features

1. **Open an issue** to discuss the feature
2. **Get feedback** from maintainers
3. **Design the API** - keep it simple and consistent
4. **Consider backwards compatibility**

### Good Features

- **Solve real problems** - based on user needs
- **Simple API** - easy to understand and use
- **Well documented** - with examples
- **Tested** - works reliably

## 📊 Performance Improvements

### Guidelines

- **Measure first** - profile before optimizing
- **Document gains** - show before/after benchmarks
- **Maintain correctness** - don't sacrifice accuracy

### Example

```python
# Include benchmark in PR description
Before: 10.5 seconds for 1000 sequences
After:  3.2 seconds for 1000 sequences (3.3x speedup)

Method: Vectorized feature extraction instead of loop
```

## 🙋 Questions?

- **GitHub Issues** - For bugs and features
- **Discussions** - For questions and ideas
- **Email** - hushengxinovo@student.pumc.edu.cn

## 📜 License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for contributing to EVHost! 🎉
