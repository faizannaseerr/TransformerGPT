# GPT Model Training Guide

This repository contains a GPT (Generative Pre-trained Transformer) implementation built from scratch using PyTorch.

## Files

- `gpt.py` - Main implementation with model architecture and training utilities
- `train_custom.py` - Custom training script with improved configuration
- `README.md` - This guide

## Quick Start

### 1. Basic Training

Run the basic training example:
```bash
python gpt.py
```

This will:
- Train a small GPT model on sample text
- Save the model as `trained_gpt.pth`
- Test text generation

### 2. Custom Training (Recommended)

Use the improved training script:
```bash
python train_custom.py
```

This provides:
- Better hyperparameters
- Larger model architecture
- More training epochs
- Multiple test seeds
- Saves model as `custom_gpt_model.pth`

### 3. Test Saved Model

Test a previously trained model interactively:
```bash
python train_custom.py test
```

## Training Your Own Data

To train on your own text data:

1. Edit the `sample_text` variable in `train_custom.py`
2. Replace it with your text data (the more text, the better)
3. Adjust hyperparameters if needed:
   - `model_dim`: Model size (128, 256, 512, etc.)
   - `num_heads`: Number of attention heads
   - `num_blocks`: Number of transformer layers
   - `context_length`: Maximum sequence length
   - `learning_rate`: Training speed
   - `epochs`: Number of training iterations

## Architecture Overview

The model includes:
- **Token Embedding**: Maps characters to vectors
- **Position Embedding**: Encodes position information
- **Multi-Head Attention**: Self-attention mechanism
- **Feed Forward Networks**: MLP layers
- **Layer Normalization**: Stabilizes training
- **Residual Connections**: Helps gradient flow

## Training Process

1. **Tokenization**: Text is converted to character-level tokens
2. **Batch Generation**: Random sequences are sampled for training
3. **Forward Pass**: Model predicts next character for each position
4. **Loss Calculation**: Cross-entropy loss between predictions and targets
5. **Backpropagation**: Gradients update model parameters
6. **Generation**: Trained model generates new text autoregressively

## Tips for Better Results

1. **More Data**: Larger datasets lead to better generation quality
2. **Longer Training**: More epochs help the model learn patterns
3. **Larger Model**: Increase `model_dim` and `num_blocks` for complexity
4. **Lower Learning Rate**: Use 1e-4 or 3e-4 for stable training
5. **Regularization**: Dropout helps prevent overfitting

## Example Output

After training, you can generate text like:
```
Seed: "To be or not"
Generated: "To be or not to be, that is the question..."
```

The quality depends on your training data and model size.

## Requirements

- Python 3.7+
- PyTorch
- No additional dependencies required

## Notes

- This is a character-level model (predicts next character)
- For word-level generation, modify the tokenizer
- Training can take several minutes depending on your hardware
- GPU acceleration is supported automatically if available
