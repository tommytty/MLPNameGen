# Character-Level Name Generator

A progression of character-level language models that generate new name-like strings, 
built from scratch.

## Overview

The goal was to deeply understand how neural networks work by implementing each 
component from the ground up rather than relying on high-level libraries. The project 
progresses through three models of increasing sophistication, each evaluated on a 
held-out validation set using negative log-likelihood (NLL).

## Model

**Multi-Layer Perceptron (MLP)**
Based on Bengio et al. (2003). Uses a context window of 3 characters, learned character 
embeddings, a tanh hidden layer, and a softmax output. Trained with minibatch gradient 
descent and a learning rate schedule. Introduces train/validation/test splits to 
properly measure generalization.

## Results

| Model | Validation NLL |
|-------|----------------|
| Uniform random (baseline) | 3.30 |
| Bigram | 2.45 |
| MLP | 2.10 |

Each model meaningfully outperforms the previous one on held-out data. The MLP's gains 
come from a wider context window and learned embeddings, which let the model generalize 
across characters that behave similarly.

## Key Concepts Implemented

- Character-to-index encoding and vocabulary construction from raw data
- Bigram frequency counting and probability normalization
- One-hot encoding and its equivalence to embedding lookups
- Learned character embeddings
- Forward pass: embedding, flattening, hidden layer with tanh nonlinearity, output logits
- Negative log-likelihood loss and cross-entropy
- Backpropagation and manual gradient descent
- Minibatch training and learning rate scheduling
- Train/validation/test splits for honest evaluation

## Tools

Python, PyTorch, Matplotlib, Jupyter

## Files

- `MLP_NameGen.ipynb` — Counting-based and neural network bigram models
- `names.txt` — Dataset of ~32,000 names

## Notes

Generated samples are recognizably name-like (pronounceable syllables, plausible 
endings) but imperfect, as expected for a model of this size. The validation loss of 
2.10 is reported as the headline result rather than the lower training loss, since 
validation performance reflects generalization to unseen data.

## Possible Extensions

- Wider context window (block_size 4–8)
- Larger hidden layer and embedding dimensions
- Improved weight initialization to reduce the initial loss spike
- Batch normalization and other regularization techniques