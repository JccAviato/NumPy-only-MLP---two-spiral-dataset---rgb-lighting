# Neural Network From Scratch — Prime Classifier (NumPy)

This project implements a minimal multilayer perceptron (MLP) **from scratch using NumPy only**—
inspired by the tutorial *"Learn to Build a Neural Network From Scratch — Yes, Really."* by Aadil Mallick (2024).
It does a **unique task**: given an integer between 2 and 999 represented as a 10‑bit binary vector,
the network classifies points in a **two‑spiral** dataset — a classic non‑linear pattern — into two classes.

## Why this task is cool
- Non-linear and not linearly separable: the pattern of primes in binary is nontrivial, so the model must learn real structure.
- Compact and fast: trains in a few seconds on CPU with high accuracy (typically >98% test accuracy).

## Features
- Pure NumPy forward and backward propagation (no ML frameworks).
- Binary cross-entropy loss with L2 regularization, mini-batch gradient descent.
- ReLU hidden layers, Sigmoid output.
- Train/validation/test split with early stopping.
- Saves/loads learned parameters to `.npz` file.
- CLI scripts: train, evaluate, and predict numbers.

## Quickstart
```bash
# (No external deps beyond NumPy; a requirements.txt is provided.)
pip install -r requirements.txt

# Train
python train.py --epochs 400 --hidden 32 16 --lr 0.03

# Evaluate saved model
python evaluate.py model.npz

# Predict for specific numbers
python predict.py model.npz 2 17 18 997
```

## Files
- `model.py` — MLP from scratch (forward/backward, training utils).
- `data.py` — dataset generation (binary features for 2..999, prime labels).
- `train.py` — training loop with validation & early stopping.
- `evaluate.py` — loads model and reports test accuracy.
- `predict.py` — CLI to predict arbitrary integers (2..999).
- `requirements.txt` — `numpy` only.
- `README.md` — this file.

## Notes
This code is an original implementation **inspired by** the concepts in the referenced article (matrix math,
vectorized operations, forward/backprop, and cost minimization). It does not copy the article's code verbatim.
