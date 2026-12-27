# Breast Cancer Classification — Single-Layer Neural Network

A from-scratch implementation of a single-layer neural network (logistic regression) in pure NumPy that predicts whether a breast tumor is **malignant** or **benign** from 30 cell-nucleus measurements.

> **Note:** This is a learning exercise on a classic dataset, not a medical tool.

## Dataset

Uses the **Breast Cancer Wisconsin (Diagnostic)** dataset bundled with `scikit-learn` (`load_breast_cancer`): 569 samples, 30 features, binary target.

## How it works

1. **Load & split** the data — 80% training / 20% testing (`random_state=42`).
2. **Feature scaling** — standardize using the training set mean and standard deviation.
3. **Model** — a single neuron with a sigmoid activation:
   - Weights and bias initialized to zero
   - Binary cross-entropy loss (with clipping to avoid `log(0)`)
   - Stochastic gradient descent, one sample at a time, for 1,000 iterations with learning rate `0.01`
4. **Evaluate** — predict with a `0.5` threshold and report accuracy on the test set, plus how many malignant cases were predicted as benign.

## Getting started

Requires Python 3 and the dependencies in `requirements.txt`:

```bash
pip install -r requirements.txt
python code.py
```

The script prints training progress (loss every 100 iterations), the learned weights and bias, final test accuracy, and the count of malignant cases misclassified as benign.
