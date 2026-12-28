# Breast Cancer Classification — Single-Layer Neural Network

A from-scratch implementation of a single-layer neural network (logistic regression) in pure NumPy that predicts whether a breast tumor is **malignant** or **benign** from 30 cell-nucleus measurements. Two training implementations are compared: a manual per-sample loop (SGD) and a NumPy-vectorized full-batch version.

> **Note:** This is a learning exercise on a classic dataset, not a medical tool.

## Dataset

Uses the **Breast Cancer Wisconsin (Diagnostic)** dataset bundled with `scikit-learn` (`load_breast_cancer`): 569 samples, 30 features, binary target.

## How it works

1. **Load & split** the data — 80% training / 20% testing (`random_state=42`).
2. **Feature scaling** — standardize using the training set mean and standard deviation.
3. **Model** — a single neuron with a sigmoid activation; weights and bias initialized to zero; binary cross-entropy loss (clipped to avoid `log(0)`); learning rate `0.01` for 1,000 iterations:
   - `for_loop_training` — stochastic gradient descent: updates weights after every single training sample, written with explicit loops from scratch.
   - `vect_training` — vectorized full-batch gradient descent: computes gradients over all samples at once using NumPy matrix operations (`np.dot`, `np.mean`).
4. **Evaluate both models** — predict with a `0.5` threshold and report test accuracy and how many malignant cases were predicted as benign.

## Results

| Implementation | Test accuracy | Malignant predicted as benign | Training time (approx.) |
|---|---|---|---|
| For-loop (per-sample SGD) | 97.37% | 1 | ~12 s |
| Vectorized (full-batch GD) | 98.25% | 1 | ~0.02 s |

Training times are approximate and depend on the machine. Accuracy is deterministic with `random_state=42`.

## Getting started

Requires Python 3 and the dependencies in `requirements.txt`:

```bash
pip install -r requirements.txt
python code.py
```

The script trains both implementations, prints training loss progress (every 100 iterations), the learned weights and bias for each, training time, test accuracy, and the number of malignant cases misclassified as benign.
