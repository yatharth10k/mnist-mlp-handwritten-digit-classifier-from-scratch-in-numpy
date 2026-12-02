# Handwritten Digit Classifier: an MLP from Scratch in NumPy

A two-layer neural network (multilayer perceptron) that recognises handwritten digits from the MNIST dataset, built **without any ML framework**. Every part (forward pass, softmax, cross-entropy loss, backpropagation and gradient descent) is written in plain NumPy, and the backpropagation equations were derived by hand.

**Result: 97.65% accuracy on the 10,000 MNIST test images.**


## Results

| Epoch | Learning rate | Avg training loss | Test accuracy |
|---|---|---|---|
| 1 | 0.1 | 0.247 | 95.98% |
| 2 | 0.05 | 0.092 | 96.82% |
| 3 | 0.025 | 0.059 | 97.32% |
| 4 | 0.0125 | 0.045 | 97.54% |
| 5 | 0.00625 | 0.040 | **97.65%** |

<p float="left">
  <img src="loss.png" width="45%" />
  <img src="accuracy.png" width="45%" />
</p>

Halving the learning rate every epoch made accuracy rise steadily instead of bouncing (a run with a fixed learning rate of 0.1 ended at 96.33% after fluctuating between 96.0% and 97.0%).

---

## Architecture

```
input (784)  ->  hidden layer (128, sigmoid)  ->  output (10, softmax)
```

- **Input:** a 28 x 28 grayscale image flattened into a 784 x 1 column vector, pixels scaled to [0, 1]
- **Hidden layer:** 128 neurons, sigmoid activation
- **Output layer:** 10 neurons (one per digit), softmax, giving probabilities that sum to 1
- **Loss:** cross-entropy
- **Training:** stochastic gradient descent, one image at a time, 5 epochs
- **Initialisation:** weights drawn from a normal distribution scaled by 0.01, biases at zero

---

## The maths

### Forward pass

$$
z^{[1]} = W^{[1]}x + b^{[1]}, \qquad a^{[1]} = \sigma\left(z^{[1]}\right)
$$

$$
z^{[2]} = W^{[2]}a^{[1]} + b^{[2]}, \qquad a^{[2]}_k = \frac{e^{z^{[2]}_k}}{\sum_j e^{z^{[2]}_j}}
$$

### Loss

With the true label $y$ one-hot encoded:

$$
L = -\sum_{k=1}^{10} y_k \log a^{[2]}_k
$$

### Backpropagation (derived by hand)

Defining the error signal $\delta^{[l]} = \partial L / \partial z^{[l]}$, the softmax and cross-entropy derivatives combine into a single clean term:

$$
\delta^{[2]} = a^{[2]} - y
$$

$$
\frac{\partial L}{\partial W^{[2]}} = \delta^{[2]} \left(a^{[1]}\right)^{T}, \qquad \frac{\partial L}{\partial b^{[2]}} = \delta^{[2]}
$$

$$
\delta^{[1]} = \left(W^{[2]}\right)^{T}\delta^{[2]} \odot a^{[1]} \odot \left(1 - a^{[1]}\right)
$$

$$
\frac{\partial L}{\partial W^{[1]}} = \delta^{[1]} x^{T}, \qquad \frac{\partial L}{\partial b^{[1]}} = \delta^{[1]}
$$

### Update

$$
\theta \leftarrow \theta - \eta \, \frac{\partial L}{\partial \theta}
$$

---

## Verifying backprop: gradient check

Before training, the analytic gradients from backpropagation were compared with numerical gradients computed by central differences ($\epsilon = 10^{-5}$) on 10 random entries of each parameter:

$$
\frac{\partial L}{\partial \theta} \approx \frac{L(\theta + \epsilon) - L(\theta - \epsilon)}{2\epsilon}
$$

| Parameter | Worst relative error |
|---|---|
| W1 | 2.7e-09 |
| b1 | 9.4e-09 |
| W2 | 2.0e-10 |
| b2 | 9.0e-11 |

All are far below the usual 1e-6 threshold, confirming the derivation and its implementation are correct.

---

## How to run

```bash
pip install -r requirements.txt
python project.py
```

MNIST is downloaded automatically on the first run (by scikit-learn's `fetch_openml`, used only for loading data). Training takes a few minutes on a laptop. The trained weights are saved to `weights.npz`.

To reuse the trained model without retraining:

```python
data = np.load("weights.npz")
model = NeuralNetwork()
for key in model.params:
    model.params[key] = data[key]
```

---

## What I learned

- Deriving backpropagation by hand, including why softmax with cross-entropy gives $\delta = a - y$
- Why we use softmax and cross-entropy in the first place
- Turning matrix equations into vectorised NumPy
- Why weights start small and random
- Using gradient checking to catch bugs before training(to save hours of debugging in the backpropogation part)
- How learning-rate decay stabilises stochastic gradient descent(at the end of every epoch, decrease the learning rate by halff)

## Next steps

- Mini-batch training for faster epochs
- A convolutional neural network (CNN) for better robustness to shifted or differently written digits
