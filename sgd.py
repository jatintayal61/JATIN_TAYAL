import numpy as np
import matplotlib.pyplot as plt

# ---------- Data: y = 3x + 2 + noise ----------
np.random.seed(0)
X = np.random.uniform(-1, 1, 100)
y = 3 * X + 2 + np.random.normal(0, 0.3, 100)

def loss(w, b):
    """MSE loss. Works for scalars or arrays of w, b."""
    w, b = np.asarray(w), np.asarray(b)
    return np.mean((w[..., None] * X + b[..., None] - y) ** 2, axis=-1)

def contour(ax):
    W, B = np.meshgrid(np.linspace(-3, 5, 200), np.linspace(-3, 5, 200))
    ax.contour(W, B, loss(W, B), levels=25, cmap="viridis")
    ax.set_xlabel("w (slope)"); ax.set_ylabel("b (intercept)")

# ---------- SGD (mini-batch, uses gradients) ----------
w, b = -2.0, -1.0
lr, batch_size, epochs = 0.1, 10, 30
path = [(w, b)]

for _ in range(epochs):
    idx = np.random.permutation(len(X))
    for i in range(0, len(X), batch_size):
        bt = idx[i:i + batch_size]
        xb, yb = X[bt], y[bt]
        err = w * xb + b - yb
        w -= lr * 2 * np.mean(err * xb)   # dL/dw
        b -= lr * 2 * np.mean(err)        # dL/db
        path.append((w, b))

path = np.array(path)
print(f"SGD result: w={w:.3f}, b={b:.3f}, loss={loss(w, b):.4f}")

fig, ax = plt.subplots(figsize=(7, 6))
contour(ax)
ax.plot(path[:, 0], path[:, 1], "r.-", lw=1, ms=4, label="SGD path")
ax.scatter(*path[0], c="blue", s=80, label="Start", zorder=5)
ax.scatter(*path[-1], c="red", marker="*", s=200, label="End", zorder=5)
ax.set_title("SGD (gradient-based)"); ax.legend()
plt.show()