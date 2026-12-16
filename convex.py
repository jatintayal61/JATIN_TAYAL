import numpy as np
import matplotlib.pyplot as plt

np.random.seed(1)

# ================= Test functions =================
# Convex: a simple bowl with one minimum at (0, 0)
def convex(p):
    p = np.asarray(p)
    return p[..., 0] ** 2 + 5 * p[..., 1] ** 2

def convex_grad(p):
    return np.array([2 * p[0], 10 * p[1]])

# Non-convex: Rastrigin, many local minima, global minimum at (0, 0)
def rastrigin(p):
    p = np.asarray(p)
    return 20 + np.sum(p ** 2 - 10 * np.cos(2 * np.pi * p), axis=-1)

def rastrigin_grad(p):
    return 2 * p + 20 * np.pi * np.sin(2 * np.pi * p)

# ================= SGD (uses gradient) =================
def sgd(grad, start, lr, steps=300, noise=0.3):
    """Gradient descent with noisy gradients (simulates mini-batch noise)."""
    p = np.array(start, dtype=float)
    path = [p.copy()]
    for _ in range(steps):
        g = grad(p) + np.random.normal(0, noise, 2)   # noisy gradient estimate
        p = p - lr * g
        path.append(p.copy())
    return np.array(path)

# ================= PSO (no gradient) =================
def pso(f, bounds, n=30, iters=100, inertia=0.7, c1=1.5, c2=1.5):
    lo, hi = bounds
    pos = np.random.uniform(lo, hi, (n, 2))
    vel = np.zeros((n, 2))
    init = pos.copy()
    pbest, pbest_val = pos.copy(), f(pos)
    g = pbest[np.argmin(pbest_val)].copy()
    gpath = [g.copy()]
    for _ in range(iters):
        r1, r2 = np.random.rand(n, 2), np.random.rand(n, 2)
        vel = inertia * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (g - pos)
        pos = np.clip(pos + vel, lo, hi)
        val = f(pos)
        better = val < pbest_val
        pbest[better], pbest_val[better] = pos[better], val[better]
        g = pbest[np.argmin(pbest_val)].copy()
        gpath.append(g.copy())
    return init, pos, np.array(gpath)

# ================= Run experiments =================
problems = [
    ("Convex", convex, convex_grad, (-5, 5), (4.0, 3.0), 0.05),
    ("Non-convex (Rastrigin)", rastrigin, rastrigin_grad, (-5.12, 5.12), (3.5, 3.5), 0.001),
]

fig, axes = plt.subplots(2, 2, figsize=(11, 10))

for row, (name, f, grad, (lo, hi), start, lr) in enumerate(problems):
    gx, gy = np.meshgrid(np.linspace(lo, hi, 300), np.linspace(lo, hi, 300))
    Z = f(np.stack([gx, gy], axis=-1))

    # --- SGD ---
    path = sgd(grad, start, lr)
    ax = axes[row, 0]
    ax.contour(gx, gy, Z, levels=30, cmap="viridis")
    ax.plot(path[:, 0], path[:, 1], "r.-", lw=0.8, ms=2, label="SGD path")
    ax.scatter(*path[0], c="blue", s=80, label="Start", zorder=5)
    ax.scatter(*path[-1], c="red", marker="*", s=200, label="End", zorder=5)
    ax.scatter(0, 0, c="black", marker="x", s=80, label="Global min", zorder=5)
    ax.set_title(f"SGD on {name}\nfinal f = {f(path[-1]):.3f}")
    ax.legend(fontsize=8)
    print(f"{name:25s} SGD: end={np.round(path[-1], 3)}, f={f(path[-1]):.4f}")

    # --- PSO ---
    init, final, gpath = pso(f, (lo, hi))
    ax = axes[row, 1]
    ax.contour(gx, gy, Z, levels=30, cmap="viridis")
    ax.scatter(init[:, 0], init[:, 1], c="blue", s=15, label="Initial swarm")
    ax.scatter(final[:, 0], final[:, 1], c="red", s=15, label="Final swarm")
    ax.plot(gpath[:, 0], gpath[:, 1], "k.-", lw=0.8, ms=3, label="Global best path")
    ax.scatter(0, 0, c="black", marker="x", s=80, label="Global min", zorder=5)
    ax.set_title(f"PSO on {name}\nfinal f = {f(gpath[-1]):.3f}")
    ax.legend(fontsize=8)
    print(f"{name:25s} PSO: end={np.round(gpath[-1], 3)}, f={f(gpath[-1]):.4f}")

for ax in axes.ravel():
    ax.set_xlabel("x"); ax.set_ylabel("y")

plt.tight_layout()
plt.show()