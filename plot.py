import numpy as np
import matplotlib.pyplot as plt

np.random.seed(1)

# ---------- Functions ----------
def convex(p):
    p = np.asarray(p); return p[..., 0] ** 2 + 5 * p[..., 1] ** 2
def convex_grad(p):
    return np.array([2 * p[0], 10 * p[1]])

def rastrigin(p):
    p = np.asarray(p); return 20 + np.sum(p ** 2 - 10 * np.cos(2 * np.pi * p), axis=-1)
def rastrigin_grad(p):
    return 2 * p + 20 * np.pi * np.sin(2 * np.pi * p)

# ---------- SGD (gradient) ----------
def sgd(grad, start, lr, steps=100, noise=0.3):
    p = np.array(start, float); path = [p.copy()]
    for _ in range(steps):
        p = p - lr * (grad(p) + np.random.normal(0, noise, 2))
        path.append(p.copy())
    return np.array(path)

# ---------- PSO (no gradient) ----------
def pso(f, lo, hi, n=30, iters=100, w=0.7, c1=1.5, c2=1.5):
    pos = np.random.uniform(lo, hi, (n, 2)); vel = np.zeros((n, 2))
    pbest, pval = pos.copy(), f(pos)
    g = pbest[np.argmin(pval)].copy(); gpath = [g.copy()]
    for _ in range(iters):
        r1, r2 = np.random.rand(n, 2), np.random.rand(n, 2)
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (g - pos)
        pos = np.clip(pos + vel, lo, hi)
        val = f(pos); b = val < pval
        pbest[b], pval[b] = pos[b], val[b]
        g = pbest[np.argmin(pval)].copy(); gpath.append(g.copy())
    return pos, np.array(gpath)

problems = [
    ("Convex", convex, convex_grad, -5, 5, (4.0, 3.0), 0.05),
    ("Non-convex (Rastrigin)", rastrigin, rastrigin_grad, -5.12, 5.12, (3.5, 3.5), 0.001),
]

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for col, (name, f, grad, lo, hi, start, lr) in enumerate(problems):
    path = sgd(grad, start, lr)
    swarm, gpath = pso(f, lo, hi)

    # Row 1: both methods on the same contour plot
    ax = axes[0, col]
    gx, gy = np.meshgrid(np.linspace(lo, hi, 300), np.linspace(lo, hi, 300))
    ax.contour(gx, gy, f(np.stack([gx, gy], -1)), levels=30, cmap="Greys", alpha=0.6)
    ax.scatter(swarm[:, 0], swarm[:, 1], c="green", s=15, alpha=0.7, label="PSO final swarm")
    ax.plot(gpath[:, 0], gpath[:, 1], "g.-", lw=1, ms=3, label="PSO best path")
    ax.plot(path[:, 0], path[:, 1], "r.-", lw=1, ms=3, label="SGD path")
    ax.scatter(*path[0], c="blue", s=80, zorder=5, label="SGD start")
    ax.scatter(*path[-1], c="red", marker="*", s=220, zorder=5, label="SGD end")
    ax.scatter(0, 0, c="black", marker="x", s=100, zorder=6, label="Global min")
    ax.set_title(f"{name}: SGD vs PSO"); ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.legend(fontsize=8, loc="upper left")

    # Row 2: convergence curves (function value vs iteration)
    ax = axes[1, col]
    ax.plot(f(path), "r-", label="SGD")
    ax.plot(f(gpath), "g-", label="PSO (best so far)")
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_title(f"{name}: convergence")
    ax.set_xlabel("Iteration"); ax.set_ylabel("f(x, y)  (log scale)")
    ax.legend(); ax.grid(alpha=0.3)

    print(f"{name:24s} SGD f={f(path[-1]):.4f} | PSO f={f(gpath[-1]):.4f}")

plt.tight_layout()
plt.savefig("sgd_vs_pso.png", dpi=130)
plt.show()