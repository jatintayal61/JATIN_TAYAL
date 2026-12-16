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

# ---------- Genetic Algorithm (derivative-free) ----------
pop_size, gens = 40, 60
mut_rate, mut_std = 0.3, 0.3

pop = np.random.uniform(-3, 5, (pop_size, 2))   # each row = chromosome (w, b)
init_pop = pop.copy()
best_path = []

def tournament(pop, fit, k=3):
    i = np.random.randint(0, len(pop), k)
    return pop[i[np.argmin(fit[i])]]

for _ in range(gens):
    fit = loss(pop[:, 0], pop[:, 1])
    best = pop[np.argmin(fit)].copy()
    best_path.append(best)

    new_pop = [best]                              # elitism
    while len(new_pop) < pop_size:
        p1, p2 = tournament(pop, fit), tournament(pop, fit)
        a = np.random.rand()
        child = a * p1 + (1 - a) * p2             # blend crossover
        if np.random.rand() < mut_rate:           # mutation
            child = child + np.random.normal(0, mut_std, 2)
        new_pop.append(child)
    pop = np.array(new_pop)

fit = loss(pop[:, 0], pop[:, 1])
best = pop[np.argmin(fit)]
best_path.append(best)
best_path = np.array(best_path)
print(f"GA result: w={best[0]:.3f}, b={best[1]:.3f}, loss={loss(*best):.4f}")

fig, ax = plt.subplots(figsize=(7, 6))
contour(ax)
ax.scatter(init_pop[:, 0], init_pop[:, 1], c="blue", s=20, label="Initial population")
ax.scatter(pop[:, 0], pop[:, 1], c="red", s=20, label="Final population")
ax.plot(best_path[:, 0], best_path[:, 1], "k.-", lw=1, ms=3, label="Best per generation")
ax.set_title("Genetic Algorithm"); ax.legend()
plt.show()