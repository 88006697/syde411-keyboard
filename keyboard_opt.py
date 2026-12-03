import numpy as np
from scipy.optimize import quadratic_assignment, linear_sum_assignment

letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# centroids from Lauren's d_matrix.py, slot k is where letter k is on QWERTY
coords = np.array([
    [2, 3], [11, 1], [7, 1], [6, 3], [5, 5], [8, 3], [10, 3], [12, 3], [15, 5],
    [14, 3], [16, 3], [18, 3], [15, 1], [13, 1], [17, 5], [19, 5], [1, 5],
    [7, 5], [4, 3], [9, 5], [13, 5], [9, 1], [3, 5], [5, 1], [11, 5], [3, 1]
])


def get_d(coords):
    d = np.zeros((26, 26))
    for i in range(26):
        for j in range(26):
            d[i, j] = np.linalg.norm(coords[i] - coords[j])
    return d


def cost(p, f, d):
    # p[i] = slot of letter i
    return np.sum(f * d[np.ix_(p, p)])


def swap(p, rng):
    q = p.copy()
    i, j = rng.choice(len(p), 2, replace=False)
    q[i], q[j] = q[j], q[i]
    return q


# GA
def tournament(pop, costs, k, rng):
    idx = rng.choice(len(pop), k, replace=False)
    return pop[idx[np.argmin(costs[idx])]]


def ox(a, b, rng):
    n = len(a)
    i, j = np.sort(rng.choice(n, 2, replace=False))
    child = np.full(n, -1)
    child[i:j + 1] = a[i:j + 1]
    seg = set(a[i:j + 1])
    child[child == -1] = [g for g in b if g not in seg]
    return child


def ga(f, d, n_pop=200, n_gen=500, pc=0.6, pm=0.8, k=5, n_elite=2, seed=0, init=None):
    rng = np.random.default_rng(seed)
    pop = np.array([rng.permutation(26) for i in range(n_pop)])
    if init is not None:
        pop[0] = init
    costs = np.array([cost(p, f, d) for p in pop])
    hist = [costs.min()]

    for g in range(n_gen):
        order = np.argsort(costs)
        new = [pop[i].copy() for i in order[:n_elite]]
        while len(new) < n_pop:
            a = tournament(pop, costs, k, rng)
            b = tournament(pop, costs, k, rng)
            if rng.random() < pc:
                c = ox(a, b, rng)
            else:
                c = a.copy()
            if rng.random() < pm:
                c = swap(c, rng)
            new.append(c)
        pop = np.array(new)
        costs = np.array([cost(p, f, d) for p in pop])
        hist.append(costs.min())

    best = np.argmin(costs)
    return pop[best], costs[best], np.array(hist)


# SA
def sa(f, d, n_steps=500, L=200, seed=0, init=None):
    rng = np.random.default_rng(seed)
    if init is None:
        p = rng.permutation(26)
    else:
        p = init.copy()
    c = cost(p, f, d)

    # starting T: accept about 80% of uphill moves
    ups = []
    for i in range(200):
        dc = cost(swap(p, rng), f, d) - c
        if dc > 0:
            ups.append(dc)
    T = -np.mean(ups) / np.log(0.8)
    alpha = 0.001 ** (1 / n_steps)

    best = p.copy()
    best_c = c
    hist = [best_c]
    for s in range(n_steps):
        for i in range(L):
            q = swap(p, rng)
            cq = cost(q, f, d)
            if cq < c or rng.random() < np.exp(-(cq - c) / T):
                p = q
                c = cq
                if c < best_c:
                    best = p.copy()
                    best_c = c
        hist.append(best_c)
        T = T * alpha

    return best, best_c, np.array(hist)


# scipy FAQ + 2-opt, used as a reference
def faq_2opt(f, d, n_restarts):
    best_p = None
    best_c = np.inf
    for s in range(n_restarts):
        r1 = quadratic_assignment(f, d, method="faq", options={"P0": "randomized", "rng": s})
        guess = np.column_stack((np.arange(26), r1.col_ind))
        r2 = quadratic_assignment(f, d, method="2opt", options={"partial_guess": guess, "rng": s})
        if r2.fun < best_c:
            best_p = r2.col_ind
            best_c = r2.fun
    return best_p, best_c


def gilmore_lawler(f, d):
    f = (f + f.T) / 2
    L = np.zeros((26, 26))
    for i in range(26):
        fi = np.sort(np.delete(f[i], i))[::-1]
        for k in range(26):
            dk = np.sort(np.delete(d[k], k))
            L[i, k] = fi @ dk
    r, c = linear_sum_assignment(L)
    return L[r, c].sum()


def hessian_eigs(f, d):
    # Hessian of the relaxed problem is kron(f + f^T, d)
    ef = np.linalg.eigvalsh(f + f.T)
    ed = np.linalg.eigvalsh(d)
    return np.outer(ef, ed).ravel()


def print_layout(p):
    slot_letter = {}
    for i in range(26):
        slot_letter[p[i]] = letters[i]
    for y in [5, 3, 1]:
        row = [k for k in range(26) if coords[k, 1] == y]
        row.sort(key=lambda k: coords[k, 0])
        print(" " * ((5 - y) // 2) + " ".join(slot_letter[k] for k in row))
