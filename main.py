import time
import numpy as np
import matplotlib.pyplot as plt
from keyboard_opt import *

f = np.loadtxt("f_matrix.csv", delimiter=",")
d = get_d(coords)
qwerty = np.arange(26)
n_runs = 10
n_pop = 200
n_gen = 500

c_qwerty = cost(qwerty, f, d)
print("QWERTY cost:", c_qwerty)

rng = np.random.default_rng(0)
rand = np.array([cost(rng.permutation(26), f, d) for i in range(10000)])
print("random layouts mean:", rand.mean(), " min:", rand.min())
print("fraction of random layouts better than QWERTY:", np.mean(rand < c_qwerty))

e = hessian_eigs(f, d)
print("Hessian eigenvalues  positive:", np.sum(e > 1e-9), " negative:", np.sum(e < -1e-9))

lb = gilmore_lawler(f, d)
print("Gilmore-Lawler bound:", lb)
t = time.time()
p_ref, c_ref = faq_2opt(f, d, 30)
print("FAQ + 2-opt best of 30:", c_ref, " time:", time.time() - t)


def run(method, **kw):
    costs = []
    hists = []
    ps = []
    times = []
    for s in range(n_runs):
        t = time.time()
        p, c, h = method(f, d, seed=s, **kw)
        times.append(time.time() - t)
        costs.append(c)
        hists.append(h)
        ps.append(p)
    costs = np.array(costs)
    print("mean:", costs.mean(), " std:", costs.std(), " best:", costs.min(), " worst:", costs.max())
    print("improvement vs QWERTY (%):", 100 * (1 - costs.mean() / c_qwerty))
    print("gap to lower bound (%):", 100 * (costs.min() / lb - 1))
    print("avg time (s):", np.mean(times))
    return costs, np.array(hists), ps


print("\nGA")
ga_c, ga_h, ga_p = run(ga, n_pop=n_pop, n_gen=n_gen)
print("\nGA without crossover")
gnx_c, gnx_h, gnx_p = run(ga, n_pop=n_pop, n_gen=n_gen, pc=0)
print("\nGA with QWERTY in first population")
gq_c, gq_h, gq_p = run(ga, n_pop=n_pop, n_gen=n_gen, init=qwerty)
print("\nSA")
sa_c, sa_h, sa_p = run(sa, n_steps=n_gen, L=n_pop)
print("\nSA starting from QWERTY")
sq_c, sq_h, sq_p = run(sa, n_steps=n_gen, L=n_pop, init=qwerty)

all_c = np.concatenate([ga_c, gnx_c, gq_c, sa_c, sq_c])
all_p = ga_p + gnx_p + gq_p + sa_p + sq_p
best_c = all_c.min()
best_p = all_p[np.argmin(all_c)]
print("\nbest layout:", best_c, " improvement vs QWERTY (%):", 100 * (1 - best_c / c_qwerty))
print_layout(best_p)

names = ["GA", "GA no crossover", "GA QWERTY start", "SA", "SA QWERTY start"]
all_runs = [ga_c, gnx_c, gq_c, sa_c, sq_c]
for i in range(5):
    print(names[i], "runs within 0.1% of best:", np.sum(all_runs[i] <= 1.001 * best_c))

# plots
x = np.arange(n_gen + 1) * n_pop
plt.figure(figsize=(7, 4.5))
for h, name, col in [(ga_h, "GA", "k"), (gnx_h, "GA no crossover", "tab:gray"), (sa_h, "SA", "tab:blue")]:
    plt.plot(x, np.median(h, axis=0), color=col, label=name + " (median)")
    plt.fill_between(x, h.min(axis=0), h.max(axis=0), color=col, alpha=0.15)
plt.axhline(c_qwerty, color="tab:red", ls="--", label="QWERTY")
plt.axhline(c_ref, color="k", ls=":", label="FAQ + 2-opt")
plt.xlabel("Function evaluations")
plt.ylabel("Best weighted distance so far")
plt.ylim(0.95 * c_ref, 1.05 * c_qwerty)
plt.legend()
plt.tight_layout()
plt.savefig("convergence.png", dpi=200)

plt.figure(figsize=(7, 4.5))
plt.boxplot(all_runs, tick_labels=names)
plt.axhline(c_ref, color="k", ls=":", label="FAQ + 2-opt")
plt.ylabel("Final weighted distance")
plt.xticks(rotation=15)
plt.legend()
plt.tight_layout()
plt.savefig("final_costs.png", dpi=200)

fig, axs = plt.subplots(2, 1, figsize=(7, 5))
for ax, p, title in [(axs[0], qwerty, "QWERTY, cost %.0f" % c_qwerty), (axs[1], best_p, "Optimized, cost %.0f" % best_c)]:
    for i in range(26):
        x0, y0 = coords[p[i]]
        ax.add_patch(plt.Rectangle((x0 - 0.9, y0 - 0.9), 1.8, 1.8, fill=False))
        ax.text(x0, y0, letters[i], ha="center", va="center", fontsize=12)
    ax.set_xlim(-0.5, 20.5)
    ax.set_ylim(-0.5, 6.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)
plt.tight_layout()
plt.savefig("layout.png", dpi=200)
