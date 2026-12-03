import numpy as np
from keyboard_opt import *

f = np.loadtxt("f_matrix.csv", delimiter=",")
d = get_d(coords)

# different seeds from main.py
for pc in [0.6, 0.9]:
    for pm in [0.2, 0.5, 0.8]:
        for k in [3, 5]:
            res = [ga(f, d, pc=pc, pm=pm, k=k, seed=s)[1] for s in range(100, 105)]
            print("pc", pc, "pm", pm, "k", k, "mean", np.mean(res), "best", np.min(res))
