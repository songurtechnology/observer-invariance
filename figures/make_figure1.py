"""Figure 1 of the paper (pilot: seven observers on one Life world). Reads results/pilot_results.json."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

N = 32
R = json.load(open("results/pilot_results.json"))
objects = {
    "glider A": [(1, 2), (2, 3), (3, 1), (3, 2), (3, 3)],
    "glider B": [(1, 21), (2, 20), (3, 20), (3, 21), (3, 22)],
    "block": [(21, 5), (21, 6), (22, 5), (22, 6)],
    "blinker": [(22, 21), (22, 22), (22, 23)],
    "beehive": [(12, 13), (12, 14), (13, 12), (13, 15), (14, 13), (14, 14)],
}
x0 = np.zeros((N, N))
for v in objects.values():
    for r, c in v:
        x0[r, c] = 1

def near(foot, cells, d=4):
    for f in foot:
        fr, fc = divmod(f, N)
        for r, c in cells:
            if min(abs(fr - r), N - abs(fr - r)) <= d and min(abs(fc - c), N - abs(fc - c)) <= d:
                return True
    return False

names = {"O0 standard": "O0 reference (single cell)", "O1 shuffled cells": "O1 shuffled cells",
         "O2 2x2 block code": "O2 2x2 block code", "O3 local mixing": "O3 local mixing",
         "O4 sparse nonlocal": "O4 sparse nonlocal", "O5 dense nonlocal": "O5 dense nonlocal",
         "O6 simple-start (y=x XOR x0)": "O6 shift y = x XOR x0"}
palette = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45"]
fig, axes = plt.subplots(2, 4, figsize=(16, 8.8))
axes[0, 0].imshow(x0, cmap=ListedColormap(["white", "black"]))
for k, v in objects.items():
    axes[0, 0].text(v[0][1], v[0][0] - 1.5, k, fontsize=8, color="#444")
axes[0, 0].set_title("World at t = 0: 5 objects", fontsize=10)
for ax, r in zip(axes.flat[1:], R):
    img = np.ones((N, N, 3))
    comps = sorted([c for c in r["comps"] if c["footprint"]], key=lambda c: -len(c["footprint"]))
    vac = 0; resolved = set()
    for i, cp in enumerate(comps):
        objs = [k for k, v in objects.items() if near(cp["footprint"], v)]
        vac += not objs
        if len(objs) == 1:
            resolved.add(objs[0])
        col = np.array(matplotlib.colors.to_rgb(palette[i % 8])) if i < 8 else np.array([0.75, 0.75, 0.75])
        for f in cp["footprint"]:
            img[divmod(f, N)] = col * 0.85 + 0.15
    ax.imshow(img)
    ax.imshow(np.ma.masked_where(x0 == 0, x0), cmap=ListedColormap(["black"]), alpha=0.9)
    ax.set_title(f"{names[r['observer']]}\n{len(comps)} individuals | objects resolved {len(resolved)}/5"
                 + (f" | vacuum-born {vac}" if vac else ""), fontsize=9)
for a in axes.flat:
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("Same world, same law, seven observers: each colour is one individual found by that observer", fontsize=12, y=0.995)
plt.tight_layout(rect=(0, 0, 1, 0.97))
plt.savefig("figures/Figure1_pilot.png", dpi=130)
print("figures/Figure1_pilot.png written")
