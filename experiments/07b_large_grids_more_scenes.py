"""Robustness of Section 5.6: the same test on 4 independent native scenes per rule (T = 4).
Scene k of rule i uses seed 100 + i + 1000 k (k = 0 is the scene used by 07_large_grids.py).
Usage: python3 experiments/07b_large_grids_more_scenes.py [T] [comma-separated rule names]"""
import importlib, json, sys
big = importlib.import_module("07_large_grids")
T = int(sys.argv[1]) if len(sys.argv) > 1 else 4
names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(big.RULES)
out = []
for name in names:
    i = list(big.RULES).index(name)
    for k in range(4):
        r = big.run(name, *big.RULES[name], T, seed=100 + i + 1000 * k)
        if r is None:
            continue
        r["scene_index"] = k
        out.append(r)
tag = "all" if len(sys.argv) <= 2 else "_".join(n.split()[0] for n in names)
json.dump(out, open(f"results/large_grids_more_scenes_T{T}_{tag}.json", "w"), indent=1)
