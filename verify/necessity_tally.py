"""Counts, over every result file of the reported run, how many observer-scene evaluations involved an observer
that is NOT vacuum-inert, and how many of those preserved the reference individuals (the paper claims: none)."""
import json, glob, itertools, os, sys, ast
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
import numpy as np
from core import make_step, evolve

pats = [np.array([(p >> b) & 1 for b in range(4)], np.uint8) for p in range(1, 16)]
def inv4(M):
    aug = np.concatenate([M, np.eye(4, dtype=np.uint8)], 1)
    for c in range(4):
        nz = np.nonzero(aug[c:, c])[0]
        if len(nz) == 0:
            return None
        p = c + nz[0]; aug[[c, p]] = aug[[p, c]]
        for r in range(4):
            if r != c and aug[r, c]:
                aug[r] ^= aug[c]
    return aug[:, 4:]
BASES = [b for b in itertools.combinations(range(15), 4) if inv4(np.stack([pats[p] for p in b], 1)) is not None]
RULES = {"Life B3/S23": ({3}, {2, 3}), "HighLife B36/S23": ({3, 6}, {2, 3}), "DayNight B3678/S34678": ({3, 6, 7, 8}, {3, 4, 6, 7, 8}),
         "Morley B368/S245": ({3, 6, 8}, {2, 4, 5}), "2x2 B36/S125": ({3, 6}, {1, 2, 5}), "LongLife B345/S5": ({3, 4, 5}, {5}),
         "Pedestrian B38/S23": ({3, 8}, {2, 3})}
def n_noninert(rule, T):
    step = make_step(*RULES[rule]); inert = []
    for p in pats:
        v = np.zeros((24, 24), np.uint8); v[10, 10], v[10, 11], v[11, 10], v[11, 11] = p
        inert.append(not evolve(step, v, T).any())
    return sum(1 for b in BASES if not all(inert[p] for p in b))

R = "results/"
rows = []
s = json.load(open(R + "scan_results.json"))
rows.append(("5.2 pilot scene, Life", sum(max(r["weights"]) >= 3 for r in s), sum(r["preserves"] for r in s if max(r["weights"]) >= 3)))
for r in json.load(open(R + "scan2_results.json")):
    ni = r["bases"] - r["predicted_preserving"]
    mism = r["bases"] - int(r["prediction_agreement"].split("/")[0])
    fp = mism - (r["predicted_preserving"] - min(r["preserving"], r["predicted_preserving"]))
    rows.append((f"5.2 {r['rule']} scene {r['scene']} T={r['T']}", ni, max(fp, 0)))
for r in json.load(open(R + "random_scenes.json")):
    rows.append((f"5.3 random scene {r['scene']}", 715, r["pred_no_but_preserved"]))
o = json.load(open(R + "observers_3x3.json"))["rows"]
rows.append(("5.4 3x3 observers", sum(not r["all_inert"] for r in o), sum(r["preserved"] for r in o if not r["all_inert"])))
o = json.load(open(R + "observers_nonlinear.json"))["rows"]
rows.append(("5.5 nonlinear observers", sum(not r["vac_inert"] for r in o), sum(r["preserved"] for r in o if not r["vac_inert"])))
files = [R + "large_grids_T4.json", R + "large_grids_T8.json"] + sorted(glob.glob(R + "large_grids_more_scenes_T4_*.json"))
for f in files:
    for r in json.load(open(f)):
        if "agree" not in r:
            continue
        tag = "5.6" + (" extra" if "more" in f else "") + f" {r['rule']} T={r['T']}" + (f" scene {r.get('scene_index')}" if "scene_index" in r else "")
        rows.append((tag, n_noninert(r["rule"], r["T"]), r["pred_no_preserved"]))
for a in ("A", "C"):
    d = json.load(open(R + f"attack_{a}.json"))
    items = d.items() if a == "C" else [("", d)]
    for k, v in items:
        ni = sum(c for key, c in v.items() if key.startswith("(False"))
        fp = v.get("(False, True)", 0)
        rows.append((f"5.8 attack {a} {k}", ni, fp))
tot_ni = sum(r[1] for r in rows); tot_fp = sum(r[2] for r in rows)
for r in rows:
    print(f"{r[0]:55s} non-inert evaluations {r[1]:6d}   preserved {r[2]}")
print(f"TOTAL non-inert observer-scene evaluations: {tot_ni}; preserved: {tot_fp}")
json.dump({"rows": rows, "total_noninert": tot_ni, "total_preserved": tot_fp}, open(R + "necessity_tally.json", "w"), indent=1)
