"""Task 1: all 840 linear 2x2 glasses x 10 random Life scenes."""
import numpy as np, itertools, json, time, collections
from core import *

rng = np.random.default_rng(2026)
N = 32; n = N * N; T = 4; k = 2
blocks = block_index(N, k); NB = len(blocks)
step = make_step({3}, {2, 3})
patterns = [np.array([(p >> b) & 1 for b in range(4)], np.uint8) for p in range(1, 16)]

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

bases = [b for b in itertools.combinations(range(15), 4) if inv4(np.stack([patterns[p] for p in b], 1)) is not None]
out = []
t0 = time.time()
for s in range(10):
    x0, names = random_scene(rng, N, k_objects=6, gap=6)
    baseT = evolve(step, x0, T).reshape(-1)
    D = np.zeros((15, NB, n), np.uint8)
    for pi, pat in enumerate(patterns):
        X = np.repeat(x0.reshape(1, -1), NB, 0)
        for b in range(NB):
            X[b, blocks[b]] ^= pat
        D[pi] = evolve(step, X.reshape(NB, N, N), T).reshape(NB, n) ^ baseT[None]

    def comps_for(basis):
        Bm = inv4(np.stack([patterns[p] for p in basis], 1))
        Dsel = np.concatenate([D[p] for p in basis], 0)
        own = (Dsel[:, blocks].astype(np.int32) @ Bm.T.astype(np.int32)) % 2
        return individuals_from_diffs(Dsel, own.reshape(len(Dsel), -1))

    std = comps_for((0, 1, 3, 7))
    tally = collections.Counter(); fails = collections.Counter()
    for basis in bases:
        w = max(int(patterns[p].sum()) for p in basis)
        pres, info = compare(std, comps_for(basis), N)
        pred = w <= 2
        tally[(pred, pres)] += 1
        if pred != pres:
            fails[(w, info["vacuum"] > 0, info["merged"] > 0, info["split"] > 0)] += 1
    rec = {"scene": s, "objects": names, "std_individuals": len(std),
           "agree": tally[(True, True)] + tally[(False, False)],
           "pred_yes_but_broken": tally[(True, False)], "pred_no_but_preserved": tally[(False, True)],
           "failure_types(w,vac,merge,split)": {str(k): v for k, v in fails.items()}}
    print(rec, round(time.time() - t0), "s", flush=True)
    out.append(rec)
json.dump(out, open("results/random_scenes.json", "w"))
print("TOTAL agree", sum(r["agree"] for r in out), "/", 840 * len(out))
