"""Section 5.3 / Proposition 5.
For the 125 sub-threshold (vacuum-inert) 2x2 observers on the same 10 random Life scenes as 04_random_scenes.py:
  T = 4: every failure is a split, and linking touches by shared 2x2 block (instead of shared own bit) removes it.
  T = 8 with the same gap of 6: failures and their types (vacuum / merge / split).
"""
import numpy as np, itertools, collections, json
from core import make_step, evolve, block_index, random_scene, individuals_from_diffs, compare

N = 32; n = N * N
blocks = block_index(N, 2); NB = len(blocks)
step = make_step({3}, {2, 3})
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

rng = np.random.default_rng(2026)                       # identical scene sequence to 04_random_scenes.py
scenes = [random_scene(rng, N, k_objects=6, gap=6) for _ in range(10)]
sub = [b for b in itertools.combinations(range(15), 4)
       if inv4(np.stack([pats[p] for p in b], 1)) is not None and max(int(pats[p].sum()) for p in b) <= 2]
assert len(sub) == 125
out = {}
for T in (4, 8):
    tally = collections.Counter()
    for x0, names in scenes:
        bT = evolve(step, x0, T).reshape(-1)
        D = np.zeros((15, NB, n), np.uint8)
        for pi, pat in enumerate(pats):
            X = np.repeat(x0.reshape(1, -1), NB, 0)
            for b in range(NB):
                X[b, blocks[b]] ^= pat
            D[pi] = evolve(step, X.reshape(NB, N, N), T).reshape(NB, n) ^ bT[None]
        def comps(basis, mode):
            Bm = inv4(np.stack([pats[p] for p in basis], 1))
            Ds = np.concatenate([D[p] for p in basis], 0)
            own = (Ds[:, blocks].astype(np.int32) @ Bm.T.astype(np.int32)) % 2
            V = own.reshape(len(Ds), -1) if mode == "bits" else (own.sum(2) > 0).astype(np.uint8)
            return individuals_from_diffs(Ds, V)
        ref = comps((0, 1, 3, 7), "bits")
        for b in sub:
            ok, info = compare(ref, comps(b, "bits"), N)
            if ok:
                tally["preserved"] += 1; continue
            kind = "+".join(k for k in ("vacuum", "merged", "split") if info[k] > 0) or "other"
            tally["failed:" + kind] += 1
            if T == 4:
                ok2, _ = compare(ref, comps(b, "block"), N)
                tally["fixed_by_block_linking" if ok2 else "not_fixed_by_block_linking"] += 1
    out[f"T{T}"] = dict(tally)
    print(f"T={T}:", dict(tally), flush=True)
json.dump(out, open("results/splits_and_horizon.json", "w"), indent=1)
