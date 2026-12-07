"""Observer Invariance Test (OIT) - pilot.

World: Conway's Game of Life on an N x N torus with a few known objects.
Observers: invertible re-encodings y = A x (+ c) over GF(2).
Each observer runs the SAME individuation procedure in ITS OWN coordinates:
  flip one own coordinate -> evolve T steps -> see which own coordinates changed.
  Coordinates whose perturbations land on overlapping futures belong to the same individual.
"""
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
import json, sys

rng = np.random.default_rng(7)
N = 32
n = N * N
T = 4  # one glider period


def life_step(X):  # X: (..., N, N) uint8
    s = sum(np.roll(np.roll(X, i, -2), j, -1) for i in (-1, 0, 1) for j in (-1, 0, 1)
            if not (i == 0 and j == 0))
    return ((s == 3) | ((X == 1) & (s == 2))).astype(np.uint8)


def evolve(X, t):
    for _ in range(t):
        X = life_step(X)
    return X


# ---------------- scene ----------------
x0 = np.zeros((N, N), np.uint8)
objects = {
    "glider_A": [(1, 2), (2, 3), (3, 1), (3, 2), (3, 3)],
    "glider_B": [(1, 21), (2, 20), (3, 20), (3, 21), (3, 22)],
    "block":    [(21, 5), (21, 6), (22, 5), (22, 6)],
    "blinker":  [(22, 21), (22, 22), (22, 23)],
    "beehive":  [(12, 13), (12, 14), (13, 12), (13, 15), (14, 13), (14, 14)],
}
for cells in objects.values():
    for r, c in cells:
        x0[r, c] = 1
x0f = x0.reshape(-1)

# ---------------- GF(2) encodings ----------------

def ops_matrix(ops):
    """A = product of elementary row ops (row i ^= row j). Returns A, A^{-1}."""
    A = np.eye(n, dtype=np.uint8)
    for i, j in ops:
        A[i] ^= A[j]
    Ainv = np.eye(n, dtype=np.uint8)
    for i, j in reversed(ops):
        Ainv[i] ^= Ainv[j]
    return A, Ainv


def random_ops(L, local=False, radius=1):
    ops = []
    while len(ops) < L:
        i = rng.integers(n)
        if local:
            r, c = divmod(i, N)
            dr, dc = rng.integers(-radius, radius + 1, 2)
            j = ((r + dr) % N) * N + (c + dc) % N
        else:
            j = rng.integers(n)
        if i != j:
            ops.append((int(i), int(j)))
    return ops


def gf2_rank(M):
    M = M.copy() % 2
    r = 0
    rows, cols = M.shape
    for c in range(cols):
        piv = np.nonzero(M[r:, c])[0]
        if len(piv) == 0:
            continue
        p = r + piv[0]
        M[[r, p]] = M[[p, r]]
        nz = np.nonzero(M[:, c])[0]
        nz = nz[nz != r]
        M[nz] ^= M[r]
        r += 1
        if r == rows:
            break
    return r


def block_matrix():
    # same random invertible 4x4 GF(2) map (non-permutation) on every 2x2 block
    while True:
        B = rng.integers(0, 2, (4, 4)).astype(np.uint8)
        if gf2_rank(B) == 4 and not (B.sum(0) == 1).all():
            break
    # inverse of B over GF(2)
    aug = np.concatenate([B, np.eye(4, dtype=np.uint8)], 1)
    for c in range(4):
        p = c + np.nonzero(aug[c:, c])[0][0]
        aug[[c, p]] = aug[[p, c]]
        for r in range(4):
            if r != c and aug[r, c]:
                aug[r] ^= aug[c]
    Binv = aug[:, 4:]
    A = np.zeros((n, n), np.uint8)
    Ai = np.zeros((n, n), np.uint8)
    for br in range(0, N, 2):
        for bc in range(0, N, 2):
            idx = [br * N + bc, br * N + bc + 1, (br + 1) * N + bc, (br + 1) * N + bc + 1]
            A[np.ix_(idx, idx)] = B
            Ai[np.ix_(idx, idx)] = Binv
    return A, Ai


observers = {}
I = np.eye(n, dtype=np.uint8)
observers["O0 standard"] = (I, I, None)
perm = rng.permutation(n)
P = I[perm]
observers["O1 shuffled cells"] = (P, P.T.copy(), None)
A, Ai = block_matrix()
observers["O2 2x2 block code"] = (A, Ai, None)
A, Ai = ops_matrix(random_ops(1500, local=True, radius=1))
observers["O3 local mixing"] = (A, Ai, None)
A, Ai = ops_matrix(random_ops(400))
observers["O4 sparse nonlocal"] = (A, Ai, None)
A, Ai = ops_matrix(random_ops(6000))
observers["O5 dense nonlocal"] = (A, Ai, None)
observers["O6 simple-start (y=x XOR x0)"] = (I, I, x0f.copy())

for k, (A, Ai, c) in observers.items():
    assert ((A.astype(np.int64) @ Ai) % 2 == I).all(), k

# ---------------- individuation ----------------
base_T = evolve(x0, T).reshape(-1)
base_1 = evolve(x0, 1).reshape(-1)
gt_cells = {k: set(r * N + c for r, c in v) for k, v in objects.items()}


def analyse(name, A, Ai, c):
    # perturbation j in observer coords = x0 XOR column j of A^{-1}
    pert = (x0f[None, :] ^ Ai.T).reshape(n, N, N)  # row j = x0 ^ Ai[:, j]
    XT = evolve(pert, T).reshape(n, n)
    X1 = evolve(pert, 1).reshape(n, n)
    dT = XT ^ base_T[None, :]                    # physical change at T
    d1 = X1 ^ base_1[None, :]
    ST = (dT.astype(np.int32) @ A.T.astype(np.int32)) % 2   # change seen in own coords
    S1 = (d1.astype(np.int32) @ A.T.astype(np.int32)) % 2
    active = np.nonzero(ST.sum(1) > 0)[0]
    Sa = csr_matrix(ST[active].astype(np.int32))
    overlap = (Sa @ Sa.T) > 0
    ncomp, lab = connected_components(overlap, directed=False)
    comps = []
    for k in range(ncomp):
        js = active[lab == k]
        foot = set(np.nonzero(dT[js].sum(0) > 0)[0].tolist())
        # which ground-truth objects does this individual physically involve?
        src = set()
        for j in js:
            src |= set(np.nonzero(Ai[:, j])[0].tolist())  # x-cells touched by the perturbation
        touched = sorted(o for o, cells in gt_cells.items()
                         if cells & src and foot)
        comps.append({"size": int(len(js)), "footprint": sorted(foot), "objects": touched})
    # metrics
    y0 = (A.astype(np.int64) @ x0f) % 2
    if c is not None:
        y0 = y0 ^ c
    spread1 = float(S1[active].sum(1).mean()) if len(active) else 0.0
    physical_cost = float(Ai.sum(0).mean())  # cells flipped by one own-coordinate flip
    pure = sum(1 for cp in comps if len(cp["objects"]) == 1)
    return {
        "observer": name,
        "n_individuals": len(comps),
        "pure_individuals": pure,
        "objects_resolved": sorted({cp["objects"][0] for cp in comps if len(cp["objects"]) == 1}),
        "largest_individual_footprint": max((len(cp["footprint"]) for cp in comps), default=0),
        "spread_after_1_step(own coords)": round(spread1, 2),
        "cells_flipped_per_own_flip": round(physical_cost, 2),
        "initial_state_weight(own coords)": int(y0.sum()),
        "comps": comps,
    }


results = [analyse(k, *v) for k, v in observers.items()]
json.dump(results, open("results/pilot_results.json", "w"))
for r in results:
    print({k: v for k, v in r.items() if k != "comps"})
