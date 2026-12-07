"""Shared engine for the observer-invariance tests."""
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix


def make_step(B, S):
    B = np.array(sorted(B)); S = np.array(sorted(S)) if len(S) else np.array([-1])
    def step(X):
        s = sum(np.roll(np.roll(X, i, -2), j, -1) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0))
        return ((np.isin(s, B) & (X == 0)) | (np.isin(s, S) & (X == 1))).astype(np.uint8)
    return step


def evolve(step, X, t):
    for _ in range(t):
        X = step(X)
    return X


def vacuum_threshold(B, S):
    """Proposition 1: w* = min(min B, min S + 1)."""
    b = min(B) if len(B) else 99
    s = (min(S) + 1) if len(S) else 99
    return min(b, s)


LIB = {
    "glider": [".O.", "..O", "OOO"],
    "block": ["OO", "OO"],
    "blinker": ["OOO"],
    "beehive": [".OO.", "O..O", ".OO."],
    "boat": ["OO.", "O.O", ".O."],
    "loaf": [".OO.", "O..O", ".O.O", "..O."],
    "toad": [".OOO", "OOO."],
    "tub": [".O.", "O.O", ".O."],
    "pond": [".OO.", "O..O", "O..O", ".OO."],
    "lwss": [".O..O", "O....", "O...O", "OOOO."],
}


def random_scene(rng, N, k_objects=6, gap=6, names=None, tries=4000):
    names = names or list(LIB)
    x = np.zeros((N, N), np.uint8)
    boxes = []
    placed = []
    for _ in range(tries):
        if len(placed) == k_objects:
            break
        name = names[rng.integers(len(names))]
        pat = np.array([[c == "O" for c in row] for row in LIB[name]], np.uint8)
        pat = np.rot90(pat, rng.integers(4))
        if rng.integers(2):
            pat = pat[:, ::-1]
        h, w = pat.shape
        r, c = rng.integers(N), rng.integers(N)
        ok = True
        for (r2, c2, h2, w2) in boxes:
            dr = min((r - (r2 + h2)) % N, (r2 - (r + h)) % N)
            dc = min((c - (c2 + w2)) % N, (c2 - (c + w)) % N)
            # require separation in at least one axis >= gap (torus-aware, conservative)
            sep_r = not ((r - r2) % N < h2 + gap or (r2 - r) % N < h + gap)
            sep_c = not ((c - c2) % N < w2 + gap or (c2 - c) % N < w + gap)
            if not (sep_r or sep_c):
                ok = False; break
        if not ok:
            continue
        for i in range(h):
            for j in range(w):
                if pat[i, j]:
                    x[(r + i) % N, (c + j) % N] = 1
        boxes.append((r, c, h, w)); placed.append(name)
    return x, placed


def block_index(N, k):
    return np.array([[((br + i) % N) * N + (bc + j) % N for i in range(k) for j in range(k)]
                     for br in range(0, N, k) for bc in range(0, N, k)])


def individuals_from_diffs(diff_phys, own_diff):
    """diff_phys: (m, n) physical change at T per touch; own_diff: (m, n_own) change seen in own coords."""
    Sm = own_diff.astype(np.float32)
    act = np.nonzero(Sm.sum(1) > 0)[0]
    if len(act) == 0:
        return []
    ov = (Sm[act] @ Sm[act].T) > 0
    k, lab = connected_components(csr_matrix(ov), directed=False)
    return [set(np.nonzero(diff_phys[act[lab == i]].sum(0) > 0)[0].tolist()) for i in range(k)]


def dilate(f, N, d=1):
    out = set()
    for c in f:
        r0, c0 = divmod(c, N)
        for dr in range(-d, d + 1):
            for dc in range(-d, d + 1):
                out.add(((r0 + dr) % N) * N + (c0 + dc) % N)
    return out


def compare(std, comps, N):
    zones = [dilate(s, N) for s in std]
    hits = [[i for i, z in enumerate(zones) if f & z] for f in comps]
    vac = sum(1 for h in hits if not h)
    mer = sum(1 for h in hits if len(h) > 1)
    cov = {h[0] for h in hits if len(h) == 1}
    split = len(comps) - vac - mer - len(cov)
    pres = len(comps) == len(std) and vac == 0 and mer == 0 and len(cov) == len(std)
    return pres, {"n": len(comps), "vacuum": vac, "merged": mer, "covered": len(cov), "split": split}
