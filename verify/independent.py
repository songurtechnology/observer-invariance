"""Independent re-implementation (shares NO code with core.py / scan.py).

- Life step via scipy.ndimage.convolve (wrap) instead of np.roll sums.
- Observers built from an explicit 4x4 GF(2) matrix M (own = M x per block), touches = columns of M^-1.
- Every touch simulated directly (no pattern pre-computation trick).
- Individuals by a hand-written union-find over shared own coordinates.
- Comparison re-implemented.
Then: sanity tests of the dynamics, and a full re-run of the 840-observer scan on the pilot scene,
compared observer-by-observer against scan_results.json.
"""
import numpy as np, itertools, json, sys
from scipy.ndimage import convolve

K = np.ones((3, 3), int); K[1, 1] = 0

def step(X, B=(3,), S=(2, 3)):
    X = np.asarray(X)
    k = K if X.ndim == 2 else K[None]
    n = convolve(X.astype(int), k, mode="wrap")
    born = np.isin(n, B) & (X == 0)
    surv = np.isin(n, S) & (X == 1)
    return (born | surv).astype(np.uint8)

def run(X, T, **kw):
    for _ in range(T):
        X = step(X, **kw)
    return X

# ---------- sanity tests of the dynamics ----------
def place(N, cells, r=0, c=0):
    X = np.zeros((N, N), np.uint8)
    for i, j in cells:
        X[(r + i) % N, (c + j) % N] = 1
    return X

glider = [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
g0 = place(20, glider, 5, 5)
assert (run(g0, 4) == np.roll(np.roll(g0, 1, 0), 1, 1)).all(), "glider must move (1,1) every 4 steps"
blk = place(20, [(0, 0), (0, 1), (1, 0), (1, 1)], 8, 8)
assert (step(blk) == blk).all(), "block is still"
bl = place(20, [(0, 0), (0, 1), (0, 2)], 8, 8)
assert (run(bl, 2) == bl).all() and not (step(bl) == bl).all(), "blinker has period 2"
for w in (1, 2):  # Prop 1 for Life: every <=2-cell pattern inside a 2x2 block dies in one step
    for cells in itertools.combinations([(0, 0), (0, 1), (1, 0), (1, 1)], w):
        assert step(place(12, cells, 5, 5)).sum() == 0
print("dynamics sanity tests: OK")

# ---------- GF(2) helpers ----------
def gf2_inv(M):
    n = M.shape[0]; A = np.concatenate([M % 2, np.eye(n, dtype=np.uint8)], 1).astype(np.uint8)
    r = 0
    for c in range(n):
        piv = [i for i in range(r, n) if A[i, c]]
        if not piv:
            return None
        A[[r, piv[0]]] = A[[piv[0], r]]
        for i in range(n):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return A[:, n:]

# ---------- independent individuation ----------
N = 32; T = 4
def scene_pilot():
    cells = [(1, 2), (2, 3), (3, 1), (3, 2), (3, 3), (1, 21), (2, 20), (3, 20), (3, 21), (3, 22),
             (21, 5), (21, 6), (22, 5), (22, 6), (22, 21), (22, 22), (22, 23),
             (12, 13), (12, 14), (13, 12), (13, 15), (14, 13), (14, 14)]
    return place(N, cells)

def block_cells(br, bc):
    return [(br, bc), (br, bc + 1), (br + 1, bc), (br + 1, bc + 1)]  # order: tl, tr, bl, br

BLOCKS = [(br, bc) for br in range(0, N, 2) for bc in range(0, N, 2)]

def own_view(X, M):
    """observer coordinates of a whole world: list of 4-bit vectors per block, flattened."""
    out = np.zeros((len(BLOCKS), 4), np.uint8)
    for b, (br, bc) in enumerate(BLOCKS):
        v = np.array([X[r, c] for r, c in block_cells(br, bc)], np.uint8)
        out[b] = (M.astype(int) @ v) % 2
    return out.reshape(-1)

def individuals(x0, M):
    Minv = gf2_inv(M)
    base = run(x0, T)
    base_own = own_view(base, M)
    touches = []
    worlds = []
    for b, (br, bc) in enumerate(BLOCKS):
        for j in range(4):
            X = x0.copy()
            for bit, (r, c) in zip(Minv[:, j], block_cells(br, bc)):
                if bit:
                    X[r, c] ^= 1
            worlds.append(X); touches.append((b, j))
    W = run(np.stack(worlds), T)
    act, own_sets, phys = [], [], []
    for i in range(len(worlds)):
        d = W[i] ^ base
        if not d.any():
            continue
        o = own_view(W[i], M) ^ base_own
        oset = set(np.flatnonzero(o).tolist())
        if not oset:
            continue
        act.append(i); own_sets.append(oset); phys.append(set(map(tuple, np.argwhere(d))))
    parent = list(range(len(act)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    owner = {}
    for a, s in enumerate(own_sets):
        for coord in s:
            if coord in owner:
                ra, rb = find(a), find(owner[coord])
                if ra != rb:
                    parent[ra] = rb
            else:
                owner[coord] = a
    groups = {}
    for a in range(len(act)):
        groups.setdefault(find(a), set()).update(phys[a])
    return list(groups.values())

def classify(ref, comps):
    def dil(fp):
        z = set()
        for r, c in fp:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    z.add(((r + dr) % N, (c + dc) % N))
        return z
    zones = [dil(f) for f in ref]
    hits = [[k for k, z in enumerate(zones) if f & z] for f in comps]
    vac = sum(1 for h in hits if not h); mer = sum(1 for h in hits if len(h) > 1)
    cov = [h[0] for h in hits if len(h) == 1]
    ok = (len(comps) == len(ref) and vac == 0 and mer == 0 and sorted(cov) == list(range(len(ref))))
    return ok

if __name__ == "__main__":
    x0 = scene_pilot()
    ref = individuals(x0, np.eye(4, dtype=np.uint8))
    print("reference individuals on pilot scene:", len(ref))
    prev = json.load(open(sys.argv[1]))
    pats = [p for p in range(1, 16)]
    mism = 0; n = 0; n_ok = 0
    for r in prev:
        cols = [np.array([(p >> k) & 1 for k in range(4)], np.uint8) for p in r["basis"]]
        Minv = np.stack(cols, 1); M = gf2_inv(Minv)
        ok = classify(ref, individuals(x0, M))
        n += 1; n_ok += ok
        if ok != r["preserves"]:
            mism += 1; print("MISMATCH", r["basis"], ok, r["preserves"])
        # column-order invariance on a few observers
        if n % 97 == 0:
            perm = np.random.default_rng(n).permutation(4)
            ok2 = classify(ref, individuals(x0, gf2_inv(Minv[:, perm])))
            assert ok2 == ok, "column order changed the result"
    print(f"independent re-run: {n} observers, preserving {n_ok}, mismatches vs original: {mism}")
