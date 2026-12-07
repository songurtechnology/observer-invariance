"""Task 8: quantum numerics for the bridge.
Q1  Unitary dynamics never erases a touch (Theorem 4, quantum form): trace distance stays constant.
Q2  Dissipation (relaxation to the vacuum) erases touches: trace distance decays.
Q3  Closed gapped system: a touch is 'vacuum-inert' iff it is slow compared with the gap
    (excitation probability left behind vs. pulse duration x gap), for several observers' touch operators.
"""
import numpy as np, json
from scipy.linalg import expm, eigh

sx = np.array([[0, 1], [1, 0]], complex); sz = np.diag([1, -1]).astype(complex)
sm = np.array([[0, 0], [1, 0]], complex)  # |1> -> |0| lowering in basis (|0>,|1>) with |1> = excited
I2 = np.eye(2)

def op(o, j, L):
    out = np.array([[1]], complex)
    for k in range(L):
        out = np.kron(out, o if k == j else I2)
    return out

# ---------- Q1 / Q2: hopping chain with relaxation to vacuum |00..0> ----------
L = 6; d = 2 ** L
n_op = [(op(sz, j, L) * -1 + np.eye(d)) / 2 for j in range(L)]   # excitation number at j (|1>)
lower = [op(np.array([[0, 1], [0, 0]], complex), j, L) for j in range(L)]  # |1> -> |0>
H = sum(n_op) + 0.5 * sum(lower[j].conj().T @ lower[j + 1] + lower[j + 1].conj().T @ lower[j] for j in range(L - 1))
vac = np.zeros(d, complex); vac[0] = 1
rho0 = np.outer(vac, vac.conj())
touch = op(sx, 2, L)
rho1 = touch @ rho0 @ touch.conj().T

def lindblad_super(H, Ls):
    Id = np.eye(H.shape[0])
    S = -1j * (np.kron(Id, H) - np.kron(H.T, Id))
    for Lk in Ls:
        LdL = Lk.conj().T @ Lk
        S += np.kron(Lk.conj(), Lk) - 0.5 * np.kron(Id, LdL) - 0.5 * np.kron(LdL.T, Id)
    return S

def trace_dist(a, b):
    return 0.5 * np.abs(np.linalg.eigvalsh(a - b)).sum()

ts = np.linspace(0, 12, 49)
res = {"t": ts.tolist()}
for gamma in (0.0, 0.3):
    S = lindblad_super(H, [np.sqrt(gamma) * Lk for Lk in lower])
    E = expm(S * (ts[1] - ts[0]))
    v0 = rho0.reshape(-1, order="F"); v1 = rho1.reshape(-1, order="F"); td = []
    for _ in ts:
        td.append(trace_dist(v0.reshape(d, d, order="F"), v1.reshape(d, d, order="F")))
        v0 = E @ v0; v1 = E @ v1
    res[f"trace_distance_gamma_{gamma}"] = td
print("Q1 unitary: trace distance min/max", round(min(res['trace_distance_gamma_0.0']), 4), round(max(res['trace_distance_gamma_0.0']), 4))
print("Q2 dissipative: start/end", round(res['trace_distance_gamma_0.3'][0], 4), round(res['trace_distance_gamma_0.3'][-1], 4))

# ---------- Q3: transverse-field Ising chain (paramagnet, gapped), pulse touches ----------
L = 8; d = 2 ** L; J, h = 1.0, 2.0
Hq = -J * sum(op(sz, j, L) @ op(sz, j + 1, L) for j in range(L - 1)) - h * sum(op(sx, j, L) for j in range(L))
w, V = eigh(Hq); g = V[:, 0]; gap = w[1] - w[0]
mid = L // 2
touches = {
    "tek nokta (sigma_z)": op(sz, mid, L),
    "iki nokta (sigma_z sigma_z)": op(sz, mid, L) @ op(sz, mid + 1, L),
    "tek nokta (sigma_x)": op(sx, mid, L),
}
taus = np.geomspace(0.2, 40, 18) / gap
amp = 3.0
out = {"gap": float(gap), "tau_times_gap": (taus * gap).tolist()}
for name, A in touches.items():
    pex = []
    for tau in taus:
        steps = max(60, int(tau * 20))
        dt = tau / steps; psi = g.copy()
        for s in range(steps):
            tm = (s + 0.5) * dt
            f = np.sin(np.pi * tm / tau) ** 2          # smooth bump, zero at both ends
            psi = expm(-1j * (Hq + amp * f * A) * dt) @ psi if steps <= 400 else psi
            if steps > 400:
                break
        if steps > 400:  # long pulses: use piecewise-constant propagation with coarser cached steps
            psi = g.copy(); m = 400; dt = tau / m
            for s in range(m):
                f = np.sin(np.pi * (s + 0.5) / m) ** 2
                psi = expm(-1j * (Hq + amp * f * A) * dt) @ psi
        pex.append(float(1 - abs(np.vdot(g, psi)) ** 2))
    out[name] = pex
    print("Q3", name, "excitation: fast", round(pex[0], 3), " slow", round(pex[-1], 5))
print("gap", round(gap, 3))
json.dump({"Q12": res, "Q3": out}, open("results/quantum.json", "w"))
