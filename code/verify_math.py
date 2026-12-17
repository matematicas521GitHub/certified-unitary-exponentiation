# Verificación numérica de los teoremas del artículo
# "Certified Unitary Exponentiation of Non-Anti-Hermitian Effective Generators" (v5.0)
import numpy as np
from scipy.linalg import expm, polar, logm, norm

rng = np.random.default_rng(0)

def rand_herm(d, seed):
    r = np.random.default_rng(seed)
    M = r.standard_normal((d, d)) + 1j * r.standard_normal((d, d))
    return (M + M.conj().T) / 2

def rand_unitary(d, seed):
    r = np.random.default_rng(seed)
    M = r.standard_normal((d, d)) + 1j * r.standard_normal((d, d))
    Q, _ = np.linalg.qr(M)
    return Q

print("=" * 70)
print("T1. Teorema 3.2 (estabilidad anti-Hermitiana): ||e^A - e^B|| <= ||A-B||")
d = 8
K1, K2 = -1j * rand_herm(d, 1), -1j * rand_herm(d, 2)
lhs = norm(expm(K1) - expm(K2), 2); rhs = norm(K1 - K2, 2)
print(f"   lhs={lhs:.3e}  rhs={rhs:.3e}  cumple={lhs <= rhs}")

print("=" * 70)
print("T2. Teorema 4.1: ||e^{K+S} - e^K|| <= e^||S||2 - 1 <= e^||S||F - 1")
d = 12
K = -1j * rand_herm(d, 3); S = rand_herm(d, 4)
lhs = norm(expm(K + S) - expm(K), 2)
b2 = np.exp(norm(S, 2)) - 1; bF = np.exp(norm(S, 'fro')) - 1
print(f"   lhs={lhs:.6e}  e^||S||2-1={b2:.6e}  e^||S||F-1={bF:.6e}  cumple={lhs <= b2 <= bF}")

print("=" * 70)
print("T3. Teorema 4.2: ||U^dag U - I|| <= e^{2||S||2} - 1")
U = expm(K + S)
lhs = norm(U.conj().T @ U - np.eye(d), 2)
b = np.exp(2 * norm(S, 2)) - 1
print(f"   lhs={lhs:.6e}  bound={b:.6e}  cumple={lhs <= b}")

print("=" * 70)
print("T4. Teorema 5.1 / Prop. 5.2: C = ||P_+(log U)||_F <= L_log * ||U - U*||_F")
d = 6
Ustar = rand_unitary(d, 5)
print(f"   ||P_+(log U*)||_F = {norm((logm(Ustar) + logm(Ustar).conj().T) / 2, 'fro'):.2e} (debe ser ~0)")
eps = 1e-3
F = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)); F /= norm(F, 2)
U = Ustar @ (np.eye(d) + eps * F)

def path_min_dist(Ustar, U, n=101):
    """min_{t} distancia del espectro de X(t)=U*+t(U-U*) al corte (-inf,0]."""
    mind = np.inf
    for t in np.linspace(0, 1, n):
        ev = np.linalg.eigvals(Ustar + t * (U - Ustar))
        dist = min(abs(z.imag) if z.real <= 0 else np.inf for z in ev)
        if any(abs(z) < 1e-14 for z in ev):
            dist = 0.0
        mind = min(mind, dist)
    return mind

dmin = path_min_dist(Ustar, U)
print(f"   cond. de camino: min dist espectro->(-inf,0] = {dmin:.4f} (>0: hipotesis OK)")

def estimate_Llog(X, Y, n_points=41, n_quad=400, smax=50.0):
    s, w = np.polynomial.legendre.leggauss(n_quad)
    s = (s + 1) * smax / 2; w = w * smax / 2
    Lm = 0.0
    for t in np.linspace(0, 1, n_points):
        Xt = Y + t * (X - Y)
        integ = sum(wi * norm(np.linalg.inv(Xt + si * np.eye(X.shape[0])), 2) ** 2
                    for si, wi in zip(s, w))
        Lm = max(Lm, integ)
    return Lm

C = norm((logm(U) + logm(U).conj().T) / 2, 'fro')
diffF = norm(U - Ustar, 'fro')
Llog = estimate_Llog(U, Ustar)
print(f"   C={C:.6e}  ||U-U*||_F={diffF:.6e}  L_log={Llog:.4f}")
print(f"   RHS=L_log*||U-U*||_F={Llog * diffF:.6e}  cumple C<=RHS: {C <= Llog * diffF}")

print("=" * 70)
print("T5. Remark 5.2: autovalor de U* cerca de -1 => L_log se dispara")
H = rand_herm(d, 6)
w_, V_ = np.linalg.eigh(H)
w_[0] = np.pi - 1e-4          # autovalor de U*=e^{iH} en angulo pi-1e-4
H2 = V_ @ np.diag(w_) @ V_.conj().T
Ustar2 = expm(1j * H2)
U2 = Ustar2 @ (np.eye(d) + eps * F)
Llog2 = estimate_Llog(U2, Ustar2)
C2 = norm((logm(U2) + logm(U2).conj().T) / 2, 'fro')
print(f"   L_log={Llog2:.4g}  (vs {Llog:.4f} antes)  C={C2:.3e}  ||U-U*||_F={norm(U2-Ustar2,'fro'):.3e}")
print(f"   RHS={Llog2 * norm(U2 - Ustar2, 'fro'):.3e}  cumple: {C2 <= Llog2 * norm(U2 - Ustar2, 'fro')}")

print("=" * 70)
print("T6. Teorema 6.2 (error Pade): ||[r_m(K/N)]^N - e^K|| <= N * delta_m(||K||_2/N)")
m = 7
from math import factorial
coef = [factorial(2 * m - k) * factorial(m) / (factorial(2 * m) * factorial(m - k) * factorial(k))
        for k in range(m + 1)]

def rm(A):
    P = np.zeros_like(A); Qm = np.zeros_like(A)
    Ak = np.eye(A.shape[0], dtype=complex)
    for k, ck in enumerate(coef):
        P = P + ck * Ak
        Qm = Qm + ck * ((-1) ** k) * Ak
        Ak = Ak @ A
    return np.linalg.solve(Qm, P)

Kp = -1j * rand_herm(10, 7)
Kp = 8.0 * Kp / norm(Kp, 2)   # norma espectral 8, N=8 => rho=1 (no trivial)
N = 8
R = np.linalg.matrix_power(rm(Kp / N), N)
lhs = norm(R - expm(Kp), 2)
ys = np.linspace(0, norm(Kp, 2) / N, 20001)
delta = max(abs(rm(np.array([[1j * y]]))[0, 0] - np.exp(1j * y)) for y in ys)
print(f"   lhs={lhs:.3e}  N*delta_m={N * delta:.3e}  cumple={lhs <= N * delta}")
print(f"   residuo de unitaridad de [r_7(K/8)]^8: {norm(R.conj().T @ R - np.eye(10), 2):.2e}")

print("=" * 70)
print("T7. Prop. 8.1: el factor polar minimiza ||M - V||_F sobre unitarias V")
M = rng.standard_normal((20, 20)) + 1j * rng.standard_normal((20, 20))
Q, Hp = polar(M)
base = norm(M - Q, 'fro')
vals = [norm(M - rand_unitary(20, 1000 + i), 'fro') for i in range(50)]
print(f"   ||M-Q||_F={base:.4f}  mejor de 50 unitarias aleatorias={min(vals):.4f}  Q optimal={base <= min(vals)}")

print("=" * 70)
print("T8. Teorema 7.1 en el escenario E1: ||e^K - U*|| <= (e^C - 1) + eps_input")
d = 16
Ms = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
A_star = -1j * (Ms + Ms.conj().T) / 2
E0 = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
E = (E0 + E0.conj().T) / 2; E /= norm(E, 'fro')
epsv = 1e-4
A_tilde = A_star + epsv * E
Kk, Ss = (A_tilde - A_tilde.conj().T) / 2, (A_tilde + A_tilde.conj().T) / 2
U_star = expm(A_star); U_tilde = expm(A_tilde); U_pege = expm(Kk)
Cf = norm(Ss, 'fro')
print(f"   C=||S||_F={Cf:.6e} (¿= eps? eps={epsv})")
e_input = norm(U_tilde - U_star, 2); e_op = norm(U_pege - U_star, 2)
print(f"   eps_input={e_input:.3e}  e^C-1={np.exp(Cf) - 1:.3e}  e_op={e_op:.3e}")
print(f"   cumple Teor 7.1: {e_op <= (np.exp(Cf) - 1) + e_input}")
print(f"   defecto de U_tilde={norm(U_tilde.conj().T @ U_tilde - np.eye(d), 2):.3e} vs e^(2C)-1={np.exp(2 * Cf) - 1:.3e}")
print(f"   defecto de U_pege={norm(U_pege.conj().T @ U_pege - np.eye(d), 2):.3e} (machine eps => el defecto estr. NO aparece en U_pege)")

print("=" * 70)
print("T9. Codigo del Apendice B: E1 (d=16) y E3 (d=32) ejecutados tal cual")

def lanczos_spectral_norm(S, tol=1e-6, maxiter=200):
    dd = S.shape[0]
    if dd <= 64: return norm(S, 2)
    from scipy.sparse.linalg import eigsh
    v0 = np.random.randn(dd) + 1j * np.random.randn(dd); v0 /= np.linalg.norm(v0)
    lmax = eigsh(S, k=1, which='LA', v0=v0, tol=tol, maxiter=maxiter, return_eigenvectors=False)[0]
    lmin = eigsh(S, k=1, which='SA', v0=v0, tol=tol, maxiter=maxiter, return_eigenvectors=False)[0]
    return max(abs(lmax), abs(lmin))

import pandas as pd

def experiment_E1(d=16, eps_list=(1e-2, 1e-4, 1e-6, 1e-8), seed=42):
    rows = []
    for eps_i in eps_list:
        r = np.random.default_rng(seed)
        Mm = r.standard_normal((d, d)) + 1j * r.standard_normal((d, d))
        As = -1j * (Mm + Mm.conj().T) / 2
        E0r = r.standard_normal((d, d)) + 1j * r.standard_normal((d, d))
        Er = (E0r + E0r.conj().T) / 2; Er /= norm(Er, 'fro')
        At = As + eps_i * Er
        Kk, Ss = (At - At.conj().T) / 2, (At + At.conj().T) / 2
        Cc = norm(Ss, 'fro'); C2 = lanczos_spectral_norm(Ss)
        Us = expm(As); Ut = expm(At); Up = expm(Kk)
        E_struct = norm(Ut - Up, 2); E_input = norm(Ut - Us, 2); E_op = norm(Up - Us, 2)
        B_total = (np.exp(Cc) - 1) + E_input
        rows.append(dict(eps=eps_i, E_op=E_op, C=Cc, C2=C2, B_total=B_total,
                         R_cert=E_op / B_total if B_total > 0 else np.nan,
                         R_struct=E_struct / (np.exp(C2) - 1) if C2 > 0 else np.nan))
    return pd.DataFrame(rows)

print("--- E1 (d=16, E Hermitiana) ---")
print(experiment_E1().to_string(index=False))

def experiment_E3(d=32, epsv=1e-4, seed=42):
    import time
    r = np.random.default_rng(seed)
    Mm = r.standard_normal((d, d)) + 1j * r.standard_normal((d, d))
    As = -1j * (Mm + Mm.conj().T) / 2
    Er = r.standard_normal((d, d)) + 1j * r.standard_normal((d, d))
    Er = (Er + Er.conj().T) / 2; Er /= norm(Er, 'fro')
    At = As + epsv * Er
    Us = expm(As); Ut = expm(At)
    Kk, Ss = (At - At.conj().T) / 2, (At + At.conj().T) / 2
    Up = expm(Kk); Upol = polar(Ut)[0]
    rows = [
        dict(method='uncorrected', E_op=norm(Ut - Us, 2),
             E_unit=norm(Ut.conj().T @ Ut - np.eye(d), 2), cert='no'),
        dict(method='polar', E_op=norm(Upol - Us, 2),
             E_unit=norm(Upol.conj().T @ Upol - np.eye(d), 2), cert='no'),
        dict(method='PEGE-pade', E_op=norm(Up - Us, 2),
             E_unit=norm(Up.conj().T @ Up - np.eye(d), 2), cert='yes'),
    ]
    t0 = time.perf_counter(); expm(Kk); t1 = time.perf_counter()
    t2 = time.perf_counter(); polar(Ut); t3 = time.perf_counter()
    print(f"   tiempos (d={d}): expm(K)={1e3 * (t1 - t0):.1f} ms, polar={1e3 * (t3 - t2):.1f} ms")
    return pd.DataFrame(rows)

print("--- E3 (d=32, eps=1e-4) ---")
print(experiment_E3().to_string(index=False))
