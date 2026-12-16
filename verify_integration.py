# Verificacion numerica de los resultados nuevos a integrar en el articulo final.
# Entorno: NumPy 2.1.3, SciPy 1.14.1, mpmath 1.3.0, un hilo BLAS, dps=50.
# Cada bloque imprime PASS/FAIL con los numeros que iran al manuscrito.
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import pandas as pd
import time
from scipy.linalg import expm, logm, polar, norm
from scipy import sparse
from scipy.sparse.linalg import expm as spexpm
import mpmath as mp

mp.mp.dps = 50

def expm_mp(A):
    n = A.shape[0]
    Am = mp.matrix([[mp.mpc(A[i, j]) for j in range(n)] for i in range(n)])
    R = mp.expm(Am)
    return np.array([[complex(R[i, j]) for j in range(n)] for i in range(n)], dtype=complex)

def rand_gen(d, seed):
    r = np.random.default_rng(seed)
    return r.standard_normal((d, d)) + 1j*r.standard_normal((d, d))

def unitary(d, seed):
    M = rand_gen(d, seed) / np.sqrt(d)
    Q, _ = polar(M)
    return Q

def timeit(f, n=50, warmup=3):
    for _ in range(warmup):
        f()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); f(); ts.append(1e3*(time.perf_counter() - t0))
    return float(np.median(ts))

print("=== 1. lem:growth: ||e^{tA}||_2 <= e^{t mu2(A)} ===")
ok = True
for seed in range(5):
    A = rand_gen(12, seed)
    mu2 = np.linalg.norm((A + A.conj().T)/2, 2)  # lambda_max((A+A^dag)/2) via Hermitian norm
    mu2 = np.max(np.linalg.eigvalsh((A + A.conj().T)/2).real)
    for t in (0.5, 1.0, 2.0):
        ok &= norm(expm(t*A), 2) <= np.exp(t*mu2) + 1e-12
print("PASS" if ok else "FAIL")

print("=== 2. lem:fwd: ||e^{K+D}-e^K||_2 <= e^{||D||_2}-1, K anti-Hermitian ===")
ok = True
for seed in range(8):
    K = -1j*(rand_gen(10, seed) + rand_gen(10, seed).conj().T)/2
    D = rand_gen(10, seed + 100); D *= 0.7/np.linalg.norm(D, 2)
    lhs = norm(expm(K + D) - expm(K), 2)
    ok &= lhs <= np.exp(np.linalg.norm(D, 2)) - 1 + 1e-12
print("PASS" if ok else "FAIL")

print("=== 3. prop:polar-cert ===")
d = 10
Ms, Qs = [], []
ok_i = ok_ii = ok_iii = ok_c1 = ok_c2 = True
for seed in range(6):
    M = rand_gen(d, seed) + 0.3*np.eye(d)
    sig = np.linalg.svd(M, compute_uv=False)
    Q = polar(M)[0]
    ok_i &= abs(norm(M - Q, 2) - np.max(np.abs(sig - 1))) < 1e-10
    Vs = [unitary(d, seed + 1000 + k) for k in range(50)]
    dist_Q = norm(M - Q, 2)
    ok_ii &= all(dist_Q <= norm(M - V, 2) + 1e-10 for V in Vs)
    # (iii) M = e^{K+S}
    K = -1j*(rand_gen(d, seed + 2000) + rand_gen(d, seed + 2000).conj().T)/2
    S = (rand_gen(d, seed + 3000) + rand_gen(d, seed + 3000).conj().T)/2
    M2 = expm(K + S); Q2 = polar(M2)[0]
    c = np.linalg.norm(S, 2)
    ok_iii &= norm(M2 - Q2, 2) <= np.exp(c) - 1 + 1e-10
    sig2 = np.linalg.svd(M2, compute_uv=False)
    ok_iii &= (sig2.min() >= np.exp(-c) - 1e-10) and (sig2.max() <= np.exp(c) + 1e-10)
    Ustar = unitary(d, seed + 4000)
    ein = norm(M2 - Ustar, 2)
    ok_c1 &= norm(Q2 - Ustar, 2) <= (np.exp(c) - 1) + ein + 1e-10
    ok_c2 &= norm(Q2 - Ustar, 2) <= 2*ein + 1e-10
print(f"(i) ||M-Q||_2 = max|sigma-1|: {'PASS' if ok_i else 'FAIL'}")
print(f"(ii) 2-norm optimality sobre 300 unitarias: {'PASS' if ok_ii else 'FAIL'}")
print(f"(iii) sigma_j in [e^-c, e^c] y ||M-Q||_2 <= e^c-1: {'PASS' if ok_iii else 'FAIL'}")
print(f"certificado ||Q-U*|| <= (e^c-1)+||M-U*||: {'PASS' if ok_c1 else 'FAIL'}")
print(f"certificado ||Q-U*|| <= 2||M-U*||:        {'PASS' if ok_c2 else 'FAIL'}")

print("=== 4. prop:Llog-checkable y caso normal exacto ===")
def true_Llog(X, Y, n_t=15, n_s=600, smax=200.0):
    L = 0.0
    for t in np.linspace(0, 1, n_t):
        Xt = Y + t*(X - Y)
        nx = np.linalg.norm(Xt, 2)
        ss = np.linspace(0.0, smax, n_s)
        vals = np.array([np.linalg.norm(np.linalg.inv(Xt + s*np.eye(X.shape[0])), 2)**2 for s in ss])
        integ = np.trapezoid(vals, ss)
        tail = 1.0/(smax - nx) if smax > nx else np.inf
        L = max(L, integ + tail)
    return L

eta_s = 1.2                      # margen a la rama: |theta_j| <= pi - eta_s
kappa = np.sin(eta_s/2)
ok_path = ok_bound = True
for seed in range(4):
    th = (2*np.random.default_rng(seed).random(6) - 1)*(np.pi - eta_s)
    Vv = unitary(6, seed + 5000)
    Y = Vv @ np.diag(np.exp(1j*th)) @ Vv.conj().T
    E0 = rand_gen(6, seed + 6000); r = 0.5*kappa
    X = Y + r*E0/np.linalg.norm(E0, 2)
    for t in np.linspace(0, 1, 21):
        Xt = X + t*(Y - X)
        for s in np.linspace(0, 30, 61):
            if np.min(np.abs(np.linalg.eigvals(Xt + s*np.eye(6)))) < 1e-12:
                ok_path = False
    bound = 1.0/(kappa*(kappa - r))
    ok_bound &= true_Llog(X, Y) <= bound + 1e-6
    print(f"  seed {seed}: L_true={true_Llog(X, Y):.4f} <= 1/(k(k-r))={bound:.4f}")
print(f"camino espectral libre de (-inf,0]: {'PASS' if ok_path else 'FAIL'}")
print(f"L_log <= 1/(k(k-r)):                {'PASS' if ok_bound else 'FAIL'}")
# caso normal X=Y: L_log = max theta/sin theta vs integral
th = np.array([0.3, 1.1, 2.0, -0.7])
Y = unitary(4, 777) @ np.diag(np.exp(1j*th)) @ unitary(4, 777).conj().T
L_exact = np.max(np.abs(th)/np.sin(np.abs(th)))
print(f"normal X=Y: L_int={true_Llog(Y, Y):.6f} vs max|theta/sin theta|={L_exact:.6f} "
      f"-> {'PASS' if abs(true_Llog(Y, Y) - L_exact) < 1e-3 else 'FAIL'}")

print("=== 5. prop:normal: S_2 = max |log sigma_j(U)| para A~ normal ===")
ok = True
for seed in range(5):
    evals = np.random.default_rng(seed).standard_normal(8) + 1j*np.random.default_rng(seed+1).standard_normal(8)
    Vv = unitary(8, seed + 9000)
    A_tilde = Vv @ np.diag(evals) @ Vv.conj().T
    S = (A_tilde + A_tilde.conj().T)/2
    U = expm(A_tilde)
    lhs = np.linalg.norm(S, 2)
    rhs = np.max(np.abs(np.log(np.linalg.svd(U, compute_uv=False))))
    ok &= abs(lhs - rhs) < 1e-9
print("PASS" if ok else "FAIL")

print("=== 6. E1 con epsilon_input A PRIORI (30 semillas, ref. 50 digitos) ===")
rows = []
for eps in (1e-2, 1e-4, 1e-6, 1e-8):
    recs, viol, viol_def = [], 0, 0
    for s_ in range(42, 72):
        A_star = -1j*(rand_gen(16, s_) + rand_gen(16, s_).conj().T)/2
        E = rand_gen(16, s_ + 10000); E /= np.linalg.norm(E, 'fro')
        A_tilde = A_star + eps*E
        K, S = (A_tilde - A_tilde.conj().T)/2, (A_tilde + A_tilde.conj().T)/2
        c = np.linalg.norm(S, 2)
        U_star_ref = expm_mp(A_star); U_pege_ref = expm_mp(K)
        Ud = expm(K)
        e_exp = norm(Ud - U_pege_ref, 2)
        ein_prior = np.exp(eps*np.linalg.norm(E, 2)) - 1     # lem:fwd, sin oraculo
        B_prior = (np.exp(c) - 1) + ein_prior + e_exp
        E_op = norm(Ud - U_star_ref, 2)
        if E_op > B_prior: viol += 1
        if norm(Ud.conj().T @ Ud - np.eye(16), 2) > 2*e_exp + e_exp**2 + 1e-18: viol_def += 1
        recs.append((E_op, c, ein_prior, B_prior, E_op/B_prior))
    a = np.array(recs)
    rows.append(dict(eps=eps, E_op_mean=a[:, 0].mean(), E_op_std=a[:, 0].std(),
                     c_mean=a[:, 1].mean(), ein_prior_mean=a[:, 2].mean(),
                     B_mean=a[:, 3].mean(), R_mean=a[:, 4].mean(),
                     R_min=a[:, 4].min(), R_max=a[:, 4].max(),
                     viol=viol, viol_def=viol_def))
df1 = pd.DataFrame(rows)
print(df1.round(6).to_string(index=False))
os.makedirs("outputs_verification", exist_ok=True)
df1.to_csv(os.path.join("outputs_verification", "results_E1_prior.csv"), index=False)

print("=== 7. E1s estructurado Pauli (q=4, d=16) y tiempos ===")
I2 = sparse.identity(2, format='csr')
PX = sparse.csr_matrix([[0, 1], [1, 0]], dtype=complex)
PY = sparse.csr_matrix([[0, -1j], [1j, 0]], dtype=complex)
PZ = sparse.csr_matrix([[1, 0], [0, -1]], dtype=complex)
PL = {'I': I2, 'X': PX, 'Y': PY, 'Z': PZ}

def pauli_hamiltonian(q, seed, n_terms):
    rng = np.random.default_rng(seed)
    H = sparse.csr_matrix((2**q, 2**q), dtype=complex)
    for _ in range(n_terms):
        ops = [PL[rng.choice(list(PL.keys()))] for _ in range(q)]
        P = ops[0]
        for op in ops[1:]:
            P = sparse.kron(P, op, format='csr')
        H = H + rng.standard_normal()*P
    return H

q, d, eps = 4, 16, 1e-4
recs, viol = [], 0
for s_ in range(42, 72):
    H = pauli_hamiltonian(q, s_, n_terms=2*q + 1)
    A_star = (-1j*H).tocsr()
    E = sparse.random(d, d, density=0.15, format='csr', random_state=s_ + 20000,
                      data_rvs=lambda n: np.random.default_rng(s_+30000).standard_normal(n)
                      + 1j*np.random.default_rng(s_+40000).standard_normal(n))
    E = (E + E.conj().T)/2 + sparse.random(d, d, density=0.05, format='csr',
        random_state=s_+50000, data_rvs=lambda n: np.random.default_rng(s_+60000).standard_normal(n)
        + 1j*np.random.default_rng(s_+70000).standard_normal(n))
    E = E.tocsr(); E = E/np.linalg.norm(E.toarray(), 'fro')
    A_tilde = (A_star + eps*E).tocsr()
    Ks = ((A_tilde - A_tilde.conj().T)/2).tocsr()
    Ss = ((A_tilde + A_tilde.conj().T)/2).tocsr()
    c = np.linalg.norm(Ss.toarray(), 2)
    Kd, Ad = Ks.toarray(), A_tilde.toarray()
    U_star_ref = expm_mp((-1j*H).toarray())
    Ud = np.asarray(spexpm(Ks).todense())
    e_exp = norm(Ud - expm_mp(Kd), 2)
    ein_prior = np.exp(eps*np.linalg.norm(E.toarray(), 2)) - 1
    B_prior = (np.exp(c) - 1) + ein_prior + e_exp
    E_op = norm(Ud - U_star_ref, 2)
    if E_op > B_prior: viol += 1
    recs.append((E_op, c, B_prior, E_op/B_prior if B_prior > 0 else np.nan))
a = np.array(recs)
print(f"E1s (d=16, Pauli sparse): E_op={a[:,0].mean():.3e}±{a[:,0].std():.1e}  c={a[:,1].mean():.3e}  "
      f"B_prior={a[:,2].mean():.3e}  R_cert={a[:,3].mean():.3f} [{a[:,3].min():.3f},{a[:,3].max():.3f}]  "
      f"viol={viol}/30")
H0 = pauli_hamiltonian(q, 42, 2*q + 1)
A_star0 = (-1j*H0).tocsr()
E0 = sparse.random(d, d, density=0.15, format='csr', random_state=42+20000,
                   data_rvs=lambda n: np.random.default_rng(42+30000).standard_normal(n)
                   + 1j*np.random.default_rng(42+40000).standard_normal(n))
E0 = (E0 + E0.conj().T)/2; E0 = E0.tocsr(); E0 /= np.linalg.norm(E0.toarray(), 'fro')
A_t0 = (A_star0 + eps*E0).tocsr()
K0 = ((A_t0 - A_t0.conj().T)/2).tocsr()
U_t0 = np.asarray(spexpm(A_t0).todense())
t_spexpm = timeit(lambda: spexpm(K0))
t_dense_expm = timeit(lambda: expm(K0.toarray()))
t_polar = timeit(lambda: polar(U_t0))
print(f"tiempos d=16: sparse expm(K)={t_spexpm:.3f} ms  dense expm(K)={t_dense_expm:.3f} ms  polar(U_tilde)={t_polar:.3f} ms")

print("=== 8. E3 con certificado de polar (d=32, eps=1e-4, ref. 50 digitos) ===")
A_star = -1j*(rand_gen(32, 42) + rand_gen(32, 42).conj().T)/2
E = rand_gen(32, 42 + 10000); E /= np.linalg.norm(E, 'fro')
A_tilde = A_star + eps*E
K, S = (A_tilde - A_tilde.conj().T)/2, (A_tilde + A_tilde.conj().T)/2
c = np.linalg.norm(S, 2)
U_star_ref = expm_mp(A_star); U_tilde = expm(A_tilde)
U_pege = expm(K); U_polar = polar(U_tilde)[0]
e_exp = norm(U_pege - expm_mp(K), 2)
ein_prior = np.exp(eps*np.linalg.norm(E, 2)) - 1
B_prior = (np.exp(c) - 1) + ein_prior + e_exp
print(f"c={c:.3e}  ein_prior={ein_prior:.3e}  e_exp={e_exp:.1e}  B_prior={B_prior:.3e}")
print(f"E_op polar={norm(U_polar-U_star_ref,2):.3e} (<=B: {norm(U_polar-U_star_ref,2) <= B_prior})")
print(f"E_op PEGE ={norm(U_pege-U_star_ref,2):.3e} (<=B: {norm(U_pege-U_star_ref,2) <= B_prior})")
print(f"defecto U_approx={norm(U_tilde.conj().T@U_tilde-np.eye(32),2):.3e} vs e^(2c)-1={np.exp(2*c)-1:.3e}")
t_polar32 = timeit(lambda: polar(U_tilde)); t_expm32 = timeit(lambda: expm(K))
print(f"tiempos d=32: polar={t_polar32:.3f} ms  expm(K)={t_expm32:.3f} ms")
