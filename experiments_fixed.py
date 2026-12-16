# Experimentos E1/E3 corregidos segun la auditoria (codigo no degenerado).
# Cambios respecto al Apendice B del manuscrito:
#   (1) perturbacion GENERAL (no Hermitizada) => K != A_star, E_op != 0;
#   (2) referencias de alto precision (mpmath, 50 digitos) para medir
#       E_op, E_input y eps_exp sin contaminacion de redondeo de scipy;
#   (3) epsilon_exp explicito en B_total (consistente con Teorema 7.1);
#   (4) n_seeds = 30 con media y dispersion (sin una semilla unica);
#   (5) verificacion numerica de la desigualdad corregida
#       ||U^dag U - I|| <= 2 eps_exp + eps_exp^2 (Teorema 7.1(ii) corregido);
#   (6) E3 con tiempos por metodo (mediana de 30 repeticiones) y modo log.
import os

import numpy as np
import pandas as pd
import time
from scipy.linalg import expm, logm, polar, norm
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

def experiment_E1_fixed(d=16, eps_list=(1e-2, 1e-4, 1e-6, 1e-8), seed0=42, n_seeds=30):
    rows = []
    for eps in eps_list:
        recs = []
        viol_cover, viol_defect = 0, 0
        for s in range(seed0, seed0 + n_seeds):
            M = rand_gen(d, s)
            A_star = -1j*(M + M.conj().T)/2                     # anti-Hermitiano
            E = rand_gen(d, s + 10_000)
            E /= np.linalg.norm(E, 'fro')                       # perturbacion GENERAL
            A_tilde = A_star + eps*E
            K, S = (A_tilde - A_tilde.conj().T)/2, (A_tilde + A_tilde.conj().T)/2
            C = np.linalg.norm(S, 'fro')
            U_star_ref = expm_mp(A_star)                        # referencia 50 digitos
            U_pege_ref = expm_mp(K)
            Ud = expm(K)
            E_op = norm(Ud - U_star_ref, 2)
            E_input = norm(expm(A_tilde) - U_star_ref, 2)       # incluye redondeo de expm
            e_exp = norm(Ud - U_pege_ref, 2)                    # redondeo de expm(K)
            B_total = (np.exp(C) - 1) + E_input + e_exp
            R_cert = E_op/B_total if B_total > 0 else np.nan
            if E_op > B_total:
                viol_cover += 1
            E_unit = norm(Ud.conj().T @ Ud - np.eye(d), 2)
            if E_unit > 2*e_exp + e_exp**2 + 1e-18:             # Teor. 7.1(ii) corregido
                viol_defect += 1
            recs.append((E_op, C, E_input, e_exp, B_total, R_cert, E_unit))
        a = np.array(recs)
        rows.append(dict(
            eps=eps,
            E_op_mean=a[:, 0].mean(), E_op_std=a[:, 0].std(),
            C_mean=a[:, 1].mean(),
            E_input_mean=a[:, 2].mean(), e_exp_mean=a[:, 3].mean(),
            B_total_mean=a[:, 4].mean(),
            R_cert_mean=a[:, 5].mean(), R_cert_min=np.nanmin(a[:, 5]),
            R_cert_max=np.nanmax(a[:, 5]),
            viol_cobertura=viol_cover, viol_defecto=viol_defect,
        ))
    return pd.DataFrame(rows)

def experiment_E3_fixed(d=32, eps=1e-4, seed=42, n_rep=30):
    M = rand_gen(d, seed)
    A_star = -1j*(M + M.conj().T)/2
    E = rand_gen(d, seed + 10_000)
    E /= np.linalg.norm(E, 'fro')                               # perturbacion GENERAL
    A_tilde = A_star + eps*E
    U_star_ref = expm_mp(A_star)
    U_tilde = expm(A_tilde)
    K, S = (A_tilde - A_tilde.conj().T)/2, (A_tilde + A_tilde.conj().T)/2
    C = np.linalg.norm(S, 'fro')

    def timeit(f, n=n_rep):
        ts = []
        for _ in range(n):
            t0 = time.perf_counter(); f(); ts.append(1e3*(time.perf_counter() - t0))
        return float(np.median(ts))

    U_pege = expm(K)
    U_polar = polar(U_tilde)[0]
    Klog = None
    def _logmode():
        nonlocal Klog
        Klog = (logm(U_tilde) - logm(U_tilde).conj().T)/2
    t_log = timeit(_logmode)
    U_logm = expm(Klog)

    E_input = norm(U_tilde - U_star_ref, 2)
    rows = [
        dict(metodo='sin corregir', E_op=norm(U_tilde - U_star_ref, 2),
             E_unit=norm(U_tilde.conj().T @ U_tilde - np.eye(d), 2),
             T_ms=0.0, certificado='no'),
        dict(metodo='polar', E_op=norm(U_polar - U_star_ref, 2),
             E_unit=norm(U_polar.conj().T @ U_polar - np.eye(d), 2),
             T_ms=timeit(lambda: polar(U_tilde)), certificado='no'),
        dict(metodo='PEGE-Pade (gen.)', E_op=norm(U_pege - U_star_ref, 2),
             E_unit=norm(U_pege.conj().T @ U_pege - np.eye(d), 2),
             T_ms=timeit(lambda: expm(K)), certificado='si'),
        dict(metodo='PEGE-Pade (log)', E_op=norm(U_logm - U_star_ref, 2),
             E_unit=norm(U_logm.conj().T @ U_logm - np.eye(d), 2),
             T_ms=t_log, certificado='si'),
    ]
    return pd.DataFrame(rows), dict(C=C, E_input=E_input, d=d, eps=eps)

OUT_VDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs_verification")
os.makedirs(OUT_VDIR, exist_ok=True)

if __name__ == "__main__":
    print("=== E1 corregido (d=16, perturbacion GENERAL, 30 semillas, ref. 50 digitos) ===")
    df1 = experiment_E1_fixed()
    print(df1.round(6).to_string(index=False))
    print("\n=== E3 corregido (d=32, perturbacion GENERAL, ref. 50 digitos) ===")
    df3, info = experiment_E3_fixed()
    print(df3.round(8).to_string(index=False))
    print(f"\ninfo E3: C={info['C']:.6e}  E_input={info['E_input']:.6e}  (d={info['d']}, eps={info['eps']})")
    df1.to_csv(os.path.join(OUT_VDIR, "results_E1_fixed.csv"), index=False)
    df3.to_csv(os.path.join(OUT_VDIR, "results_E3_fixed.csv"), index=False)
    print("\nCSV guardados en outputs_verification/")
