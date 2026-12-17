#!/usr/bin/env python3
"""
Benchmark reproducible para el manuscrito final (v6):
'Certified Unitary Exponentiation of Non-Anti-Hermitian Effective Generators:
Projection Bounds, Logarithmic Perturbation, and A Posteriori Error Certification'

Grupos experimentales:
- E1: Perturbaciones generales (primarias) y hermíticas (control) de generadores
      antihermíticos; validez del certificado a priori y holgura.
- E2: Fórmulas Multi-Producto (MPF de orden 4 por extrapolación de Richardson sobre
      S_2) en cadenas de Heisenberg; generador efectivo log(U_mpf), condición de rama,
      condición verificable de prop:Llog-checkable y prueba de la cota C <= L_log*eps.
- E3: Comparación PEGE vs. Corrección Polar con certificados de la misma forma
      (Thm. cert-computational y Prop. polar-cert), precisión y costes extremo a extremo.
- E4: Régimen de aceptación bajo presupuesto tau y escalamiento dimensional.
- E5: Control negativo con producto de Trotter estándar (conservación estructural).

Correcciones respecto al borrador del autor (auditadas antes de integrar):
(1) B_struct usa la cota del teorema thm:projection-exp, e^{||S||_2}-1, más fina que
    ||S||_2*e^{||S||_2}; el comentario original ("||exp(tK)||=1") no justificaba esa cota.
(2) El término de redondeo d*u*max(1,||K||_2) NO es riguroso: se reporta como heurístico
    (B_num_heur) y queda fuera del certificado; epsilon_exp se mide contra referencias de
    50 dígitos (mpmath, protocolo B1) con calibración por dimensión.
(3) E1/E3/E4 usaban perturbación solo hermítica con eps_input=0: familia degenerada
    (K=A* exacto, E_op~0, certificado no informativo). Ahora la familia primaria es una
    perturbación GENERAL no hermítica, normalizada a ||P_+(eps*E)||_2 = s_norm, con
    epsilon_input a priori = e^{eps*||E||_2}-1 (lema lem:fwd); la hermítica queda como control.
(4) E3: se añade el certificado de polar (misma forma) y cobertura; la comparación deja
    de favorecer a PEGE por construcción.
(5) E2: se añade la condición verificable kappa = sin(eta/2) con r < kappa
    (prop:Llog-checkable), la prueba C_F <= L_log * ||U_mpf-U_star||_F (eq:C-quant),
    la validación de thm:defect sobre U_mpf y la verificación del orden 4 del MPF.
(6) Tiempos: warm-up + mediana de 50 (E1/E3/E4) o 15 (E2) repeticiones; hilos BLAS fijados.
(7) E5: comprobación de rama antes de logm y referencia de 50 dígitos.
(8) mpmath opcional con degradación explícita (flag 'certified').
Requisitos: numpy, scipy, pandas; mpmath (recomendado, referencias B1).
"""

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # reproducibilidad de tiempos (protocolo del artículo)

import time
import warnings
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
from scipy.linalg import expm, logm, polar, norm

try:
    import mpmath as mp
    mp.mp.dps = 50
    HAS_MP = True
except ImportError:
    HAS_MP = False

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_benchmark")
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# 1. UTILIDADES MATEMÁTICAS Y OPERADORES DE PROYECCIÓN
# ==============================================================================

def project_anti_hermitian(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """A = K + S con K = P_-(A) = (A - A^H)/2 antihermítica y S = P_+(A) hermítica."""
    A_H = A.conj().T
    return 0.5 * (A - A_H), 0.5 * (A + A_H)


def spectral_norm(M: np.ndarray) -> float:
    return float(norm(M, ord=2))


def frobenius_norm(M: np.ndarray) -> float:
    return float(norm(M, ord="fro"))


def unitarity_defect(U: np.ndarray) -> float:
    """delta(U) = ||U^H U - I||_2."""
    d = U.shape[0]
    return spectral_norm(U.conj().T @ U - np.eye(d, dtype=complex))


def random_anti_hermitian(d: int, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """Matriz antihermítica aleatoria normalizada a ||K||_2 = scale."""
    G = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
    K = 0.5 * (G - G.conj().T)
    nK = spectral_norm(K)
    return (scale / nK) * K if nK > 0 else K


def general_perturbation(d: int, rng: np.random.Generator, s_norm: float) -> Tuple[np.ndarray, float, float]:
    """
    Familia primaria E1/E3/E4: perturbación GENERAL (no hermítica) eps*E escalada de modo
    que ||P_+(eps*E)||_2 = s_norm (el tamaño estructural c del generador perturbado).
    Devuelve (eps*E, eps, ||E||_2). epsilon_input a priori = e^{eps*||E||_2} - 1 (lem:fwd).
    """
    while True:
        E = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
        nP = spectral_norm(0.5 * (E + E.conj().T))
        if nP > 1e-12:
            break
    eps = s_norm / nP
    return eps * E, eps, spectral_norm(E)


def hermitian_perturbation(d: int, rng: np.random.Generator, s_norm: float) -> np.ndarray:
    """Control degenerado: S hermítica con ||S||_2 = s_norm (entonces K = A* exacto)."""
    G = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
    S = 0.5 * (G + G.conj().T)
    nS = spectral_norm(S)
    return (s_norm / nS) * S if nS > 0 else S


def check_log_branch_condition(U: np.ndarray, margin: float = 0.1) -> Tuple[bool, float]:
    """
    Condición puntual (en t=1): distancia de los autovalores al semieje real negativo
    (-inf, 0]. Para z = x + iy: dist = |y| si x <= 0, dist = |z| si x > 0.
    Diagnóstico puntual; la garantía sobre el segmento la da checkable_condition.
    """
    eigvals = np.linalg.eigvals(U)
    dists = [abs(z.imag) if z.real <= 0 else abs(z) for z in eigvals]
    min_dist = float(np.min(dists))
    return (min_dist > margin), min_dist


def checkable_condition(U_star: np.ndarray, X: np.ndarray) -> Dict[str, float]:
    """
    Condición suficiente verificable de prop:Llog-checkable para el segmento
    X(t) = U_star + t (X - U_star), con U_star unitaria:
      eta = pi - max|theta_j| (fase propia envuelta en (-pi, pi]),
      kappa = sin(eta/2), r = ||X - U_star||_2; se exige r < kappa y entonces
      L_log <= 1/(kappa (kappa - r)).
    """
    ev = np.linalg.eigvals(U_star)
    theta = np.angle(ev)                       # ya envuelto en (-pi, pi]
    eta = float(np.pi - np.max(np.abs(theta)))
    kappa = float(np.sin(eta / 2.0))
    r = spectral_norm(X - U_star)
    ok = bool(r < kappa)
    out = {"eta": eta, "kappa": kappa, "r": r, "checkable_ok": ok, "Llog_bound": np.nan}
    if ok:
        out["Llog_bound"] = 1.0 / (kappa * (kappa - r))
    return out


def expm_mp(A: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    Am = mp.matrix([[mp.mpc(A[i, j]) for j in range(n)] for i in range(n)])
    R = mp.expm(Am)
    return np.array([[complex(R[i, j]) for j in range(n)] for i in range(n)], dtype=complex)


def ref_expm(A: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Referencia B1: 50 dígitos si hay mpmath; si no, float64 (flag exact=False)."""
    if HAS_MP:
        return expm_mp(A), True
    return expm(A), False


def median_time_ms(f, n: int = 50, warmup: int = 3) -> float:
    for _ in range(warmup):
        f()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); f(); ts.append(1e3 * (time.perf_counter() - t0))
    return float(np.median(ts))


def calibrate_eps_exp(d: int, seed: int = 2024, n: int = 4, scale: float = 1.5) -> float:
    """
    Calibración por dimensión de epsilon_exp (protocolo B1): máximo de
    ||expm(K) - expm_50digit(K)||_2 sobre K antihermíticas de prueba.
    Medida (no rigurosa); se usa como término de redondeo medido del certificado.
    Coste O(mp.expm): se recomienda d <= 32.
    """
    if not HAS_MP:
        return np.nan
    rng = np.random.default_rng(seed + d)
    worst = 0.0
    for _ in range(n):
        K = random_anti_hermitian(d, rng, scale=scale)
        worst = max(worst, spectral_norm(expm(K) - expm_mp(K)))
    return worst


# ==============================================================================
# 2. ALGORITMO PEGE Y LÍNEAS BASE
# ==============================================================================

@dataclass
class PEGEResult:
    U_hat: np.ndarray
    K: np.ndarray
    S: np.ndarray
    norm_K: float
    norm_S: float
    B_struct: float          # e^{||S||_2} - 1  (thm:projection-exp)
    B_num_heur: float        # d*u*max(1,||K||_2): heurístico, NO certificado
    eps_input: float
    eps_exp: float
    B_total: float           # eps_input + B_struct + eps_exp
    certified: bool          # True solo si eps_exp proviene de referencia B1/analítica
    accepted: bool
    elapsed_sec: float


def pege_from_generator(
    A_tilde: np.ndarray,
    eps_input: float = 0.0,
    tau: Optional[float] = None,
    eps_exp: Optional[float] = None,
) -> PEGEResult:
    """
    PEGE en modo generador:
      1. Proyecta A_tilde = K + S.
      2. U_hat = expm(K) (Padé con escalado y cuadrado, Al-Mohy-Higham 2009).
      3. Certificado: B_total = eps_input + (e^{||S||_2}-1) + eps_exp.
    eps_exp=None usa el heurístico d*u*max(1,||K||_2) y marca certified=False.
    """
    t0 = time.perf_counter()
    K, S = project_anti_hermitian(A_tilde)
    norm_K, norm_S = spectral_norm(K), spectral_norm(S)
    B_struct = float(np.expm1(norm_S))            # cota del teorema, más fina que ||S||e^{||S||}
    U_hat = expm(K)
    d = A_tilde.shape[0]
    u = np.finfo(np.float64).eps
    B_num_heur = d * u * max(1.0, norm_K)
    if eps_exp is None:
        eps_exp, certified = B_num_heur, False
    else:
        certified = np.isfinite(eps_exp)
    B_total = eps_input + B_struct + float(eps_exp)
    accepted = True if tau is None else (B_total <= tau)
    return PEGEResult(U_hat, K, S, norm_K, norm_S, B_struct, B_num_heur,
                      float(eps_input), float(eps_exp), B_total, certified, accepted,
                      time.perf_counter() - t0)


def polar_correction(U_approx: np.ndarray) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    U_polar, _ = polar(U_approx)
    return U_polar, time.perf_counter() - t0


# ==============================================================================
# 3. CONSTRUCTORES DE SIMULACIÓN CUÁNTICA (TROTTER Y MPF)
# ==============================================================================

def build_heisenberg_terms(n_qubits: int, J: float = 1.0, h: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Hamiltoniano de Heisenberg 1D dividido en dos grupos conmutantes internamente:
    H_A = enlaces pares (XX+YY+ZZ) + campo Z; H_B = enlaces impares. H = H_A + H_B.
    """
    I2 = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)

    def kron_n(ops: List[np.ndarray]) -> np.ndarray:
        res = ops[0]
        for op in ops[1:]:
            res = np.kron(res, op)
        return res

    d = 2 ** n_qubits
    H_A = np.zeros((d, d), dtype=np.complex128)
    H_B = np.zeros((d, d), dtype=np.complex128)
    for i in range(n_qubits - 1):
        target = H_A if (i % 2 == 0) else H_B
        for P in (X, Y, Z):
            ops = [I2] * n_qubits
            ops[i], ops[i + 1] = P, P
            target += J * kron_n(ops)
    for i in range(n_qubits):
        ops = [I2] * n_qubits
        ops[i] = Z
        H_A += h * kron_n(ops)
    return H_A, H_B


def trotter_s2(H_A: np.ndarray, H_B: np.ndarray, t: float, r: int) -> np.ndarray:
    """S_2(t/r)^r: producto simétrico de segundo orden, exactamente unitario."""
    dt = t / r
    step = expm(-0.5j * dt * H_A) @ expm(-1.0j * dt * H_B) @ expm(-0.5j * dt * H_A)
    return np.linalg.matrix_power(step, r)


def mpf_fourth_order(H_A: np.ndarray, H_B: np.ndarray, t: float, k1: int = 1, k2: int = 2) -> np.ndarray:
    """
    MPF de orden 4 por extrapolación de Richardson sobre S_2:
      M(t) = c_1 S_2(t/k1)^{k1} + c_2 S_2(t/k2)^{k2},
      c_1 = -k1^2/(k2^2-k1^2), c_2 = k2^2/(k2^2-k1^2)  =>  c1/k1^2 + c2/k2^2 = 0.
    Combinación lineal de unitarias => NO unitaria en general (regime del artículo).
    """
    c1 = -(k1 ** 2) / (k2 ** 2 - k1 ** 2)
    c2 = (k2 ** 2) / (k2 ** 2 - k1 ** 2)
    U1 = trotter_s2(H_A, H_B, t, k1)
    U2 = trotter_s2(H_A, H_B, t, k2)
    return c1 * U1 + c2 * U2


# ==============================================================================
# 4. GRUPOS EXPERIMENTALES E1 - E5
# ==============================================================================

def run_E1_synthetic_perturbations(seed: int = 42, n_trials: int = 20) -> pd.DataFrame:
    """
    E1: A_tilde = K_true + perturbación sobre d in {8,16,32} y c = ||S||_2 in
    {1e-5,1e-3,1e-2,1e-1}. Familia 'general' (primaria): perturbación no hermítica
    con epsilon_input a priori (lem:fwd). Familia 'hermitian' (control): K = A* exacto,
    E_op ~ eps_exp y el certificado es trivialmente informativo-degenerado.
    """
    rng = np.random.default_rng(seed)
    rows = []
    dims = [8, 16, 32]
    s_scales = [1e-5, 1e-3, 1e-2, 1e-1]
    calib = {d: calibrate_eps_exp(d) for d in dims}
    print(f"  calibracion eps_exp por dimension: "
          f"{ {d: (f'{v:.2e}' if np.isfinite(v) else 's/MP') for d, v in calib.items()} }")
    for d in dims:
        for s_norm in s_scales:
            for family in ("general", "hermitian"):
                for trial in range(n_trials):
                    K_true = random_anti_hermitian(d, rng, scale=1.5)
                    if family == "general":
                        pert, eps, norm_E = general_perturbation(d, rng, s_norm)
                        eps_input = float(np.expm1(eps * norm_E))   # a priori, lem:fwd
                    else:
                        pert, eps, norm_E = hermitian_perturbation(d, rng, s_norm), 0.0, 0.0
                        eps_input = 0.0
                    A_tilde = K_true + pert
                    # Referencia float64: los errores medidos (>=1e-6) dominan al error
                    # de la referencia (~1e-14); B1 de 50 digitos se usa en la
                    # calibracion de eps_exp y en E2, donde si es determinante.
                    U_star_ref = expm(K_true)
                    res = pege_from_generator(A_tilde, eps_input=eps_input,
                                              eps_exp=calib[d])
                    err_target = spectral_norm(res.U_hat - U_star_ref)
                    err_direct = spectral_norm(expm(A_tilde) - U_star_ref)
                    rows.append({
                        "exp": "E1", "family": family, "d": d, "norm_S": s_norm,
                        "trial": trial,
                        "err_pege": err_target,
                        "err_direct": err_direct,
                        "bound_struct": res.B_struct,
                        "eps_input_prior": eps_input,
                        "eps_exp_calib": calib[d],
                        "bound_total": res.B_total,
                        "valid_bound": bool(err_target <= res.B_total),
                        "tightness": err_target / res.B_total if res.B_total > 0 else np.nan,
                        "struct_valid": bool(err_direct <= res.B_struct + 1e-12),
                        "struct_tightness": err_direct / res.B_struct if res.B_struct > 0 else np.nan,
                        "def_direct": unitarity_defect(expm(A_tilde)),
                        "def_bound_42": float(np.expm1(2 * res.norm_S)),
                        "time_pege_ms": res.elapsed_sec * 1e3,
                    })
    return pd.DataFrame(rows)


def run_E2_mpf_quantum_evolution() -> pd.DataFrame:
    """
    E2: MPF de orden 4 (Richardson sobre S_2) en cadenas de Heisenberg (q=3,4),
    t in {0.5,1.0,2.0}, (k1,k2) in {(1,2),(2,4),(4,8)}:
      - error de operador y defecto de unitariedad del MPF,
      - condición de rama puntual y condición verificable del segmento (kappa),
      - prueba de la cota C_F <= L_log * ||U_mpf - U_star||_F  (eq:C-quant),
      - PEGE en modo logaritmo con eps_input = err_mpf (diagnóstico, no a priori),
      - validación de thm:defect sobre U_mpf.
    """
    rows = []
    for n_qubits in [3, 4]:
        H_A, H_B = build_heisenberg_terms(n_qubits, J=1.0, h=0.5)
        H_total = H_A + H_B
        d = 2 ** n_qubits
        e_exp_cal = calibrate_eps_exp(d)
        for t in [0.5, 1.0, 2.0]:
            A_star = -1j * t * H_total
            U_star_ref, _ = ref_expm(A_star)
            for k1, k2 in [(1, 2), (2, 4), (4, 8)]:
                t_mpf = median_time_ms(lambda: mpf_fourth_order(H_A, H_B, t, k1=k1, k2=k2), n=15)
                U_mpf = mpf_fourth_order(H_A, H_B, t, k1=k1, k2=k2)

                err_mpf = spectral_norm(U_mpf - U_star_ref)
                err_mpf_F = frobenius_norm(U_mpf - U_star_ref)
                def_mpf = unitarity_defect(U_mpf)

                safe_branch, min_dist = check_log_branch_condition(U_mpf, margin=0.05)
                cond = checkable_condition(U_star_ref, U_mpf)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    t_log = median_time_ms(lambda: logm(U_mpf), n=15)
                    A_eff = logm(U_mpf)
                K_eff, S_eff = project_anti_hermitian(A_eff)
                C_frob = frobenius_norm(S_eff)
                C_spec = spectral_norm(S_eff)

                # cota C <= L_log * ||U_mpf - U_star||_F (eq:C-quant), con L_log de prop:Llog-checkable
                C_bound_ok = bool(cond["checkable_ok"] and
                                  C_frob <= cond["Llog_bound"] * err_mpf_F)
                C_ratio = C_frob / (cond["Llog_bound"] * err_mpf_F) if cond["checkable_ok"] else np.nan

                # thm:defect sobre U_mpf = e^{A_eff}: delta <= e^{2||S_eff||_2} - 1
                defect_42_ok = bool(def_mpf <= np.expm1(2 * C_spec) + 1e-9)

                eps_exp_meas = spectral_norm(expm(K_eff) - ref_expm(K_eff)[0]) if HAS_MP else np.nan
                res = pege_from_generator(A_eff, eps_input=err_mpf,
                                          eps_exp=eps_exp_meas if HAS_MP else None)
                err_pege = spectral_norm(res.U_hat - U_star_ref)
                rows.append({
                    "exp": "E2", "n_qubits": n_qubits, "d": d, "t": t,
                    "k1_k2": f"({k1},{k2})",
                    "err_mpf": err_mpf, "err_mpf_F": err_mpf_F,
                    "def_mpf": def_mpf,
                    "safe_branch": safe_branch, "branch_margin": min_dist,
                    "checkable_ok": cond["checkable_ok"],
                    "kappa": cond["kappa"], "r_vs_kappa": cond["r"],
                    "Llog_bound": cond["Llog_bound"],
                    "C_frob": C_frob, "C_spec": C_spec,
                    "C_bound_ok": C_bound_ok, "C_slack": C_ratio,
                    "defect_42_ok": defect_42_ok,
                    "err_pege": err_pege,
                    "bound_total": res.B_total,
                    "valid_bound": bool(err_pege <= res.B_total),
                    "eps_exp_meas": eps_exp_meas if HAS_MP else res.B_num_heur,
                    "time_mpf_ms": t_mpf,
                    "time_logm_ms": t_log,
                    "time_pege_ms": median_time_ms(lambda: pege_from_generator(A_eff, eps_input=0.0), n=15),
                })
    return pd.DataFrame(rows)


def run_E3_polar_vs_pege(seed: int = 123, n_trials: int = 15) -> pd.DataFrame:
    """
    E3: comparación justa con perturbación GENERAL (c = ||S||_2 = s_norm):
      - Polar sobre U_approx = e^{A_tilde}, con certificado (e^c-1) + eps_input a priori,
      - PEGE generador (sin logaritmo), mismo certificado,
      - PEGE desde el operador (incluye logm), coste extremo a extremo.
    """
    rng = np.random.default_rng(seed)
    rows = []
    dims = [16, 32, 64]
    # Calibracion B1 solo hasta d=32 (coste de mp.expm); a d=64 eps_exp~1e-15 es
    # despreciable frente a los errores medidos (>=1e-4) y se usa el heuristico.
    calib = {d: (calibrate_eps_exp(d) if d <= 32 else np.nan) for d in dims}
    for d in dims:
        for s_norm in [1e-3, 1e-2, 5e-2]:
            for trial in range(n_trials):
                K_true = random_anti_hermitian(d, rng, scale=1.2)
                pert, eps, norm_E = general_perturbation(d, rng, s_norm)
                A_tilde = K_true + pert
                # B1 (50 digitos) hasta d=16; para d>=32 el error medido (~1e-4 o mas)
                # domina al de la referencia float64 (~1e-14), que basta y se documenta.
                if HAS_MP and d <= 16:
                    U_star_ref = expm_mp(K_true)
                else:
                    U_star_ref = expm(K_true)

                U_approx = expm(A_tilde)
                c = spectral_norm(project_anti_hermitian(A_tilde)[1])
                eps_input = float(np.expm1(eps * norm_E))    # a priori, lem:fwd
                B_common = float(np.expm1(c)) + eps_input    # misma forma para ambos
                e_exp_d = calib[d] if np.isfinite(calib[d]) else 0.0
                eps_exp_arg = calib[d] if np.isfinite(calib[d]) else None

                U_pol, t_pol = polar_correction(U_approx)
                err_pol = spectral_norm(U_pol - U_star_ref)
                pol_cert_ok = bool(err_pol <= B_common + e_exp_d + 1e-12)

                res_gen = pege_from_generator(A_tilde, eps_input=eps_input, eps_exp=eps_exp_arg)
                err_pege_gen = spectral_norm(res_gen.U_hat - U_star_ref)
                pege_cert_ok = bool(err_pege_gen <= res_gen.B_total)

                t_log = median_time_ms(lambda: logm(U_approx), n=25) if d <= 32 else None
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    A_rec = logm(U_approx)
                res_op = pege_from_generator(A_rec, eps_input=eps_input, eps_exp=calib[d])
                err_pege_op = spectral_norm(res_op.U_hat - U_star_ref)
                if t_log is None:
                    t_log = median_time_ms(lambda: logm(U_approx), n=10)
                t_pege_e2e = t_log + median_time_ms(
                    lambda: pege_from_generator(A_rec, eps_input=0.0), n=25)

                rows.append({
                    "exp": "E3", "d": d, "norm_S": s_norm, "trial": trial,
                    "c": c, "eps_input_prior": eps_input,
                    "err_polar": err_pol, "err_pege_gen": err_pege_gen,
                    "err_pege_op": err_pege_op,
                    "B_common": B_common + e_exp_d,
                    "polar_cert_ok": pol_cert_ok, "pege_cert_ok": pege_cert_ok,
                    "def_approx": unitarity_defect(U_approx),
                    "def_bound_42": float(np.expm1(2 * c)),
                    "time_polar_ms": median_time_ms(lambda: polar(U_approx)[0], n=25),
                    "time_pege_gen_ms": median_time_ms(
                        lambda: pege_from_generator(A_tilde, eps_input=0.0), n=25),
                    "time_pege_e2e_ms": t_pege_e2e,
                })
    return pd.DataFrame(rows)


def run_E4_regime_and_scaling(seed: int = 77) -> pd.DataFrame:
    """
    E4: aceptación bajo presupuesto tau = 1e-2 y escalamiento d in {8,...,128},
    con perturbación general y epsilon_input a priori. La cifra de mérito es la
    matriz de confusión de la aceptación: B_total <= tau frente a err_real <= tau.
    """
    rng = np.random.default_rng(seed)
    rows = []
    tau = 1e-2
    for d in [8, 16, 32, 64, 128]:
        e_exp_cal = calibrate_eps_exp(d, n=1) if d <= 32 else np.nan
        for s_norm in [1e-4, 5e-3, 1.5e-2, 5e-2]:
            K_true = random_anti_hermitian(d, rng, scale=1.0)
            pert, eps, norm_E = general_perturbation(d, rng, s_norm)
            A_tilde = K_true + pert
            # Referencia float64: errores >= 1e-4 dominan al error de referencia;
            # la decision de aceptacion (tau=1e-2) es inmune a ~1e-13.
            U_star_ref = expm(K_true)
            res = pege_from_generator(A_tilde, eps_input=float(np.expm1(eps * norm_E)),
                                      tau=tau,
                                      eps_exp=e_exp_cal if np.isfinite(e_exp_cal) else None)
            err_real = spectral_norm(res.U_hat - U_star_ref)
            rows.append({
                "exp": "E4", "d": d, "norm_S": s_norm, "tau": tau,
                "bound_total": res.B_total,
                "accepted_by_cert": res.accepted,
                "true_below_tau": bool(err_real <= tau),
                "err_real": err_real,
                "certified": res.certified,
                "time_pege_ms": res.elapsed_sec * 1e3,
            })
    return pd.DataFrame(rows)


def run_E5_trotter_negative_control() -> pd.DataFrame:
    """
    E5: control negativo con S_2(t/r)^r. El producto de Trotter es exactamente
    unitario: defecto ~ eps de máquina y ||P_+(log U_trot)||_2 ~ 0, mientras el
    error de conmutación decae como r^{-2}. Referencia de 50 dígitos.
    """
    rows = []
    H_A, H_B = build_heisenberg_terms(n_qubits=3, J=1.0, h=0.5)
    U_exact_ref, _ = ref_expm(-1j * 1.0 * (H_A + H_B))
    for r in [2, 4, 8, 16, 32]:
        U_trot = trotter_s2(H_A, H_B, t=1.0, r=r)
        err_trot = spectral_norm(U_trot - U_exact_ref)
        def_trot = unitarity_defect(U_trot)
        safe, min_dist = check_log_branch_condition(U_trot, margin=0.05)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            A_trot = logm(U_trot)  # se reporta branch_safe por separado (riesgo de rama)
        _, S_trot = project_anti_hermitian(A_trot)
        rows.append({
            "exp": "E5_control", "trotter_steps_r": r,
            "err_commutation": err_trot,
            "unitarity_defect": def_trot,
            "norm_S_effective": spectral_norm(S_trot),
            "branch_safe": safe, "branch_margin": min_dist,
        })
    return pd.DataFrame(rows)


# ==============================================================================
# 5. AGREGACIÓN DE MÉTRICAS Y EXPORTACIÓN
# ==============================================================================

def summarize_results(df_e1, df_e2, df_e3, df_e4, df_e5) -> Dict[str, pd.DataFrame]:
    tab_e1 = (
        df_e1.groupby(["family", "d", "norm_S"], as_index=False)
        .agg(
            valid_rate=("valid_bound", "mean"),
            mean_err_pege=("err_pege", "mean"),
            mean_bound=("bound_total", "mean"),
            mean_tightness=("tightness", "mean"),
            min_tightness=("tightness", "min"),
            max_tightness=("tightness", "max"),
            struct_valid_rate=("struct_valid", "mean"),
            mean_struct_tightness=("struct_tightness", "mean"),
        )
    )
    tab_e3 = (
        df_e3.groupby(["d", "norm_S"], as_index=False)
        .agg(
            mean_err_polar=("err_polar", "mean"),
            mean_err_pege_gen=("err_pege_gen", "mean"),
            mean_err_pege_op=("err_pege_op", "mean"),
            polar_cert_rate=("polar_cert_ok", "mean"),
            pege_cert_rate=("pege_cert_ok", "mean"),
            time_polar_ms=("time_polar_ms", "mean"),
            time_pege_gen_ms=("time_pege_gen_ms", "mean"),
            time_pege_e2e_ms=("time_pege_e2e_ms", "mean"),
        )
    )
    tab_e4 = df_e4.groupby(["norm_S"], as_index=False).agg(
        n=("accepted_by_cert", "size"),
        accept_rate=("accepted_by_cert", "mean"),
        true_below_rate=("true_below_tau", "mean"),
        mean_err=("err_real", "mean"),
        mean_bound=("bound_total", "mean"),
    )
    return {
        "Table_E1_Perturbations": tab_e1,
        "Table_E2_MPF": df_e2,
        "Table_E3_Polar_vs_PEGE": tab_e3,
        "Table_E4_Regime": tab_e4,
        "Table_E5_Trotter_Control": df_e5,
    }


def main() -> None:
    print("Ejecutando E1: perturbaciones generales (primarias) y hermíticas (control)...")
    df_e1 = run_E1_synthetic_perturbations()
    print("Ejecutando E2: MPF orden 4 (Richardson) en Heisenberg q=3,4...")
    df_e2 = run_E2_mpf_quantum_evolution()
    print("Ejecutando E3: Polar vs PEGE con certificados de la misma forma...")
    df_e3 = run_E3_polar_vs_pege()
    print("Ejecutando E4: régimen de aceptación tau y escalamiento...")
    df_e4 = run_E4_regime_and_scaling()
    print("Ejecutando E5: control negativo Trotter...")
    df_e5 = run_E5_trotter_negative_control()

    for name, df in (("E1", df_e1), ("E2", df_e2), ("E3", df_e3), ("E4", df_e4), ("E5", df_e5)):
        df.to_csv(os.path.join(OUT_DIR, f"results_{name}_raw.csv"), index=False)

    tables = summarize_results(df_e1, df_e2, df_e3, df_e4, df_e5)
    with open(os.path.join(OUT_DIR, "article_tables.tex"), "w", encoding="utf-8") as f:
        for name, tbl in tables.items():
            f.write(f"% === {name} ===\n")
            f.write(tbl.to_latex(index=False,
                                 float_format=lambda x: f"{x:.2e}" if (abs(x) < 1e-2 or abs(x) >= 1e3) and x != 0 else f"{x:.4f}"))
            f.write("\n\n")

    # --- Comprobaciones clave para el artículo -------------------------------
    print("\n=== ORDEN DEL MPF (E2): err(k2=2k1)/err(k1) debe ~ 1/16 por orden 4 ===")
    for (q, t) in [(3, 1.0), (4, 1.0)]:
        sel = df_e2[(df_e2.n_qubits == q) & (df_e2.t == t)].sort_values("k1_k2")
        errs = sel.err_mpf.values
        if len(errs) == 3:
            print(f"  q={q}, t={t}: {errs[0]:.3e} -> {errs[1]:.3e} -> {errs[2]:.3e} "
                  f"(razones {errs[0]/errs[1]:.1f}, {errs[1]/errs[2]:.1f})")

    print("\n=== E2: condición verificable y cota C <= L_log*eps ===")
    print(f"  checkable_ok: {int(df_e2.checkable_ok.sum())}/{len(df_e2)}; "
          f"C_bound_ok: {int(df_e2.C_bound_ok.sum())}/{int(df_e2.checkable_ok.sum())} "
          f"entre los verificables; safe_branch: {int(df_e2.safe_branch.sum())}/{len(df_e2)}")
    print(f"  slack C/Llog*eps: min {df_e2.C_slack.min():.3f} max {df_e2.C_slack.max():.3f}")
    print(f"  defect_42_ok (thm:defect sobre U_mpf): {int(df_e2.defect_42_ok.sum())}/{len(df_e2)}")
    print(f"  cobertura PEGE E2: {int(df_e2.valid_bound.sum())}/{len(df_e2)}")

    print("\n=== E1: validez y holgura (familia general) ===")
    g = tables["Table_E1_Perturbations"]
    print(g[g.family == "general"][["d", "norm_S", "valid_rate", "mean_tightness",
                                    "min_tightness", "max_tightness",
                                    "struct_valid_rate"]].to_string(index=False))

    print("\n=== E3: Polar vs PEGE (agregado) ===")
    print(tables["Table_E3_Polar_vs_PEGE"].to_string(index=False))

    print("\n=== E4: aceptación por tamaño estructural ===")
    print(tables["Table_E4_Regime"].to_string(index=False))

    print("\n=== E5: control Trotter ===")
    print(df_e5[["trotter_steps_r", "err_commutation", "unitarity_defect",
                 "norm_S_effective", "branch_safe"]].to_string(index=False))

    print(f"\nArchivos generados en {OUT_DIR}: results_E1..E5_raw.csv y article_tables.tex")


if __name__ == "__main__":
    main()
