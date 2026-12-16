# Verificación de la cota computable delta_hat_m(rho) = c_m rho^{2m+1} e^rho
# contra delta_m(rho) muestreado, y de la identidad e^z - r_m(z) ~ c_m z^{2m+1}.
# Entorno: NumPy 2.1.3, semilla no aplicable (determinista), precisión doble.
import numpy as np
from math import factorial

def pade_coeffs(m):
    return [factorial(2*m - k)*factorial(m)/(factorial(2*m)*factorial(m-k)*factorial(k))
            for k in range(m+1)]

def rm_scalar(z, c):
    p = sum(ck*z**k for k, ck in enumerate(c))
    q = sum(ck*(-z)**k for k, ck in enumerate(c))
    return p/q

print("Identidad de error de Pade: e^z - r_m(z) = c_m z^{2m+1} + O(z^{2m+2}),")
print("c_m = (m!)^2 / ((2m)! (2m+1)!)")
for m in (3, 5, 7, 13):
    c = pade_coeffs(m)
    cm = factorial(m)**2/(factorial(2*m)*factorial(2*m+1))
    z = 1e-3
    ratio = (np.exp(1j*z) - rm_scalar(1j*z, c))/(cm*(1j*z)**(2*m+1))
    print(f"  m={m:2d}: |ratio| en z=1e-3 -> {abs(ratio):.6f} (debe tender a 1)")

print("\nCota delta_m(rho) <= c_m rho^{2m+1} e^rho (muestreo de 200001 puntos):")
all_ok = True
for m in (3, 5, 7, 13):
    c = pade_coeffs(m)
    cm = factorial(m)**2/(factorial(2*m)*factorial(2*m+1))
    for rho in (0.25, 0.5, 1.0, 2.0):
        ys = np.linspace(0.0, rho, 200001)
        vec_rm = np.array([rm_scalar(1j*y, c) for y in ys])
        delta = np.max(np.abs(vec_rm - np.exp(1j*ys)))
        bound = cm*rho**(2*m+1)*np.exp(rho)
        ok = delta <= bound
        all_ok &= ok
        print(f"  m={m:2d} rho={rho:4}: delta={delta:.3e}  bound={bound:.3e}  "
              f"ratio={delta/bound:6.3f}  cumple={ok}")
print("TODAS CUMPLEN:", all_ok)
