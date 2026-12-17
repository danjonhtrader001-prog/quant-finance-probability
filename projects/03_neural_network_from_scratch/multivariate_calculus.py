
"""
Calcul différentiel multivarié (NumPy)

- Jacobienne par différences finies centrées
- Hessienne par différences finies centrées
- Applications en finance quantitative :
  1. Sensibilité factorielle d'un portefeuille (Jacobienne)
  2. Courbure de la variance de portefeuille : H(w) = 2 * Sigma (Hessienne)
  3. Sensibilité et courbure d'un modèle d'impact de marché
"""

import numpy as np


def jacobian(f, x, h=1e-5):
    """
    Calcule la matrice Jacobienne J de f : R^n -> R^m au point x
    par différences finies centrées.
    """
    x = np.asarray(x, dtype=float)
    f0 = np.atleast_1d(np.asarray(f(x), dtype=float))
    n = x.size
    m = f0.size
    J = np.zeros((m, n))

    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        f_plus = np.atleast_1d(np.asarray(f(x + e), dtype=float))
        f_minus = np.atleast_1d(np.asarray(f(x - e), dtype=float))
        J[:, j] = (f_plus - f_minus) / (2.0 * h)

    return J


def hessian(f, x, h=1e-5):
    """
    Calcule la matrice Hessienne H de f : R^n -> R au point x
    par différences finies centrées.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    H = np.zeros((n, n))

    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h
        for j in range(i, n):
            ej = np.zeros(n)
            ej[j] = h
            f_pp = float(f(x + ei + ej))
            f_pm = float(f(x + ei - ej))
            f_mp = float(f(x - ei + ej))
            f_mm = float(f(x - ei - ej))
            val = (f_pp - f_pm - f_mp + f_mm) / (4.0 * h * h)
            H[i, j] = val
            H[j, i] = val  # symétrie de Schwarz

    return H


if __name__ == "__main__":
    print("=== CALCUL DIFFÉRENTIEL MULTIVARIÉ (NUMPY) ===\n")

    # 1. Sensibilité factorielle d'un portefeuille
    def factor_model(weights):
        market, vol = 1.5, 0.7
        w1, w2 = weights
        return np.array([2.0 * w1 * market + 3.0 * w2 * vol + 0.5 * w1 * w2 * market * vol])

    w = np.array([0.8, 0.6])
    J_factor = jacobian(factor_model, w)
    print("1. Jacobienne du modèle factoriel en w = [0.8, 0.6] :")
    print(J_factor, "\n")

    # 2. Variance de portefeuille : f(w) = w^T Sigma w -> H(w) = 2 * Sigma
    Sigma = np.array([[0.01, 0.002], [0.002, 0.02]])

    def portfolio_variance(weights):
        return weights.T @ Sigma @ weights

    w_port = np.array([0.7, 0.3])
    H_var = hessian(portfolio_variance, w_port)
    print("2. Hessienne de la variance de portefeuille :")
    print(H_var)
    print("   Référence théorique (2 * Sigma) :")
    print(2.0 * Sigma)
    print(f"   Erreur max : {np.max(np.abs(H_var - 2.0 * Sigma)):.2e}\n")

    # 3. Impact de marché : I(Q, sigma) = k * Q^alpha * sigma^beta
    def market_impact(x):
        k, alpha, beta = 0.1, 0.7, 0.5
        Q, sigma = x
        return k * (Q**alpha) * (sigma**beta)

    x_imp = np.array([1e5, 0.02])
    print("3. Impact de marché en [Q=1e5, sigma=0.02] :")
    print("   Gradient (Jacobienne) :", jacobian(market_impact, x_imp))
    print("   Hessienne :\n", hessian(market_impact, x_imp))
