"""
Régression linéaire simple et multiple (OLS from scratch en NumPy)

- Modélisation des rendements d'une action face au marché et au secteur
- Résolution par les équations normales : beta = (X^T X)^{-1} X^T y
- Évaluation statistique : R², RMSE et écarts-types des estimateurs
"""

import numpy as np
import matplotlib.pyplot as plt


def fit_ols(X, y):
    """
    Estime les paramètres OLS avec intercept :
        beta_hat = argmin ||y - X_design @ beta||^2
    Retourne beta_hat, les écarts-types, le R² et la RMSE.
    """
    n = X.shape[0]
    X_design = np.column_stack([np.ones(n), X])
    k = X_design.shape[1]

    # Résolution numériquement stable (équivalent à (X'X)^-1 X'y)
    beta_hat, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
    y_pred = X_design @ beta_hat
    residuals = y - y_pred

    # Métriques de qualité d'ajustement
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    rmse = np.sqrt(ss_res / n)

    # Variance estimée des résidus et écarts-types des coefficients
    sigma2_hat = ss_res / (n - k)
    cov_beta = sigma2_hat * np.linalg.inv(X_design.T @ X_design)
    std_errors = np.sqrt(np.diag(cov_beta))

    return beta_hat, std_errors, r2, rmse, y_pred


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 100

    # --- 1. Régression linéaire simple (CAPM / modèle de marché) ---
    market_returns = rng.normal(0.08, 0.15, n)
    stock_returns = 0.02 + 1.2 * market_returns + rng.normal(0, 0.05, n)

    beta_s, se_s, r2_s, rmse_s, y_pred_s = fit_ols(market_returns.reshape(-1, 1), stock_returns)
    print("=== RÉGRESSION LINÉAIRE SIMPLE (Action ~ Marché) ===")
    print(f"Alpha = {beta_s[0]:.4f} (SE = {se_s[0]:.4f}) | Vrai = 0.02")
    print(f"Beta  = {beta_s[1]:.4f} (SE = {se_s[1]:.4f}) | Vrai = 1.20")
    print(f"R²    = {r2_s:.4f} | RMSE = {rmse_s:.4f}\n")

    # --- 2. Régression linéaire multiple (Marché + Secteur) ---
    sector_returns = rng.normal(0.07, 0.09, n)
    stock_returns_ml = (
        0.01 + 0.9 * market_returns + 0.4 * sector_returns + rng.normal(0, 0.04, n)
    )
    X_multi = np.column_stack([market_returns, sector_returns])

    beta_m, se_m, r2_m, rmse_m, _ = fit_ols(X_multi, stock_returns_ml)
    print("=== RÉGRESSION LINÉAIRE MULTIPLE (Action ~ Marché + Secteur) ===")
    print(f"Alpha         = {beta_m[0]:.4f} (SE = {se_m[0]:.4f}) | Vrai = 0.01")
    print(f"Beta (marché) = {beta_m[1]:.4f} (SE = {se_m[1]:.4f}) | Vrai = 0.90")
    print(f"Beta (secteur)= {beta_m[2]:.4f} (SE = {se_m[2]:.4f}) | Vrai = 0.40")
    print(f"R²            = {r2_m:.4f} | RMSE = {rmse_m:.4f}")

    # Visualisations
    fig = plt.figure(figsize=(13, 5))

    # Régression simple
    ax1 = fig.add_subplot(121)
    order = np.argsort(market_returns)
    ax1.scatter(market_returns, stock_returns, color="steelblue", alpha=0.6, label="Données")
    ax1.plot(
        market_returns[order],
        y_pred_s[order],
        color="crimson",
        lw=2,
        label=f"OLS (β={beta_s[1]:.2f}, R²={r2_s:.2f})",
    )
    ax1.set_xlabel("Rendements marché")
    ax1.set_ylabel("Rendements action")
    ax1.set_title("Régression simple (CAPM)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plan de régression 3D
    ax2 = fig.add_subplot(122, projection="3d")
    ax2.scatter(market_returns, sector_returns, stock_returns_ml, c="steelblue", alpha=0.6)
    xx, yy = np.meshgrid(
        np.linspace(market_returns.min(), market_returns.max(), 10),
        np.linspace(sector_returns.min(), sector_returns.max(), 10),
    )
    zz = beta_m[0] + beta_m[1] * xx + beta_m[2] * yy
    ax2.plot_surface(xx, yy, zz, color="crimson", alpha=0.35)
    ax2.set_xlabel("Marché")
    ax2.set_ylabel("Secteur")
    ax2.set_zlabel("Action")
    ax2.set_title(f"Régression multiple (R²={r2_m:.2f})")

    plt.tight_layout()
    plt.show()

