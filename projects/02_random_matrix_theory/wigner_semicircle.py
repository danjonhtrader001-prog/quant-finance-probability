"""
2 — Théorie des Matrices Aléatoires (RMT) en Finance

1. Loi du demi-cercle de Wigner (ensemble GOE corrigé de la variance)
2. Loi de Marčenko–Pastur : séparation signal / bruit dans une matrice
   de corrélation financière empirique.
"""

import numpy as np
import matplotlib.pyplot as plt


def simulate_goe_eigenvalues(N, rng):
    """
    Génère les valeurs propres normalisées d'une matrice GOE (N x N).
    Après symétrisation (A + A^T) / sqrt(2), les entrées hors diagonale
    suivent N(0, 1) et les diagonales N(0, 2).
    En divisant par 2 * sqrt(N), le spectre converge vers le demi-cercle sur [-1, 1].
    """
    A = rng.standard_normal((N, N))
    M = (A + A.T) / np.sqrt(2.0)
    eigvals = np.linalg.eigvalsh(M)
    return eigvals / (2.0 * np.sqrt(N))


def marcenko_pastur_pdf(x, q, sigma=1.0):
    """
    Densité théorique de Marčenko–Pastur pour q = N / T (0 < q <= 1).
    Support : [lambda_min, lambda_max].
    """
    lam_min = sigma**2 * (1.0 - np.sqrt(q)) ** 2
    lam_max = sigma**2 * (1.0 + np.sqrt(q)) ** 2
    pdf = np.zeros_like(x, dtype=float)
    mask = (x >= lam_min) & (x <= lam_max)
    pdf[mask] = (
        np.sqrt((lam_max - x[mask]) * (x[mask] - lam_min))
        / (2.0 * np.pi * sigma**2 * q * x[mask])
    )
    return pdf, lam_min, lam_max


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # --- 1. Loi du demi-cercle de Wigner (GOE) ---
    N_wigner = 800
    eig_wigner = simulate_goe_eigenvalues(N_wigner, rng)

    x_w = np.linspace(-1.0, 1.0, 500)
    wigner_pdf = (2.0 / np.pi) * np.sqrt(np.maximum(0.0, 1.0 - x_w**2))

    # --- 2. Loi de Marčenko–Pastur (matrice de corrélation de bruit pur) ---
    N_assets, T_obs = 200, 600
    q = N_assets / T_obs
    returns_noise = rng.standard_normal((T_obs, N_assets))
    corr_noise = np.corrcoef(returns_noise, rowvar=False)
    eig_mp = np.linalg.eigvalsh(corr_noise)

    x_mp = np.linspace(0.01, (1.0 + np.sqrt(q)) ** 2 * 1.15, 500)
    mp_pdf, lam_min, lam_max = marcenko_pastur_pdf(x_mp, q)

    print("=== THÉORIE DES MATRICES ALÉATOIRES ===")
    print(f"Wigner (N={N_wigner}) : min={eig_wigner.min():.3f}, max={eig_wigner.max():.3f} (théorie: [-1, 1])")
    print(
        f"Marčenko–Pastur (N={N_assets}, T={T_obs}, q={q:.2f}) : "
        f"bornes théoriques [{lam_min:.3f}, {lam_max:.3f}] | "
        f"empiriques [{eig_mp.min():.3f}, {eig_mp.max():.3f}]"
    )

    # Visualisations
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    axes[0].hist(
        eig_wigner, bins=60, density=True,
        color="orchid", edgecolor="k", alpha=0.7, label="Valeurs propres GOE"
    )
    axes[0].plot(x_w, wigner_pdf, color="navy", lw=2.5, label="Densité de Wigner")
    axes[0].set_title(f"Loi du demi-cercle de Wigner (N={N_wigner})")
    axes[0].set_xlabel("λ normalisée")
    axes[0].set_ylabel("Densité")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(
        eig_mp, bins=50, density=True,
        color="steelblue", edgecolor="k", alpha=0.7, label="Corrélation empirique (bruit)"
    )
    axes[1].plot(x_mp, mp_pdf, color="crimson", lw=2.5, label="Densité de Marčenko–Pastur")
    axes[1].axvline(lam_max, color="black", ls="--", lw=1.2, label=f"λ+ = {lam_max:.2f}")
    axes[1].set_title(f"Marčenko–Pastur (N={N_assets}, T={T_obs}, q={q:.2f})")
    axes[1].set_xlabel("Valeur propre λ")
    axes[1].set_ylabel("Densité")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

