"""
2 — Simulations Monte Carlo pour options

- Européenne : payoff terminal max(S_T - K, 0) + variables antithétiques
- Asiatique  : payoff sur la moyenne arithmétique ou géométrique (t > 0)
- Américaine : algorithme de Longstaff–Schwartz (LSM) sur base de Laguerre
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm


def simulate_gbm_paths(S0, r, sigma, T, n_steps, n_paths, seed=42, antithetic=True):
    """
    Simule des trajectoires GBM risque-neutre.
    Si antithetic=True, génère n_paths/2 tirages Z et leurs opposés -Z
    pour réduire la variance des estimateurs.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps

    if antithetic:
        half = n_paths // 2
        Z_half = rng.standard_normal((half, n_steps))
        Z = np.vstack([Z_half, -Z_half])
        if n_paths % 2 == 1:
            Z = np.vstack([Z, rng.standard_normal((1, n_steps))])
    else:
        Z = rng.standard_normal((n_paths, n_steps))

    log_S = np.zeros((Z.shape[0], n_steps + 1))
    log_S[:, 0] = np.log(S0)
    drift = (r - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt) * Z
    log_S[:, 1:] = log_S[:, 0:1] + np.cumsum(drift + diffusion, axis=1)
    return np.exp(log_S)


def mc_european_call(paths, K, r, T):
    """Monte Carlo standard : espérance et erreur type actualisées."""
    ST = paths[:, -1]
    disc_payoffs = np.exp(-r * T) * np.maximum(ST - K, 0.0)
    price = np.mean(disc_payoffs)
    stderr = np.std(disc_payoffs, ddof=1) / np.sqrt(len(disc_payoffs))
    return price, stderr


def mc_asian_call(paths, K, r, T, average="arithmetic", include_s0=False):
    """
    Option asiatique : payoff sur la moyenne des prix.
    Par convention standard, on exclut souvent t=0 (include_s0=False).
    """
    obs = paths if include_s0 else paths[:, 1:]
    if average == "arithmetic":
        avg = np.mean(obs, axis=1)
    elif average == "geometric":
        avg = np.exp(np.mean(np.log(obs), axis=1))
    else:
        raise ValueError("average doit valoir 'arithmetic' ou 'geometric'.")

    disc_payoffs = np.exp(-r * T) * np.maximum(avg - K, 0.0)
    price = np.mean(disc_payoffs)
    stderr = np.std(disc_payoffs, ddof=1) / np.sqrt(len(disc_payoffs))
    return price, stderr


def laguerre_basis(x):
    """Trois premiers polynômes de Laguerre (L0, L1, L2) pour x normalisé (S / K)."""
    L0 = np.ones_like(x)
    L1 = 1.0 - x
    L2 = 0.5 * (x**2 - 4.0 * x + 2.0)
    return np.column_stack([L0, L1, L2])


def mc_american_put_lsm(paths, K, r, T):
    """
    Longstaff–Schwartz (LSM) pour put américain sur base de Laguerre.
    """
    n_paths, n_nodes = paths.shape
    dt = T / (n_nodes - 1)
    discount = np.exp(-r * dt)

    intrinsic = np.maximum(K - paths, 0.0)
    cashflows = intrinsic[:, -1].copy()

    for t in range(n_nodes - 2, 0, -1):
        # Actualisation de TOUS les cashflows (ITM et OTM)
        cashflows *= discount

        itm = intrinsic[:, t] > 0
        if np.sum(itm) < 10:
            continue

        X = paths[itm, t] / K
        Y = cashflows[itm]

        A = laguerre_basis(X)
        coeffs, _, _, _ = np.linalg.lstsq(A, Y, rcond=None)
        continuation = A @ coeffs

        exercise_now = intrinsic[itm, t] > continuation
        idx_itm = np.where(itm)[0]
        cashflows[idx_itm[exercise_now]] = intrinsic[idx_itm[exercise_now], t]

    disc_cashflows = cashflows * discount
    price = np.mean(disc_cashflows)
    stderr = np.std(disc_cashflows, ddof=1) / np.sqrt(n_paths)
    return price, stderr


def black_scholes_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def black_scholes_put(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


if __name__ == "__main__":
    S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
    n_steps, n_paths = 50, 50_000

    # Comparaison standard vs antithétique sur le call européen
    paths_std = simulate_gbm_paths(S0, r, sigma, T, n_steps, n_paths, antithetic=False)
    paths_anti = simulate_gbm_paths(S0, r, sigma, T, n_steps, n_paths, antithetic=True)

    euro_std, se_std = mc_european_call(paths_std, K, r, T)
    euro_price, euro_se = mc_european_call(paths_anti, K, r, T)
    asian_price, asian_se = mc_asian_call(paths_anti, K, r, T)
    amer_price, amer_se = mc_american_put_lsm(paths_anti, K, r, T)

    bs_call_ref = black_scholes_call(S0, K, T, r, sigma)
    bs_put_ref = black_scholes_put(S0, K, T, r, sigma)

    print("=== 2. MONTE CARLO — OPTIONS ===\n")
    print(f"Paramètres : S0={S0}, K={K}, T={T}, r={r}, sigma={sigma}")
    print(f"Trajectoires : {n_paths:,} | Pas : {n_steps}\n")
    print(f"Call européen (MC std)   : {euro_std:.4f} ± {1.96*se_std:.4f}")
    print(f"Call européen (MC anti)  : {euro_price:.4f} ± {1.96*euro_se:.4f}")
    print(f"Référence BS call        : {bs_call_ref:.4f}")
    print(f"Ratio variance std/anti  : {(se_std / euro_se)**2:.2f}x\n")
    print(f"Call asiatique (arith.)  : {asian_price:.4f} ± {1.96*asian_se:.4f}")
    print(f"Put américain (LSM)      : {amer_price:.4f} ± {1.96*amer_se:.4f}")
    print(f"Référence BS put (eur.)  : {bs_put_ref:.4f}")

    # Visualisations
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # 1. Trajectoires
    t_grid = np.linspace(0, T, n_steps + 1)
    for i in range(min(30, n_paths)):
        axes[0].plot(t_grid, paths_anti[i], alpha=0.4, lw=0.8)
    axes[0].axhline(K, color="crimson", ls="--", label=f"Strike K={K}")
    axes[0].set_title("Trajectoires GBM simulées")
    axes[0].set_xlabel("Temps")
    axes[0].set_ylabel("Spot")
    axes[0].legend()

    # 2. Comparaison des prix
    labels = ["Call eur.\n(MC)", "Call asiat.\n(MC)", "Put amér.\n(LSM)", "Put eur.\n(BS)"]
    prices = [euro_price, asian_price, amer_price, bs_put_ref]
    colors = ["steelblue", "darkorange", "seagreen", "crimson"]
    axes[1].bar(labels, prices, color=colors, alpha=0.85)
    axes[1].set_ylabel("Prix de l'option")
    axes[1].set_title("Comparaison des estimateurs")

    # 3. Convergence log-log en O(1/sqrt(N))
    ns = np.array([500, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000])
    errors = []
    for n in ns:
        p = simulate_gbm_paths(S0, r, sigma, T, n_steps, n, seed=123, antithetic=True)
        price_n, _ = mc_european_call(p, K, r, T)
        errors.append(abs(price_n - bs_call_ref))

    axes[2].loglog(ns, errors, "o-", label="Erreur absolue |MC - BS|")
    ref_line = errors[0] * (ns / ns[0]) ** (-0.5)
    axes[2].loglog(ns, ref_line, "--", color="crimson", label=r"Pente théorique $N^{-1/2}$")
    axes[2].set_title("Convergence Monte Carlo (log-log)")
    axes[2].set_xlabel("Nombre de trajectoires N")
    axes[2].set_ylabel("Erreur absolue")
    axes[2].legend()
    axes[2].grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.show()
