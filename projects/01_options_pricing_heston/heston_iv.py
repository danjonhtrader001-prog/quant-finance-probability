"""
3 — Volatilité implicite et modèle de Heston

- Simulation Monte Carlo du modèle de Heston (schéma Euler full truncation)
- Vérification de la condition de Feller (2 * kappa * theta >= xi^2)
- Extraction du smile / skew de volatilité implicite généré par Heston
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq



# Black–Scholes (pour inversion de vol implicite)


def bs_call(S, K, T, r, sigma):
    if T <= 0:
        return max(S - K, 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def implied_volatility(market_price, S, K, T, r, vol_low=1e-4, vol_high=3.0):
    """
    Inversion numérique de la vol implicite (méthode de Brent).
    """
    intrinsic = max(S - K * np.exp(-r * T), 0.0)
    if market_price <= intrinsic + 1e-12:
        return np.nan
    objective = lambda sig: bs_call(S, K, T, r, sig) - market_price
    try:
        return brentq(objective, vol_low, vol_high)
    except ValueError:
        return np.nan



# Modèle de Heston (Monte Carlo — schéma Full Truncation)


def check_feller(kappa, theta, xi):
    """Vérifie la condition de Feller : 2 * kappa * theta >= xi^2."""
    lhs = 2.0 * kappa * theta
    rhs = xi**2
    return lhs >= rhs, lhs, rhs


def simulate_heston(
    S0, v0, kappa, theta, xi, rho, r, T, n_steps, n_paths, seed=42
):
    """
    Schéma d'Euler avec troncature complète (Lord et al., 2010) pour Heston :
        dS = rS dt + sqrt(v+) S dW1
        dv = kappa(theta - v+) dt + xi sqrt(v+) dW2
        corr(dW1, dW2) = rho
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    S = np.zeros((n_paths, n_steps + 1))
    v = np.zeros((n_paths, n_steps + 1))
    S[:, 0] = S0
    v[:, 0] = max(v0, 0.0)

    sqrt_dt = np.sqrt(dt)
    sqrt_1_minus_rho2 = np.sqrt(1.0 - rho**2)

    for t in range(n_steps):
        Z1 = rng.standard_normal(n_paths)
        Z2 = rng.standard_normal(n_paths)
        W1 = Z1
        W2 = rho * Z1 + sqrt_1_minus_rho2 * Z2

        v_pos = np.maximum(v[:, t], 0.0)
        sqrt_v_pos = np.sqrt(v_pos)

        S[:, t + 1] = S[:, t] * np.exp(
            (r - 0.5 * v_pos) * dt + sqrt_v_pos * sqrt_dt * W1
        )
        v[:, t + 1] = (
            v[:, t]
            + kappa * (theta - v_pos) * dt
            + xi * sqrt_v_pos * sqrt_dt * W2
        )

    return S, np.maximum(v, 0.0)


def heston_call_mc(S_paths, K, r, T):
    """Retourne le prix actualisé et l'erreur type (ddof=1) d'un call européen."""
    ST = S_paths[:, -1]
    disc_payoffs = np.exp(-r * T) * np.maximum(ST - K, 0.0)
    price = np.mean(disc_payoffs)
    stderr = np.std(disc_payoffs, ddof=1) / np.sqrt(len(disc_payoffs))
    return price, stderr


def heston_smile(S_paths, strikes, S0, r, T):
    """Extrait les prix et le smile de volatilité implicite Heston sur une grille de strikes."""
    prices = np.zeros(len(strikes))
    stderrs = np.zeros(len(strikes))
    ivs = np.zeros(len(strikes))

    for i, K in enumerate(strikes):
        p, se = heston_call_mc(S_paths, K, r, T)
        prices[i] = p
        stderrs[i] = se
        ivs[i] = implied_volatility(p, S0, K, T, r)

    return prices, stderrs, ivs



# Démonstration


if __name__ == "__main__":
    S0, r, T = 100.0, 0.05, 1.0
    strikes = np.linspace(80, 120, 13)

    heston_params = dict(
        S0=S0, v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, r=r, T=T
    )

    # Vérification de Feller
    feller_ok, lhs, rhs = check_feller(
        heston_params["kappa"], heston_params["theta"], heston_params["xi"]
    )
    print("=== 3. VOL IMPLICITE & HESTON ===\n")
    print(
        f"Condition de Feller : 2κθ = {lhs:.4f} vs ξ² = {rhs:.4f} -> "
        f"{'SATISFAITE' if feller_ok else 'VIOLÉE (troncature complète utilisée)'}\n"
    )

    # Simulation principale (rho = -0.7 : skew typique des actions)
    S_h, v_h = simulate_heston(n_steps=100, n_paths=50_000, seed=42, **heston_params)
    prices_h, stderrs_h, ivs_h = heston_smile(S_h, strikes, S0, r, T)

    # Simulation comparative avec rho = 0 (smile symétrique)
    params_sym = dict(heston_params, rho=0.0)
    S_sym, _ = simulate_heston(n_steps=100, n_paths=50_000, seed=42, **params_sym)
    _, _, ivs_sym = heston_smile(S_sym, strikes, S0, r, T)

    # Comparaison ATM (K = 100)
    idx_atm = np.argmin(np.abs(strikes - S0))
    bs_atm = bs_call(S0, strikes[idx_atm], T, r, np.sqrt(heston_params["theta"]))

    print(
        f"Heston call ATM (K={strikes[idx_atm]:.0f}) : "
        f"{prices_h[idx_atm]:.4f} ± {1.96 * stderrs_h[idx_atm]:.4f}"
    )
    print(f"BS call ATM (σ=√θ={np.sqrt(heston_params['theta']):.2f})   : {bs_atm:.4f}")
    print(
        f"σ_imp Heston (ρ=-0.7) : min={np.nanmin(ivs_h):.3f} | max={np.nanmax(ivs_h):.3f}"
    )

    # Visualisations
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    t_axis = np.linspace(0, T, S_h.shape[1])

    # 1. Smile / Skew généré par Heston
    axes[0].plot(strikes, ivs_h, "o-", color="steelblue", label="Heston (ρ = -0.7, skew)")
    axes[0].plot(strikes, ivs_sym, "s--", color="darkorange", label="Heston (ρ = 0.0, symétrique)")
    axes[0].axhline(
        np.sqrt(heston_params["theta"]),
        color="crimson",
        ls=":",
        label=f"Vol BS constante √θ = {np.sqrt(heston_params['theta']):.2f}",
    )
    axes[0].set_xlabel("Strike K")
    axes[0].set_ylabel("σ implicite")
    axes[0].set_title(f"Smile de vol implicite Heston (T={T:.1f}a)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # 2. Trajectoires spot
    for i in range(min(25, S_h.shape[0])):
        axes[1].plot(t_axis, S_h[i], alpha=0.4, lw=0.8)
    axes[1].set_xlabel("Temps")
    axes[1].set_ylabel("Spot S(t)")
    axes[1].set_title("Trajectoires spot — Heston (ρ = -0.7)")

    # 3. Chemins de variance
    for i in range(min(15, v_h.shape[0])):
        axes[2].plot(t_axis, v_h[i], alpha=0.6, lw=0.9)
    axes[2].axhline(
        heston_params["theta"],
        color="crimson",
        ls="--",
        label=f"θ = {heston_params['theta']}",
    )
    axes[2].set_xlabel("Temps")
    axes[2].set_ylabel("Variance v(t)")
    axes[2].set_title("Chemins de variance — Heston")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
