"""
3 — Réseau de neurones from scratch (NumPy)

Approximation du payoff d'un call européen max(S - K, 0) :
- Architecture : 2 entrées (S, K normalisés) -> couche cachée (ReLU) -> sortie linéaire
- Rétropropagation entièrement vectorisée
- Vérification numérique du gradient (différences finies centrées)
- Séparation train / test (80% / 20%) et suivi de la MSE
"""

import numpy as np
import matplotlib.pyplot as plt



# Fonctions d'activation et perte


def relu(z):
    return np.maximum(0.0, z)


def relu_deriv(z):
    return (z > 0.0).astype(float)


def mse_loss(y_pred, y_true):
    """Erreur quadratique moyenne (divisée par 2 pour simplifier la dérivée)."""
    return 0.5 * np.mean((y_pred - y_true) ** 2)



# Forward & Backward pass vectorisés


def forward_pass(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1          # (N, hidden_dim)
    a1 = relu(z1)             # (N, hidden_dim)
    z2 = a1 @ W2 + b2         # (N, 1) — sortie linéaire pour la régression
    cache = (X, z1, a1, z2)
    return z2, cache


def backward_pass(y_true, W2, cache):
    X, z1, a1, z2 = cache
    N = X.shape[0]

    # Gradient de la perte par rapport à la sortie linéaire z2
    dL_dz2 = (z2 - y_true) / N         # (N, 1)

    # Gradients couche de sortie
    dW2 = a1.T @ dL_dz2                # (hidden_dim, 1)
    db2 = np.sum(dL_dz2, axis=0)       # (1,)

    # Rétropropagation dans la couche cachée
    dL_da1 = dL_dz2 @ W2.T             # (N, hidden_dim)
    dL_dz1 = dL_da1 * relu_deriv(z1)   # (N, hidden_dim)

    # Gradients couche cachée
    dW1 = X.T @ dL_dz1                 # (2, hidden_dim)
    db1 = np.sum(dL_dz1, axis=0)       # (hidden_dim,)

    return dW1, db1, dW2, db2



# Vérification numérique du gradient (Gradient Checking)

def gradient_check(X, y, W1, b1, W2, b2, eps=1e-6):
    """
    Compare les gradients analytiques (backprop) aux différences finies centrées :
        df/dtheta ≈ (f(theta + eps) - f(theta - eps)) / (2 * eps)
    """
    _, cache = forward_pass(X, W1, b1, W2, b2)
    dW1, db1, dW2, db2 = backward_pass(y, W2, cache)

    params = [("W1", W1, dW1), ("b1", b1, db1), ("W2", W2, dW2), ("b2", b2, db2)]
    max_rel_error = 0.0

    for name, param, grad_analytic in params:
        grad_numeric = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            original = param[idx]

            param[idx] = original + eps
            y_plus, _ = forward_pass(X, W1, b1, W2, b2)
            loss_plus = mse_loss(y_plus, y)

            param[idx] = original - eps
            y_minus, _ = forward_pass(X, W1, b1, W2, b2)
            loss_minus = mse_loss(y_minus, y)

            param[idx] = original
            grad_numeric[idx] = (loss_plus - loss_minus) / (2.0 * eps)
            it.iternext()

        denom = np.maximum(1e-8, np.abs(grad_analytic) + np.abs(grad_numeric))
        rel_error = np.max(np.abs(grad_analytic - grad_numeric) / denom)
        max_rel_error = max(max_rel_error, rel_error)
        print(f"  [GradCheck] {name} : erreur relative max = {rel_error:.2e}")

    return max_rel_error



# Données, entraînement et évaluation


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n_samples = 1000

    S = rng.uniform(50, 150, n_samples)
    K = rng.uniform(50, 150, n_samples)

    # Normalisation centrée-réduite approximative
    X = np.stack([(S - 100.0) / 50.0, (K - 100.0) / 50.0], axis=1)
    y = (np.maximum(S - K, 0.0) / 100.0).reshape(-1, 1)

    # Séparation Train / Test (80% / 20%)
    split = int(0.8 * n_samples)
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]
    S_test, K_test = S[split:], K[split:]

    # Initialisation de He (adaptée à ReLU)
    hidden_dim = 8
    W1 = rng.standard_normal((2, hidden_dim)) * np.sqrt(2.0 / 2.0)
    b1 = np.zeros(hidden_dim)
    W2 = rng.standard_normal((hidden_dim, 1)) * np.sqrt(2.0 / hidden_dim)
    b2 = np.zeros(1)

    print("=== 3. GRADIENT CHECKING (sur petit batch) ===")
    err = gradient_check(X_train[:20], y_train[:20], W1, b1, W2, b2)
    print(f"Résultat : {'OK' if err < 1e-5 else 'ATTENTION, vérifier les dérivées'}\n")

    # Entraînement (descente de gradient batch)
    learning_rate = 0.05
    epochs = 2000
    train_losses, test_losses = [], []

    for epoch in range(epochs):
        y_pred_train, cache = forward_pass(X_train, W1, b1, W2, b2)
        dW1, db1, dW2, db2 = backward_pass(y_train, W2, cache)

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

        train_loss = mse_loss(y_pred_train, y_train)
        y_pred_test, _ = forward_pass(X_test, W1, b1, W2, b2)
        test_loss = mse_loss(y_pred_test, y_test)

        train_losses.append(train_loss)
        test_losses.append(test_loss)

        if (epoch + 1) % 400 == 0:
            print(
                f"Epoch {epoch+1:4d} | Train MSE: {train_loss:.6f} | Test MSE: {test_loss:.6f}"
            )

    # Évaluation sur des données jamais vues (Test set)
    print("\n=== TEST (données hors échantillon) ===")
    y_pred_test, _ = forward_pass(X_test, W1, b1, W2, b2)
    preds_eur = y_pred_test[:, 0] * 100.0
    true_eur = y_test[:, 0] * 100.0
    for i in range(8):
        print(
            f"S={S_test[i]:5.1f}, K={K_test[i]:5.1f} | "
            f"Prédit: {preds_eur[i]:6.2f} | Réel: {true_eur[i]:6.2f}"
        )

    # Visualisations
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].semilogy(train_losses, label="Train loss")
    axes[0].semilogy(test_losses, "--", label="Test loss")
    axes[0].set_title("Courbes de perte (échelle log)")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("MSE / 2")
    axes[0].legend()
    axes[0].grid(True, which="both", alpha=0.3)

    axes[1].scatter(true_eur, preds_eur, alpha=0.5, s=15, color="steelblue")
    lim = [0, max(true_eur.max(), preds_eur.max())]
    axes[1].plot(lim, lim, "r--", label="Prédiction parfaite (y = x)")
    axes[1].set_title("Payoff prédit vs réel (Test set)")
    axes[1].set_xlabel("Payoff réel")
    axes[1].set_ylabel("Payoff prédit")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
