# 5 — Machine learning

Outils numériques pour l’**apprentissage** appliqué à la finance : réseaux de neurones, régression et calcul multivarié (Jacobien, Hessien).

## Fichiers

| Script | Description |
|--------|-------------|
| `backpropagation_nn.py` | Petit réseau (sigmoïde) entraîné par rétropropagation pour approximer un payoff d’option call. |
| `optimization_regression.py` | Régression linéaire simple et multiple (alpha/beta marché, features sectorielles). |
| `multivariate_calculus.py` | Jacobien et Hessien par différences finies (syntaxe JavaScript / `math.js`). |

## Concepts clés

- **Backpropagation** : propagation du gradient à travers les couches pour minimiser l’erreur de prédiction.
- **Régression** : modéliser les rendements d’un actif en fonction de facteurs (marché, secteur).
- **Jacobien / Hessien** : sensibilité d’une sortie vectorielle ou courbure d’une perte scalaire (optimisation de second ordre).

## Lancer les scripts

```bash
python projects/03_neural_network_from_scratch/backpropagation_nn.py
python projects/03_neural_network_from_scratch/optimization_regression.py
# multivariate_calculus.py : exécuter dans un environnement Node/math.js
```

## Dépendances

- Python : `numpy`, `matplotlib`, `scikit-learn`
- `multivariate_calculus.py` : environnement JavaScript avec `math.js` (fichier hybride, non exécutable tel quel avec `python`)
