# 7 — Options pricing

Projet dédié au pricing d’options, aux méthodes Monte Carlo et au modèle de volatilité stochastique de Heston.

Module dédié au **pricing d’options** : formules fermées, arbres, Monte Carlo et modèles stochastiques de volatilité.

## Fichiers

| Fichier | Contenu |
|---------|---------|
| `fundamentals.py` | Black–Scholes analytique, arbre binomial (CRR), parité put–call |
| `monte_carlo.py` | Monte Carlo : européenne, asiatique, put américain (LSM) |
| `heston_iv.py` | Surface de volatilité implicite, simulation du modèle de Heston |

## Exécution

Depuis la racine du projet :

```bash
pip install numpy matplotlib scipy
python projects/01_options_pricing_heston/fundamentals.py
python projects/01_options_pricing_heston/monte_carlo.py
python projects/01_options_pricing_heston/heston_iv.py
```

## Dépendances

`numpy`, `matplotlib`, `scipy`

Ce projet se trouve dans `projects/01_options_pricing_heston/`.
