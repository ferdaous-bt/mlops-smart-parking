# Réflexion sur les essais · Smart Parking

[Retour au projet](../README.md) · [Notebook](../notebooks/parking_model.ipynb) · [Pull request du modèle](https://github.com/ferdaous-bt/mlops-smart-parking/pull/1)

## 1. Quel modèle donne les meilleurs résultats et comment le prouver ?

Nous retenons le **Random Forest** parmi les deux modèles évalués. Nous avons comparé leurs prédictions aux mêmes 5 842 observations de validation, du 21 novembre au 4 décembre 2016. Les deux essais utilisent les mêmes six variables et un prétraitement ajusté uniquement sur l'entraînement.

| Essai | Version du code | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| 1 · Régression linéaire | [`41a6497`](https://github.com/ferdaous-bt/mlops-smart-parking/commit/41a6497e474d9e3d5b94d37a05af7e80b33c371e) | 203,56 | 330,71 | 0,8111 |
| 2 · Random Forest | [`4315522`](https://github.com/ferdaous-bt/mlops-smart-parking/commit/431552295f9c993d86e477a150623b32c32c8edc) | 95,72 | 165,66 | 0,9526 |

Pour un conducteur, l'erreur en nombre de places est plus facile à interpréter qu'un score sans unité. C'est pourquoi nous privilégions la MAE. Sur la validation, le Random Forest réduit cette erreur de **107,84 places**, soit environ **53 %**. Sa RMSE plus faible indique aussi une amélioration lorsque l'on donne davantage de poids aux grandes erreurs.

Nous avons ensuite évalué le modèle retenu sur les **7 040 observations de test**. Sa MAE atteint **113,84 places**, sa RMSE **204,52 places** et son R² **0,9266**. Le R² ne représente pas un pourcentage de prédictions exactes.

### Que cache la moyenne ?

Les capacités varient beaucoup. Nous avons donc rapporté la MAE de deux identifiants à leur capacité sur le test.

| Identifiant | Capacité | MAE en places | MAE / capacité |
|---|---:|---:|---:|
| `Others-CCCPS133` | 4 675 | 514,34 | 11,00 % |
| `BHMEURBRD02` | 220 | 12,17 | 5,53 % |

L'erreur du premier représente environ deux fois celle du second une fois la capacité prise en compte. La moyenne globale ne suffit donc pas pour juger la qualité du service à chaque emplacement. L'écart entre validation et test, à lui seul, ne suffit pas non plus à établir un surapprentissage.

## 2. Peut-on retrouver exactement le premier essai ?

**Nous pouvons retrouver le code, les données et les sorties enregistrées.** Le commit `41a6497` contient le premier notebook avec la régression linéaire. Le commit `4315522` ajoute le Random Forest, la comparaison et l'analyse des erreurs.

Pour consulter les deux versions depuis la racine du projet, nous utilisons l'historique et le résumé des modifications.

```bash
git log --oneline -- notebooks/parking_model.ipynb
git diff --stat 41a6497 4315522 -- notebooks/parking_model.ipynb
```

Pour ouvrir le premier essai dans un dossier séparé sans modifier le notebook courant, choisir un chemin encore inutilisé.

```bash
git worktree add --detach ../parking-essai-1 41a6497
```

Le notebook du premier essai est alors disponible dans `../parking-essai-1/notebooks/parking_model.ipynb`. Il contient également les résultats de validation sauvegardés. Pour recréer le modèle en mémoire, il faut relancer ses cellules.

**Le fichier du modèle entraîné pose une autre question.** Nous avons sauvegardé le pipeline du Random Forest en local. Le fichier `.joblib` est exclu par `.gitignore`, et la régression linéaire du premier essai n'a pas été exportée séparément. Git seul ne peut donc pas restituer son objet entraîné d'origine. Un suivi avec MLflow permettrait d'associer à chaque essai ses paramètres, ses métriques et son modèle.

## 3. Une autre personne peut-elle reproduire notre travail ?

Oui, elle peut récupérer la même version du code et du CSV, puis relancer l'entraînement. Pour tester la version exacte du deuxième essai dans un nouveau dossier, elle peut exécuter les commandes suivantes depuis un dossier parent.

```bash
git clone --branch develop https://github.com/ferdaous-bt/mlops-smart-parking.git parking-reproduction
cd parking-reproduction
git switch --detach 4315522
```

Elle peut ensuite suivre la procédure du [README](../README.md) à partir de l'installation de Python. Le découpage suit des dates fixes. Le Random Forest utilise 100 arbres et `random_state=42`.

Trois contrôles permettent de repérer rapidement une différence de reproduction.

1. Après nettoyage, il reste **35 116 lignes**, réparties en 22 234 pour l'entraînement, 5 842 pour la validation et 7 040 pour le test.
2. Les scores arrondis doivent être proches de ceux du tableau. Un résultat différent doit conduire à vérifier les données, la version du code et les bibliothèques.
3. Après rechargement du pipeline, les cinq premières prédictions de validation doivent correspondre à celles du Random Forest avant sauvegarde, à l'arrondi numérique près.

Le clonage ne fournit ni l'environnement Python ni les fichiers du modèle. Même avec les mêmes versions de bibliothèques et une graine fixe, de petits écarts numériques restent possibles d'une machine à l'autre.
