# Projet Smart Parking · Du choix du modèle à la prédiction

[Retour au projet](../README.md) · [Notebook](../notebooks/parking_model.ipynb) · [Pull request du modèle](https://github.com/ferdaous-bt/mlops-smart-parking/pull/1)

## Premiers essais dans le notebook

### 1. Quel modèle donne les meilleurs résultats et comment le prouver ?

Nous retenons le **Random Forest** parmi les deux modèles évalués. Nous avons comparé leurs prédictions aux mêmes 5 842 observations de validation, du 21 novembre au 4 décembre 2016. Les deux essais utilisent les mêmes six variables et un prétraitement ajusté uniquement sur l'entraînement.

| Essai | Version du code | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| 1 · Régression linéaire | [`41a6497`](https://github.com/ferdaous-bt/mlops-smart-parking/commit/41a6497e474d9e3d5b94d37a05af7e80b33c371e) | 203,56 | 330,71 | 0,8111 |
| 2 · Random Forest | [`4315522`](https://github.com/ferdaous-bt/mlops-smart-parking/commit/431552295f9c993d86e477a150623b32c32c8edc) | 95,72 | 165,66 | 0,9526 |

Pour un conducteur, l'erreur en nombre de places est plus facile à interpréter qu'un score sans unité. C'est pourquoi nous privilégions la MAE. Sur la validation, le Random Forest réduit cette erreur de **107,84 places**, soit environ **53 %**. Sa RMSE plus faible indique aussi une amélioration lorsque l'on donne davantage de poids aux grandes erreurs.

Nous avons ensuite évalué le modèle retenu sur les **7 040 observations de test**. Sa MAE atteint **113,84 places**, sa RMSE **204,52 places** et son R² **0,9266**. Le R² ne représente pas un pourcentage de prédictions exactes.

#### Que cache la moyenne ?

Les capacités varient beaucoup. Nous avons donc rapporté la MAE de deux identifiants à leur capacité sur le test.

| Identifiant | Capacité | MAE en places | MAE / capacité |
|---|---:|---:|---:|
| `Others-CCCPS133` | 4 675 | 514,34 | 11,00 % |
| `BHMEURBRD02` | 220 | 12,17 | 5,53 % |

L'erreur du premier représente environ deux fois celle du second une fois la capacité prise en compte. La moyenne globale ne suffit donc pas pour juger la qualité du service à chaque emplacement. L'écart entre validation et test, à lui seul, ne suffit pas non plus à établir un surapprentissage.

### 2. Peut-on retrouver exactement le premier essai ?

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

### 3. Une autre personne peut-elle reproduire notre travail ?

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

## Suivi des essais avec MLflow

### 1. Quel modèle retenir et comment le prouver ?

Nous retenons **le Random Forest de l’essai 2**. Sur les 5 842 observations de validation, il se trompe en moyenne de **95,72 places**, soit **7,50 places de moins** que la forêt limitée à une profondeur de 10. Les deux forêts utilisent 100 arbres et la même graine aléatoire (`random_state=42`).

Nous avons choisi la MAE avant de consulter les résultats du test, car elle mesure directement l’erreur moyenne en places. Le 21 décembre 2026, [lire_runs.py](../training/lire_runs.py) a classé les essais de l’expérience `smart-parking` par `mae_val` croissante. La MedAE indique l’erreur absolue médiane.

| Essai | MAE (places) ↓ | RMSE (places) ↓ | MedAE (places) ↓ | R² ↑ |
|---|---:|---:|---:|---:|
| **2 · Random Forest, profondeur libre** | **95,72** | **165,66** | **47,23** | **0,9526** |
| 3 · Random Forest, profondeur limitée à 10 | 103,22 | 170,96 | 60,37 | 0,9495 |
| 1 · Régression linéaire | 203,56 | 330,71 | 125,07 | 0,8111 |

Nous avons réservé le test à la configuration retenue. Sur les 7 040 observations suivantes, sa MAE passe à **113,84 places** (+18,12), sa RMSE atteint 204,52 places, sa MedAE 52,72 places et son R² 0,9266.

Le quatrième run, [`essai-auto`](../training/train_autolog.py), reprend les réglages de l’essai 2 et retrouve les mêmes R² en validation et en test. MLflow enregistre automatiquement 46 paramètres et 7 métriques. Sa MAE de 57,18 places concerne **l’entraînement**. Ce run ne contient pas de `mae_val`, ce qui explique pourquoi le classement comporte trois lignes.

### 2. Peut-on retrouver exactement le modèle de l’essai 1 ?

**Oui, pour la régression linéaire enregistrée dans MLflow.** MLflow conserve le prétraitement et le modèle entraîné dans un même pipeline. L’identifiant du run permet de le recharger sans refaire l’entraînement. Nous n’avions pas sauvegardé la régression linéaire du notebook initial.

Nous avons exécuté ce contrôle depuis la racine du projet, avec la base locale qui contient ce run.

```python
import mlflow.sklearn
from training.train_mlflow import VARIABLES, preparer_donnees

mlflow.set_tracking_uri("sqlite:///mlflow.db")
run_id = "16376df42edd4483955b1878904a92c0"
pipeline = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
_, validation, _ = preparer_donnees()
print(round(pipeline.predict(validation[VARIABLES].head(1))[0], 2))
```

Pour le parking `BHMBCCMKT01`, le lundi 21 novembre 2016 à 8 h, la régression retrouve **591,97 places libres**. Cette estimation dépasse la capacité de 577 places. Sur le même relevé, [charger_modele.py](../registry/charger_modele.py) recharge l’essai 2 et prédit **533,81 places**, pour **551 observées**.

### 3. Un autre binôme peut-il reproduire nos résultats ?

**En partie.** Git fournit le CSV et les scripts. MLflow conserve les paramètres ainsi que les versions de Python et des bibliothèques dans `python_env.yaml` et `requirements.txt` associés au modèle. Notre environnement utilisait Python 3.13.9, MLflow 3.19.0 et scikit-learn 1.7.2.

Pour vérifier la procédure, nous avons copié [les scripts et le CSV du commit `3105f42`](https://github.com/ferdaous-bt/mlops-smart-parking/tree/3105f420a8c14af4e3f43aaf5d0953bdfa4e8e07) dans un dossier vide. Avec [l’environnement du projet](../README.md#2-préparer-python) et MLflow installés, nous avons exécuté les quatre commandes depuis la racine de cette copie.

```bash
python training/train_mlflow.py
python training/train_autolog.py
python training/lire_runs.py
python registry/charger_modele.py
```

**Résultat du contrôle sur la même machine** — Les quatre nouveaux runs ont des identifiants différents. Nous avons retrouvé le même classement, les mêmes scores arrondis et la prédiction de 533,81 places. Sur une autre machine, il faut remplacer l’identifiant de l’exemple ci-dessus par celui du nouveau run de l’essai 1.

Pour récupérer les objets entraînés d’origine, il faut accéder à la base `mlflow.db` et aux fichiers de `mlruns/`, exclus de Git, ou utiliser un serveur MLflow partagé. Un environnement Docker permettrait de mieux maîtriser les écarts entre machines.

## Registre de modèles MLflow et API de prédiction avec FastAPI

### 1. Comment choisissons-nous le modèle utilisé par l’application ?

Nous avons attribué l’alias **`champion` à la version 1** de `smart-parking-model`. Elle correspond au Random Forest de l’essai 2. Le numéro d’essai indique l’ordre des expériences. Le numéro de version indique l’ordre d’enregistrement dans le registre.

| Version dans notre registre | Essai | MAE de validation | Rôle |
|---|---|---:|---|
| 1 | 2 · Random Forest, profondeur libre | **95,72 places** | Champion |
| 2 | 3 · Random Forest, profondeur limitée à 10 | 103,22 places | Version comparée |

Sur les 5 842 observations de validation, la version 1 réduit l’erreur absolue moyenne de **7,50 places** par rapport à la version 2. C’est ce critère qui guide notre choix. [register_model.py](../registry/register_model.py) sélectionne l’essai terminé ayant la plus faible `mae_val`, enregistre son pipeline et lui attribue l’alias. [load_champion.py](../registry/load_champion.py) retrouve ensuite le prétraitement et le modèle avec `models:/smart-parking-model@champion`.

### 2. Comment une application obtient-elle une estimation ?

L’application envoie six champs au format JSON à `POST /predict` et lit le nombre de places estimé dans `available_spaces`. Elle n’a pas besoin d’accéder à MLflow. Voici la requête pour le parking `BHMBCCMKT01` un lundi à 8 h (`DayOfWeek = 0`, `IsWeekend = 0`).

```json
{
  "SystemCodeNumber": "BHMBCCMKT01",
  "Capacity": 577,
  "Hour": 8,
  "Minute": 0,
  "DayOfWeek": 0,
  "IsWeekend": 0
}
```

[Notre API FastAPI](../api/app.py) vérifie les données, applique le pipeline, puis arrondit la prédiction et la limite à l’intervalle entre zéro et la capacité du parking. Nous avons obtenu **534 places libres sur 577** dans Swagger et avec [le script de test Python](../tests/test_api.py).

| Requête | Cas testé | Code HTTP | Réponse observée |
|---|---|---:|---|
| `GET /health` | Disponibilité du service | 200 | `{"status":"ok"}` |
| `POST /predict` | Lundi à 8 h | 200 | `{"available_spaces":534}` |
| `POST /predict` | Même parking, dimanche à 13 h 30 | 200 | `{"available_spaces":378}` |
| `POST /predict` | Heure invalide, `"Hour": "abc"` | 422 | `Input should be a valid integer` |

**Que prouvent ces tests ?** Le code 422 confirme que l’API refuse une heure invalide avant d’appeler le modèle. Le code 200 indique que la requête a réussi. Pour juger la précision, il faut comparer la prédiction aux [relevés du parking](../data/parking_birmingham.csv).

**Pourquoi obtient-on 534 places pour deux lundis différents ?** Les relevés des 21 et 28 novembre 2016, arrondis à 8 h, indiquent respectivement 551 et 557 places libres. Les six champs envoyés au modèle sont identiques, car ils décrivent le jour de la semaine et l’heure sans préciser la date. La même estimation de 534 places sous-estime donc la disponibilité de **17 places le premier lundi et de 23 le suivant**.

### 3. Que se passe-t-il quand on change de champion ?

Nous avons exécuté [deplacer_alias.py](../registry/deplacer_alias.py) sur une copie du registre local. Pour le même parking le lundi à 8 h, le script recharge le pipeline après chaque changement d’alias.

| Étape | Version désignée par `champion` | Prédiction avant arrondi |
|---|---:|---:|
| Avant le changement | 1 | 533,81 places |
| Pendant l’essai | 2 | 532,49 places |
| Après le retour | 1 | 533,81 places |

Nous retrouvons la prédiction initiale sans réentraîner le modèle. Le bloc `finally` du script rétablit l’alias d’origine. Dans le registre du projet, **`champion` pointe vers la version 1**.

L’API charge le pipeline une seule fois au démarrage. Si nous décidons de conserver une autre version, il faut déplacer l’alias puis **redémarrer l’API**. Tant que les six champs et la réponse restent compatibles, l’application cliente continue d’envoyer la même requête.
