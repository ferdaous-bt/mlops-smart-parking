# Smart Parking · Birmingham

Combien de places libres peut-on prévoir un mardi à 8 h 30 dans un parking donné ? Nous estimons cette quantité à partir du parking, de sa capacité et du créneau horaire. Sur les **7 040 observations de test**, le modèle retenu, Random Forest, se trompe en moyenne de **113,84 places** en valeur absolue.

**Binôme** · [Ferdaous](https://github.com/ferdaous-bt) et [Rym](https://github.com/rymzaier1) · Projet MLOps, École Polytechnique de Sousse

[Notebook](notebooks/parking_model.ipynb) · [Données](data/parking_birmingham.csv) · [Choix du modèle et reproductibilité](docs/REFLEXION.md)

## Résultats des deux essais

Les deux modèles utilisent les mêmes observations de validation. Nous choisissons le modèle dont l'erreur absolue moyenne (MAE) est la plus faible, car elle s'exprime directement en places de stationnement.

| Modèle | MAE en places ↓ | RMSE en places ↓ | R² ↑ |
|---|---:|---:|---:|
| Régression linéaire | 203,56 | 330,71 | 0,8111 |
| **Random Forest** | **95,72** | **165,66** | **0,9526** |

La RMSE donne plus de poids aux grandes erreurs. Le R² indique la part de la variabilité de la cible expliquée par le modèle sur la période évaluée.

**Test final du Random Forest** · MAE de **113,84 places**, RMSE de **204,52 places** et R² de **0,9266**. La MAE augmente de 18,12 places par rapport à la validation. Elle varie aussi selon le parking. La [réflexion sur les essais](docs/REFLEXION.md) détaille cet écart.

## Données et méthode

Le fichier [parking_birmingham.csv](data/parking_birmingham.csv) contient 35 717 observations du 4 octobre au 19 décembre 2016. Nous gardons les 30 identifiants du jeu de données, dont certains regroupent plusieurs parkings. Les 216 doublons et les 385 observations où l'occupation est négative ou dépasse la capacité sont retirés. Il reste **35 116 observations**.

Nous calculons `AvailableSpaces = Capacity - Occupancy`. Par exemple, pour 577 places et 61 véhicules, la cible vaut 516 places libres. Nous excluons `Occupancy` des entrées pour éviter de donner au modèle la réponse à prédire.

| Entrées du modèle | Traitement |
|---|---|
| `SystemCodeNumber`, `DayOfWeek` | Encodage en colonnes binaires avec `OneHotEncoder` |
| `Capacity`, `Hour`, `Minute` | Standardisation avec `StandardScaler` |
| `IsWeekend` | Indicateur binaire conservé tel quel |

Nous arrondissons l'heure du relevé à la demi-heure la plus proche pour construire les variables temporelles. Le modèle estime la disponibilité au créneau demandé. Cet arrondi ne fixe pas un horizon de prévision de 30 minutes.

### Découpage chronologique

Nous séparons les observations selon leur date d'origine pour évaluer les modèles sur des périodes plus récentes que celles utilisées pour l'apprentissage.

| Ensemble | Période incluse en 2016 | Observations | Rôle |
|---|---|---:|---|
| Entraînement | 4 octobre – 20 novembre | 22 234 | Ajuster le prétraitement et les modèles |
| Validation | 21 novembre – 4 décembre | 5 842 | Comparer les deux essais |
| Test | 5 – 19 décembre | 7 040 | Évaluer le modèle retenu |

## Reproduire les résultats

### 1. Récupérer le projet

Si le dépôt est déjà cloné, ouvrir son dossier et vérifier que la branche de travail contient les deux essais. Pour une nouvelle copie, exécuter ces commandes depuis le dossier parent.

```bash
git clone --branch develop https://github.com/ferdaous-bt/mlops-smart-parking.git
cd mlops-smart-parking
```

### 2. Préparer Python

La version de référence est Python 3.13.9. Depuis la racine du dépôt, créer un environnement virtuel et l'activer avec les commandes adaptées au système.

**macOS ou Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Installer ensuite les bibliothèques dans cet environnement.

```bash
python -m pip install numpy==2.3.5 pandas==2.3.3 matplotlib==3.10.6 scikit-learn==1.7.2 joblib==1.5.2 ipykernel==6.31.0
```

### 3. Exécuter le notebook

1. Ouvrir le dossier du projet dans VS Code avec les extensions Python et Jupyter.
2. Ouvrir [parking_model.ipynb](notebooks/parking_model.ipynb) et choisir le noyau Python de `.venv`.
3. Exécuter les cellules dans l'ordre avec **Run All**. Les chemins relatifs du notebook supposent que le répertoire de travail est `notebooks/`.
4. Vérifier les scores ci-dessus et comparer les cinq premières prédictions avant et après rechargement du pipeline.

Le notebook génère `api/model/parking_pipeline.joblib` avec le prétraitement et le Random Forest entraîné. Git ignore ce fichier et l'environnement virtuel. Le pipeline attend les six colonnes d'entrée du tableau ci-dessus.

## Chaîne MLOps

```text
Données → Entraînement et évaluation → Suivi MLflow → Registre et API → Docker → CI/CD
          Git et GitHub suivent les versions du code à chaque étape.
```

| État | Étapes |
|---|---|
| Réalisé | Nettoyage, comparaison de deux modèles, test, sauvegarde locale et gestion des versions avec Git et GitHub |
| Prévu | Suivi des expériences avec MLflow, registre de modèles, API FastAPI, conteneurisation Docker et automatisation CI/CD |

Les contributions partent de branches dédiées et sont relues avant leur intégration dans `develop`. Les [deux essais](docs/REFLEXION.md) restent consultables dans l'historique Git.

## Source des données

Daniel Stolfi (2017), [Parking Birmingham](https://doi.org/10.24432/C51K5Z), UCI Machine Learning Repository, [licence CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Le nettoyage et la création des variables sont réalisés dans le notebook.
