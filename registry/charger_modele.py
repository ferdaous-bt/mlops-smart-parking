"""Recharger le meilleur pipeline Smart Parking et prédire les places libres."""

from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd


# 1. Ouvrir la base MLflow de ce projet.
base = Path(__file__).resolve().parent.parent / "mlflow.db"
if not base.is_file():
    raise SystemExit("Lance d'abord python training/train_mlflow.py")
mlflow.set_tracking_uri(f"sqlite:///{base.as_posix()}")

# 2. Sélectionner le run terminé avec la plus petite MAE de validation.
runs = mlflow.search_runs(
    experiment_names=["smart-parking"],
    filter_string="attributes.status = 'FINISHED' AND metrics.mae_val >= 0",
    order_by=["metrics.mae_val ASC", "attributes.start_time DESC"],
    max_results=1,
)
if runs.empty:
    raise SystemExit("Aucun essai terminé avec une MAE de validation.")

meilleur = runs.iloc[0]
run_id = meilleur["run_id"]
print("Meilleur essai =", meilleur["tags.mlflow.runName"])
print("Run ID =", run_id)

# 3. Recharger le prétraitement et le modèle déjà entraînés.
pipeline = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
print("Modèle rechargé =", type(pipeline.named_steps["model"]).__name__)
print("Nombre de variables =", pipeline.n_features_in_)

# 4. Exemple de validation du lundi 21 novembre 2016, arrondi à 8 h.
parking = pd.DataFrame([{
    "SystemCodeNumber": "BHMBCCMKT01",
    "Capacity": 577,
    "Hour": 8,
    "Minute": 0,
    "DayOfWeek": 0,
    "IsWeekend": 0,
}])
parking = parking[list(pipeline.feature_names_in_)]

# 5. Extraire la prédiction du premier et unique exemple.
prediction = pipeline.predict(parking)[0]
print(f"Places libres estimées = {prediction:.2f} (environ {round(prediction)} places)")
