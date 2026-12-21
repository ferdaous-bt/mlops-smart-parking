"""Lire les essais Smart Parking déjà enregistrés sur cet ordinateur."""

from pathlib import Path

import mlflow


def lire_runs():
    # La base se trouve à la racine du projet, à côté du dossier training.
    base = Path(__file__).resolve().parent.parent / "mlflow.db"
    if not base.is_file():
        raise SystemExit("Lance d'abord python training/train_mlflow.py")
    mlflow.set_tracking_uri(f"sqlite:///{base.as_posix()}")

    # La plus petite erreur de validation apparaît en premier.
    runs = mlflow.search_runs(
        experiment_names=["smart-parking"],
        filter_string="attributes.status = 'FINISHED' AND metrics.mae_val >= 0",
        order_by=["metrics.mae_val ASC", "attributes.start_time DESC"],
    )
    if runs.empty:
        raise SystemExit("Aucun essai terminé avec une MAE de validation.")
    return runs


if __name__ == "__main__":
    runs = lire_runs()
    colonnes = {
        "tags.mlflow.runName": "Essai",
        "metrics.mae_val": "MAE",
        "metrics.rmse_val": "RMSE",
        "metrics.r2_val": "R²",
        "metrics.medae_val": "MedAE",
    }
    print("Classement sur les données de validation")
    tableau = runs[list(colonnes)].rename(columns=colonnes)
    print(tableau.round(4).to_string(index=False))

    # Cet identifiant permettra de recharger le modèle sur la même machine.
    meilleur = runs.iloc[0]
    print("Meilleur essai =", meilleur["tags.mlflow.runName"])
    print("Run ID =", meilleur["run_id"])
