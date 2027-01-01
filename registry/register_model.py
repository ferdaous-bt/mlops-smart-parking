from pathlib import Path

import mlflow
from mlflow import MlflowClient

NOM_MODELE = "smart-parking-model"

def main():
    base = Path(__file__).resolve().parent.parent / "mlflow.db"

    if not base.is_file():
        raise SystemExit("Lance d'abord python training/train_mlflow.py")

    mlflow.set_tracking_uri(f"sqlite:///{base.as_posix()}")

    runs = mlflow.search_runs(
        experiment_names=["smart-parking"],
        filter_string="attributes.status = 'FINISHED' AND metrics.mae_val >= 0",
        order_by=["metrics.mae_val ASC", "attributes.start_time DESC"],
        max_results=1
    )

    if runs.empty:
        raise SystemExit("Aucun essai terminé avec une MAE de validation.")

    meilleur = runs.iloc[0]

    print("Meilleur run =", meilleur["tags.mlflow.runName"])
    print(f"MAE validation = {meilleur['metrics.mae_val']:.2f} places")
    
    run_id = meilleur["run_id"]

    version = mlflow.register_model(
        f"runs:/{run_id}/model",
        NOM_MODELE
    )

    
    client = MlflowClient()

    client.set_registered_model_alias(
        NOM_MODELE,
        "champion",
        version.version
    )

    champion = client.get_model_version_by_alias(
        NOM_MODELE,
        "champion"
    )

    print(f"{NOM_MODELE}@champion -> version {champion.version}")


if __name__ == "__main__":
    main()   

    
                     