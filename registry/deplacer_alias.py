from pathlib import Path

import mlflow
from mlflow import MlflowClient

from register_model import NOM_MODELE
from load_champion import main as tester_champion



def afficher_champion(client, etape):
    actuel = client.get_model_version_by_alias(
        NOM_MODELE,
        "champion"
    )

    print(f"\n{etape} → champion = version {actuel.version}")

    tester_champion()

    return actuel.version


def main():

    
    base = Path(__file__).resolve().parent.parent / "mlflow.db"

    if not base.is_file():
        raise SystemExit(f"Base MLflow introuvable dans {base}")

    mlflow.set_tracking_uri(f"sqlite:///{base.as_posix()}")

    client = MlflowClient()

    
    initiale = afficher_champion(client, "Avant")

    
    runs = mlflow.search_runs(
        experiment_names=["smart-parking"],
        filter_string=(
            "tags.mlflow.runName = 'essai-3-random-forest-depth-10' "
            "AND attributes.status = 'FINISHED'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1
    )

    if runs.empty:
        raise SystemExit("Aucun run terminé pour l'essai 3.")

    run_id = runs.iloc[0]["run_id"]

    
    versions = client.search_model_versions(
        f"name = '{NOM_MODELE}' AND run_id = '{run_id}'"
    )

    
    if versions:
        candidate = versions[0]
    else:
        candidate = mlflow.register_model(
            f"runs:/{run_id}/model",
            NOM_MODELE
        )

    
    try:
        client.set_registered_model_alias(
            NOM_MODELE,
            "champion",
            candidate.version
        )

        afficher_champion(client, "Pendant le test")

    
    finally:
        client.set_registered_model_alias(
            NOM_MODELE,
            "champion",
            initiale
        )

        afficher_champion(client, "Après le retour")



if __name__ == "__main__":
    main()