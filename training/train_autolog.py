"""Enregistrer automatiquement le pipeline Random Forest de Smart Parking dans MLflow."""

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor

from train_mlflow import RACINE, EXPERIENCE, VARIABLES, preparer_donnees, creer_pipeline


def main():
    # 1. Reprendre le découpage chronologique et les six variables du projet.
    train, val, test = preparer_donnees()
    X_train, y_train = train[VARIABLES], train["AvailableSpaces"]
    X_val, y_val = val[VARIABLES], val["AvailableSpaces"]
    X_test, y_test = test[VARIABLES], test["AvailableSpaces"]

    # 2. Utiliser la même base locale et la même expérience que les trois essais.
    mlflow.set_tracking_uri(f"sqlite:///{(RACINE / 'mlflow.db').as_posix()}")
    mlflow.set_experiment(EXPERIENCE)

    # 3. Activer l'enregistrement automatique avant de lancer fit().
    mlflow.sklearn.autolog(serialization_format="cloudpickle")

    # 4. Garder les réglages du Random Forest déjà sélectionné en validation.
    with mlflow.start_run(run_name="essai-auto"):
        modele = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        pipeline = creer_pipeline(modele)
        pipeline.fit(X_train, y_train)

        # 5. Pour une régression, score() renvoie le coefficient R².
        print(f"R² validation = {pipeline.score(X_val, y_val):.4f}")
        print(f"R² test = {pipeline.score(X_test, y_test):.4f}")


if __name__ == "__main__":
    main()
