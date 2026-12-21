"""Entraîner et comparer trois modèles avec MLflow pour Smart Parking."""

from importlib.metadata import version
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RACINE = Path(__file__).resolve().parent.parent
EXPERIENCE = "smart-parking"
DEBUT_VALIDATION = "2016-11-21"
DEBUT_TEST = "2016-12-05"
VARIABLES = ["SystemCodeNumber", "Capacity", "Hour", "Minute", "DayOfWeek", "IsWeekend"]


def preparer_donnees():
    """Reprendre le nettoyage et les six variables du notebook."""
    df = pd.read_csv(RACINE / "data" / "parking_birmingham.csv")
    df = df.drop_duplicates()
    df = df.loc[df["Occupancy"].between(0, df["Capacity"])].copy()
    df["LastUpdated"] = pd.to_datetime(df["LastUpdated"])

    # L'occupation sert à calculer la cible. Elle reste exclue de X.
    df["AvailableSpaces"] = df["Capacity"] - df["Occupancy"]
    creneau = df["LastUpdated"].dt.round("30min")
    df["Hour"] = creneau.dt.hour
    df["Minute"] = creneau.dt.minute
    df["DayOfWeek"] = creneau.dt.dayofweek
    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)

    # On découpe selon les dates d'origine pour préserver l'ordre chronologique.
    dates = df["LastUpdated"]
    train = df.loc[dates < DEBUT_VALIDATION]
    val = df.loc[(dates >= DEBUT_VALIDATION) & (dates < DEBUT_TEST)]
    test = df.loc[dates >= DEBUT_TEST]
    if train.empty or val.empty or test.empty:
        raise ValueError("Vérifier les dates du CSV, une des trois périodes est vide.")
    return train, val, test


def creer_pipeline(modele):
    """Chaque essai ajuste son propre prétraitement sur le train uniquement."""
    preprocesseur = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["SystemCodeNumber", "DayOfWeek"]),
            ("num", StandardScaler(), ["Capacity", "Hour", "Minute"]),
            ("weekend", "passthrough", ["IsWeekend"]),
        ]
    )
    return Pipeline([("preprocessor", preprocesseur), ("model", modele)])


def evaluer(pipeline, donnees, periode):
    """Distinguer les métriques de validation et de test dans MLflow."""
    y = donnees["AvailableSpaces"]
    predictions = pipeline.predict(donnees[VARIABLES])
    return {
        f"mae_{periode}": mean_absolute_error(y, predictions),
        f"rmse_{periode}": root_mean_squared_error(y, predictions),
        f"r2_{periode}": r2_score(y, predictions),
        f"medae_{periode}": median_absolute_error(y, predictions),
    }


def lancer_essai(nom, modele, train, val):
    """Enregistrer les paramètres, les scores et le pipeline dans un même run."""
    with mlflow.start_run(run_name=nom) as run:
        mlflow.log_params({
            "modele": type(modele).__name__,
            "features": ",".join(VARIABLES),
            "debut_validation": DEBUT_VALIDATION,
            "debut_test": DEBUT_TEST,
            "n_train": len(train),
            "n_val": len(val),
            **modele.get_params(),
        })

        pipeline = creer_pipeline(modele)
        pipeline.fit(train[VARIABLES], train["AvailableSpaces"])
        scores = evaluer(pipeline, val, "val")
        mlflow.log_metrics(scores)

        # Sauvegarder aussi le prétraitement pour accepter les six colonnes brutes.
        bibliotheques = ["scikit-learn", "pandas", "numpy", "scipy", "joblib", "cloudpickle"]
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=train[VARIABLES].head(5),
            serialization_format="cloudpickle",
            pip_requirements=[f"{lib}=={version(lib)}" for lib in bibliotheques],
        )
        print(f"{nom} | MAE validation = {scores['mae_val']:.2f} | run {run.info.run_id}")
        return {"essai": nom, "run_id": run.info.run_id, **scores}


def main():
    train, val, test = preparer_donnees()
    print(f"Train = {len(train)} | Validation = {len(val)} | Test = {len(test)}")

    # Le script et l'interface MLflow utilisent la même base locale du projet.
    mlflow.set_tracking_uri(f"sqlite:///{(RACINE / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIENCE) is None:
        dossier = RACINE / "mlruns" / EXPERIENCE
        mlflow.create_experiment(EXPERIENCE, artifact_location=dossier.as_uri())
    mlflow.set_experiment(EXPERIENCE)

    essais = {
        "essai-1-linear-regression": LinearRegression(),
        "essai-2-random-forest": RandomForestRegressor(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
        "essai-3-random-forest-depth-10": RandomForestRegressor(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        ),
    }
    resultats = []
    for nom, modele in essais.items():
        resultats.append(lancer_essai(nom, modele, train, val))

    # Le test ne participe jamais au classement des trois essais.
    classement = pd.DataFrame(resultats).sort_values("mae_val")
    print("\nClassement par MAE de validation")
    print(classement.drop(columns="run_id").round(4).to_string(index=False))

    meilleur = classement.iloc[0]
    run_id = meilleur["run_id"]
    pipeline = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    scores_test = evaluer(pipeline, test, "test")
    mlflow.log_metrics(scores_test, run_id=run_id)
    print(f"\nTest final après rechargement de {meilleur['essai']} | run {run_id}")
    for nom, valeur in scores_test.items():
        print(f"{nom} = {valeur:.4f}")


if __name__ == "__main__":
    main()
