from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, model_validator


# 1. Créer l'API et retrouver la racine du projet.
app = FastAPI(title="API Smart Parking")
racine = Path(__file__).resolve().parent.parent
base = racine / "mlflow.db"

# 2. Charger le champion une seule fois au démarrage.
if not base.is_file():
    raise RuntimeError(
        "Base MLflow introuvable. Depuis la racine du projet Smart Parking, "
        "lance d'abord 'python training/train_mlflow.py', puis "
        "'python registry/register_model.py' avant de redémarrer l'API."
    )

mlflow.set_tracking_uri(f"sqlite:///{base.as_posix()}")
pipeline = mlflow.sklearn.load_model("models:/smart-parking-model@champion")

# 3. Lire les capacités des parkings une seule fois.
parkings = pd.read_csv(
    racine / "data" / "parking_birmingham.csv",
    usecols=["SystemCodeNumber", "Capacity"],
).drop_duplicates()
capacites = dict(zip(parkings["SystemCodeNumber"], parkings["Capacity"]))


# 4. Valider les six champs reçus en JSON.
class Parking(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    SystemCodeNumber: str = Field(min_length=1, examples=["BHMBCCMKT01"])
    Capacity: int = Field(gt=0, examples=[577])
    Hour: int = Field(ge=0, le=23, examples=[8])
    Minute: int = Field(ge=0, le=59, multiple_of=30, examples=[0])
    DayOfWeek: int = Field(ge=0, le=6, examples=[0])
    IsWeekend: int = Field(ge=0, le=1, examples=[0])

    @model_validator(mode="after")
    def verifier_coherence(self):
        if self.SystemCodeNumber not in capacites:
            raise ValueError("Parking inconnu")
        if self.Capacity != capacites[self.SystemCodeNumber]:
            raise ValueError("Capacité incorrecte pour ce parking")
        if self.IsWeekend != int(self.DayOfWeek >= 5):
            raise ValueError("IsWeekend doit valoir 1 le samedi et le dimanche, 0 sinon")
        return self


# 5. Vérifier que l'API répond.
@app.get("/health")
def health():
    return {"status": "ok"}


# 6. Prédire le nombre de places libres.
@app.post("/predict")
def predict(parking: Parking):
    ligne = pd.DataFrame([parking.model_dump()])
    ligne = ligne[list(pipeline.feature_names_in_)]
    prediction = float(pipeline.predict(ligne)[0])
    places = max(0, min(parking.Capacity, round(prediction)))
    return {"available_spaces": places}
