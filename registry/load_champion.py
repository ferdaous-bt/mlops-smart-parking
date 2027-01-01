from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

def main():
    base = Path(__file__).resolve().parent.parent / "mlflow.db"

    if not base.is_file():
        raise SystemExit(f"Base MLflow introuvable dans {base}")

    mlflow.set_tracking_uri(f"sqlite:///{base.as_posix()}")


    pipeline = mlflow.sklearn.load_model(
        "models:/smart-parking-model@champion"
    )

    print("Modèle chargé =", type(pipeline.named_steps["model"]).__name__)

    print("Variables attendues =", list(pipeline.feature_names_in_))    

    
    parking = pd.DataFrame([{
        "SystemCodeNumber": "BHMBCCMKT01",
        "Capacity": 577,
        "Hour": 8,
        "Minute": 0,
        "DayOfWeek": 0,
        "IsWeekend": 0
    }])

    parking = parking[list(pipeline.feature_names_in_)]

    prediction = pipeline.predict(parking)[0]

    print(f"Places libres estimées = {prediction:.2f} (environ {round(prediction)} places)")


if __name__ == "__main__":
    main()

                    