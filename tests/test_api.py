import requests

URL = "http://127.0.0.1:8000"


def tester_prediction(moment, donnees):
    reponse = requests.post(URL + "/predict", json=donnees, timeout=10)
    print(moment, "->", reponse.status_code, reponse.json())
    assert reponse.status_code == 200, reponse.text
    places = reponse.json()["available_spaces"]
    assert type(places) is int and 0 <= places <= donnees["Capacity"]


if __name__ == "__main__":
    # 1. Vérifier que l'API répond.
    reponse = requests.get(URL + "/health", timeout=10)
    print("GET /health ->", reponse.status_code, reponse.json())
    assert reponse.status_code == 200 and reponse.json()["status"] == "ok"

    # 2. Tester un lundi matin.
    lundi = {
        "SystemCodeNumber": "BHMBCCMKT01",
        "Capacity": 577,
        "Hour": 8,
        "Minute": 0,
        "DayOfWeek": 0,
        "IsWeekend": 0,
    }
    tester_prediction("Lundi 08h00", lundi)

    # 3. Garder le même parking et changer le jour et l'heure.
    dimanche = dict(lundi, Hour=13, Minute=30, DayOfWeek=6, IsWeekend=1)
    tester_prediction("Dimanche 13h30", dimanche)

    # 4. Envoyer volontairement du texte à la place de l'heure.
    invalide = dict(lundi, Hour="abc")
    reponse = requests.post(URL + "/predict", json=invalide, timeout=10)
    print("Heure invalide ->", reponse.status_code)
    assert reponse.status_code == 422, reponse.text
    erreur = reponse.json()["detail"][0]
    assert erreur["loc"][-1] == "Hour"
    print("Message ->", erreur["msg"])
