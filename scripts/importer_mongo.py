import json
import os
from pathlib import Path

from dotenv import load_dotenv
from pymongo import MongoClient, ASCENDING
from pymongo.errors import PyMongoError

load_dotenv()

CHEMIN = Path(__file__).resolve().parent.parent / "data" / "corpus.json"


def main():
    # 1. Lecture du fichier
    if not CHEMIN.exists():
        print("Fichier introuvable :", CHEMIN)
        return
    with open(CHEMIN, "r", encoding="utf-8") as f:
        documents = json.load(f)
    print(f"{len(documents)} documents lus")

    # 2. Connexion
    try:
        client = MongoClient(os.getenv("MONGO_URI"), serverSelectionTimeoutMS=3000)
        db = client[os.getenv("DB_NAME")]
        client.admin.command("ping")
    except PyMongoError as erreur:
        print("Connexion impossible :", erreur)
        return

    # 3. On repart de zéro pour éviter les doublons si on relance le script
    db.documents.drop()

    # 4. Insertion
    resultat = db.documents.insert_many(documents)
    print(f"{len(resultat.inserted_ids)} documents insérés")

    # 5. Index simples (filtres rapides) et unique (pas de doublon d'article)
    db.documents.create_index([("categorie", ASCENDING)])
    db.documents.create_index([("tags", ASCENDING)])
    db.documents.create_index([("metadata.arxiv_id", ASCENDING)], unique=True)
    print("Index créés")

    print("Total dans la base :", db.documents.count_documents({}))


if __name__ == "__main__":
    main()