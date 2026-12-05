import os

from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from sentence_transformers import SentenceTransformer

load_dotenv()

MODELE = "all-MiniLM-L6-v2"


def main():
    try:
        client = MongoClient(os.getenv("MONGO_URI"), serverSelectionTimeoutMS=3000)
        db = client[os.getenv("DB_NAME")]
        client.admin.command("ping")
    except PyMongoError as erreur:
        print("Connexion impossible :", erreur)
        return

    # Seulement les documents sans embedding (on peut relancer sans tout recalculer)
    docs = list(db.documents.find({"embedding": {"$exists": False}}))
    print(f"{len(docs)} documents à vectoriser")
    if not docs:
        print("Rien à faire.")
        return

    print("Chargement du modèle (téléchargement la première fois)...")
    model = SentenceTransformer(MODELE)

    # Titre + contenu pour mieux représenter le sens
    textes = [d["titre"] + ". " + d["contenu"] for d in docs]
    vecteurs = model.encode(textes, show_progress_bar=True)

    for doc, vec in zip(docs, vecteurs):
        db.documents.update_one(
            {"_id": doc["_id"]},
            {"$set": {"embedding": vec.tolist(), "modele_embedding": MODELE}},
        )

    print(f"{len(docs)} embeddings enregistrés")
    print("Dimension :", len(vecteurs[0]))


if __name__ == "__main__":
    main()