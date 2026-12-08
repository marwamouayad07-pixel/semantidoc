import os
import sys

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"

import numpy as np
from dotenv import load_dotenv
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer

load_dotenv()

MODELE = "all-MiniLM-L6-v2"
client = MongoClient(os.getenv("MONGO_URI"), serverSelectionTimeoutMS=3000)
db = client[os.getenv("DB_NAME")]


def charger_vecteurs():
    """Charge les documents et leurs embeddings depuis MongoDB."""
    docs = list(db.documents.find(
        {"embedding": {"$exists": True}},
        {
            "titre": 1,
            "categorie": 1,
            "contenu": 1,
            "metadata.url": 1,
            "embedding": 1,
        },
    ))
    if not docs:
        return docs, None
    matrice = np.array([d["embedding"] for d in docs], dtype=np.float32)
    # On normalise : le produit scalaire devient alors la similarité cosinus
    matrice = matrice / np.linalg.norm(matrice, axis=1, keepdims=True)
    return docs, matrice


def recherche_semantique(requete, model, docs, matrice, limite=5):
    """Retourne les documents les plus proches du sens de la requête."""
    vecteur = model.encode(requete)
    vecteur = vecteur / np.linalg.norm(vecteur)

    scores = matrice @ vecteur                     # cosinus avec tous les documents
    meilleurs = np.argsort(scores)[::-1][:limite]  # indices des plus grands scores

    return [
        {
            "titre": docs[i]["titre"],
            "categorie": docs[i]["categorie"],
            "contenu": docs[i]["contenu"],
            "metadata": docs[i].get("metadata", {}),
            "score": float(scores[i]),
        }
        for i in meilleurs
    ]


if __name__ == "__main__":
    requete = " ".join(sys.argv[1:]).strip()
    if not requete:
        print("Utilisation : python scripts\\recherche_semantique.py ta question")
        raise SystemExit

    docs, matrice = charger_vecteurs()
    if len(docs) == 0:
        print("Aucun embedding. Lance d'abord generer_embeddings.py")
        raise SystemExit

    model = SentenceTransformer(MODELE)
    print(f"Recherche sémantique : {requete}\n")
    for i, r in enumerate(recherche_semantique(requete, model, docs, matrice), 1):
        print(f"{i}. [{r['score']:.2f}] {r['titre']} ({r['categorie']})")