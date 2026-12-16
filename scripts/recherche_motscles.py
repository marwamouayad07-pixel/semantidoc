import os
import sys

from dotenv import load_dotenv
from pymongo import MongoClient, TEXT

load_dotenv()
client = MongoClient(os.getenv("MONGO_URI"), serverSelectionTimeoutMS=3000)
db = client[os.getenv("DB_NAME")]


def creer_index_texte():
    """Index textuel sur titre et contenu (le titre compte 5 fois plus)."""
    db.documents.create_index(
        [("titre", TEXT), ("contenu", TEXT)],
        weights={"titre": 5, "contenu": 1},
        default_language="english",
        name="index_texte",
    )


def recherche_motscles(requete, limite=5, filtre=None):
    """Retourne les meilleurs documents selon le score de pertinence.
    filtre : dictionnaire MongoDB optionnel (catégorie, tag...)."""
    requete_mongo = {"$text": {"$search": requete}}
    if filtre:
        requete_mongo.update(filtre)

    curseur = db.documents.find(
        requete_mongo,
        {
            "titre": 1,
            "categorie": 1,
            "contenu": 1,
            "metadata.url": 1,
            "score": {"$meta": "textScore"},
        },
    ).sort([("score", {"$meta": "textScore"})]).limit(limite)
    return list(curseur)


if __name__ == "__main__":
    creer_index_texte()
    requete = " ".join(sys.argv[1:]) or "database"
    print(f"Recherche : {requete}\n")

    resultats = recherche_motscles(requete)
    if not resultats:
        print("Aucun résultat.")
    for i, r in enumerate(resultats, 1):
        print(f"{i}. [{r['score']:.2f}] {r['titre']} ({r['categorie']})")