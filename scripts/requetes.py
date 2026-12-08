import os
import time

from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError

load_dotenv()
client = MongoClient(os.getenv("MONGO_URI"), serverSelectionTimeoutMS=3000)
db = client[os.getenv("DB_NAME")]


# ---------- R2 : filtre par catégorie et par tag (tableau) ----------
def filtrer(categorie=None, tag=None, limite=20):
    filtre = {}
    if categorie:
        filtre["categorie"] = categorie
    if tag:
        filtre["tags"] = tag          # MongoDB cherche dans le tableau
    return list(
        db.documents.find(
            filtre,
            {"titre": 1, "categorie": 1, "tags": 1, "metadata.date": 1},
        ).sort("metadata.date", -1).limit(limite)
    )


# ---------- R3 : agrégation par catégorie ----------
def stats_par_categorie():
    return list(db.documents.aggregate([
        {"$group": {
            "_id": "$categorie",
            "total": {"$sum": 1},
            "mots_moyen": {"$avg": "$metadata.nb_mots"},
        }},
        {"$sort": {"total": -1}},
    ]))


# ---------- R4 : tags les plus fréquents ($unwind sur un tableau) ----------
def tags_frequents(limite=10):
    return list(db.documents.aggregate([
        {"$unwind": "$tags"},
        {"$group": {"_id": "$tags", "n": {"$sum": 1}}},
        {"$sort": {"n": -1}},
        {"$limit": limite},
    ]))


# ---------- R5 : modification + recalcul de l'embedding ----------
def modifier_document(arxiv_id, nouveau_contenu, model):
    nouveau_contenu = (nouveau_contenu or "").strip()
    if len(nouveau_contenu) < 50:
        raise ValueError("Le contenu doit contenir au moins 50 caractères.")

    doc = db.documents.find_one({"metadata.arxiv_id": arxiv_id}, {"titre": 1})
    if doc is None:
        raise LookupError(f"Aucun document avec l'identifiant {arxiv_id}.")

    vecteur = model.encode(doc["titre"] + ". " + nouveau_contenu).tolist()
    db.documents.update_one(
        {"_id": doc["_id"]},
        {"$set": {
            "contenu": nouveau_contenu,
            "metadata.nb_mots": len(nouveau_contenu.split()),   # champ imbriqué
            "embedding": vecteur,
        }},
    )


# ---------- Ajout d'un document ----------
def ajouter_document(titre, contenu, categorie, tags, model):
    titre, contenu = (titre or "").strip(), (contenu or "").strip()
    if len(titre) < 5:
        raise ValueError("Le titre doit contenir au moins 5 caractères.")
    if len(contenu) < 50:
        raise ValueError("Le contenu doit contenir au moins 50 caractères.")
    if not categorie:
        raise ValueError("La catégorie est obligatoire.")

    document = {
        "titre": titre,
        "contenu": contenu,
        "categorie": categorie,
        "tags": [t.strip() for t in tags if t.strip()],
        "metadata": {
            "arxiv_id": f"manuel-{int(time.time())}",
            "auteurs": [],
            "date": time.strftime("%Y-%m-%d"),
            "langue": "en",
            "url": "",
            "nb_mots": len(contenu.split()),
        },
        "embedding": model.encode(titre + ". " + contenu).tolist(),
        "modele_embedding": "all-MiniLM-L6-v2",
    }
    try:
        db.documents.insert_one(document)
    except DuplicateKeyError:
        raise ValueError("Ce document existe déjà.")
    return document["metadata"]["arxiv_id"]


# ---------- Suppression ----------
def supprimer_document(arxiv_id):
    resultat = db.documents.delete_one({"metadata.arxiv_id": arxiv_id})
    return resultat.deleted_count


if __name__ == "__main__":
    print("== R3 : documents par catégorie ==")
    for s in stats_par_categorie():
        print(f"{s['_id']:7} {s['total']:3} documents | {s['mots_moyen']:.0f} mots en moyenne")

    print("\n== R4 : tags les plus fréquents ==")
    for t in tags_frequents():
        print(f"{t['_id']:10} {t['n']}")

    print("\n== R2 : documents cs.DB avec le tag cs.IR ==")
    for d in filtrer(categorie="cs.DB", tag="cs.IR", limite=5):
        print("-", d["titre"])
    