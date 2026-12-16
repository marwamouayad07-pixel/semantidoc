import os

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["HF_HUB_OFFLINE"] = "1"

from sentence_transformers import SentenceTransformer

from scripts.recherche_motscles import recherche_motscles
from scripts.recherche_semantique import (
    MODELE,
    charger_vecteurs,
    recherche_semantique,
)

# (question, fragment du titre de l'article attendu)
TESTS = [
    ("moving old SQL systems to a distributed platform",
     "Isolation-Aware Migration"),
    ("searching with several embeddings per item",
     "MARS"),
    ("how does compressing vectors affect search quality",
     "Bit-Aware Scaling Laws"),
    ("comparison of retrieval augmented generation pipelines for tables",
     "Web-to-Table"),
    ("controlling a smartphone with an autonomous assistant running locally",
     "FireAnt"),
    ("machine learning on time series stored in a cloud data warehouse",
     "Supporting Time Series"),
    ("how often do search engine bots visit newly published websites",
     "AI crawlers"),
    ("improving automatic rewriting of database queries with evolutionary methods",
     "ReGenSQL"),
    ("choosing pictures from a gallery using a photo plus a text change",
     "Asymmetric Query"),
    ("predicting when robots will fail at a task before it happens",
     "Introspective Features"),
]


def rang(resultats, fragment):
    """Position (1 à 5) de l'article attendu, ou None s'il est absent du top 5."""
    for i, r in enumerate(resultats, 1):
        if fragment.lower() in r["titre"].lower():
            return i
    return None


def texte_rang(n):
    return f"rang {n}" if n else "absent"


if __name__ == "__main__":
    model = SentenceTransformer(MODELE)
    docs, matrice = charger_vecteurs()

    lignes = []
    gagnants = {"Mots-clés": 0, "Sémantique": 0, "Égalité": 0, "Aucune": 0}

    for num, (question, fragment) in enumerate(TESTS, 1):
        res_mots = recherche_motscles(question, limite=5)
        res_sem = recherche_semantique(question, model, docs, matrice, limite=5)
        r_mots, r_sem = rang(res_mots, fragment), rang(res_sem, fragment)

        if r_mots is None and r_sem is None:
            meilleure = "Aucune"
        elif r_sem is not None and (r_mots is None or r_sem < r_mots):
            meilleure = "Sémantique"
        elif r_mots is not None and (r_sem is None or r_mots < r_sem):
            meilleure = "Mots-clés"
        else:
            meilleure = "Égalité"
        gagnants[meilleure] += 1

        lignes.append((num, question, fragment, texte_rang(r_mots),
                       texte_rang(r_sem), meilleure))

    # Tableau Markdown (à copier dans le rapport)
    print("| N° | Question | Article attendu | Mots-clés | Sémantique | Meilleure |")
    print("|---|---|---|---|---|---|")
    for l in lignes:
        print("| " + " | ".join(str(x) for x in l) + " |")

    print("\nBilan :", gagnants)