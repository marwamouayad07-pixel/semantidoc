import json
import re
import time
from pathlib import Path
import xml.etree.ElementTree as ET

import requests

NS = {"a": "http://www.w3.org/2005/Atom"}

CATEGORIES = ["cs.AI", "cs.LG", "cs.CV", "cs.CL", "cs.DB", "cs.IR"]
PAR_CATEGORIE = 22
URL_API = "https://export.arxiv.org/api/query"


def nettoyer(texte):
    """Supprime les retours à la ligne et les espaces en trop."""
    return re.sub(r"\s+", " ", texte).strip()


def telecharger(categorie, n):
    reponse = requests.get(URL_API, params={
        "search_query": f"cat:{categorie}",
        "start": 0,
        "max_results": n,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }, timeout=60)
    reponse.raise_for_status()
    racine = ET.fromstring(reponse.content)

    docs = []
    for e in racine.findall("a:entry", NS):
        titre = nettoyer(e.findtext("a:title", "", NS))
        resume = nettoyer(e.findtext("a:summary", "", NS))
        if not titre or len(resume) < 200:
            continue

        url = e.findtext("a:id", "", NS)
        arxiv_id = url.split("/abs/")[-1]
        tags = [c.attrib["term"] for c in e.findall("a:category", NS)]
        auteurs = [nettoyer(a.findtext("a:name", "", NS))
                   for a in e.findall("a:author", NS)]

        docs.append({
            "titre": titre,
            "contenu": resume,
            "categorie": categorie,
            "tags": tags,
            "metadata": {
                "arxiv_id": arxiv_id,
                "auteurs": auteurs,
                "date": e.findtext("a:published", "", NS)[:10],
                "langue": "en",
                "url": url,
                "nb_mots": len(resume.split()),
            },
        })
    return docs


def main():
    dossier = Path(__file__).resolve().parent.parent / "data"
    dossier.mkdir(exist_ok=True)

    corpus, deja_vus = [], set()
    for cat in CATEGORIES:
        print(f"Téléchargement de {cat}...")
        try:
            for d in telecharger(cat, PAR_CATEGORIE):
                if d["metadata"]["arxiv_id"] not in deja_vus:
                    deja_vus.add(d["metadata"]["arxiv_id"])
                    corpus.append(d)
        except requests.RequestException as erreur:
            print(f"  Erreur sur {cat} : {erreur}")
        time.sleep(3)

    sortie = dossier / "corpus.json"
    with open(sortie, "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=2)

    print(f"\n{len(corpus)} documents enregistrés dans {sortie}")


if __name__ == "__main__":
    main()