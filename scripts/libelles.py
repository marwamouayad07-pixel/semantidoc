"""Noms lisibles des catégories arXiv (les codes restent stockés dans MongoDB)."""

LIBELLES = {
    "cs.AI": "Intelligence artificielle",
    "cs.LG": "Apprentissage automatique",
    "cs.CL": "Traitement du langage naturel",
    "cs.CV": "Vision par ordinateur",
    "cs.DB": "Bases de données",
    "cs.IR": "Recherche d'information",
    "cs.RO": "Robotique",
    "cs.SE": "Génie logiciel",
    "cs.GR": "Infographie",
    "cs.CR": "Cryptographie et sécurité",
    "cs.HC": "Interaction homme-machine",
    "cs.DC": "Calcul distribué",
    "cs.CY": "Informatique et société",
    "cs.NE": "Calcul neuronal et évolutif",
    "cs.MA": "Systèmes multi-agents",
    "cs.SI": "Réseaux sociaux et d'information",
    "cs.PL": "Langages de programmation",
    "cs.DS": "Structures de données et algorithmes",
    "cs.DL": "Bibliothèques numériques",
    "cs.CE": "Calcul scientifique",
    "cs.SD": "Son et audio",
    "cs.MM": "Multimédia",
    "cs.AR": "Architecture des ordinateurs",
    "cs.NI": "Réseaux et Internet",
    "cs.LO": "Logique en informatique",
    "cs.IT": "Théorie de l'information",
    "cs.SY": "Systèmes et contrôle",
    "cs.NA": "Analyse numérique",
    "cs.GT": "Théorie des jeux",
    "cs.CC": "Complexité algorithmique",
    "cs.DM": "Mathématiques discrètes",
    "cs.ET": "Technologies émergentes",
    "cs.OS": "Systèmes d'exploitation",
    "cs.PF": "Performance des systèmes",
    "eess.IV": "Traitement d'images et de vidéos",
    "eess.AS": "Traitement audio et parole",
    "eess.SP": "Traitement du signal",
    "eess.SY": "Systèmes et contrôle",
    "stat.ML": "Apprentissage statistique",
    "math.OC": "Optimisation et contrôle",
}


def libelle(code):
    """Retourne 'Nom lisible (code)'. Si le code est inconnu, retourne le code."""
    nom = LIBELLES.get(code)
    return f"{nom} ({code})" if nom else code