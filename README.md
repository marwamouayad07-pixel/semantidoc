# SemantiDoc : moteur de recherche sémantique de documents

Projet P12 du module « Bases de données NoSQL » (Faculté Polydisciplinaire de Khouribga).

SemantiDoc permet de retrouver des documents techniques selon le **sens** d'une question,
en complément de la recherche classique par mots-clés. Les documents, leurs métadonnées et
leurs vecteurs (embeddings) sont stockés dans **MongoDB**.

## Architecture

```
Documents (arXiv) → préparation → embeddings → MongoDB → similarité cosinus (NumPy) → interface Streamlit
```

| Composant | Technologie |
|---|---|
| Base de données | MongoDB (collection `documents`) |
| Recherche par mots-clés | Index textuel MongoDB (`$text`) |
| Recherche sémantique | Sentence Transformers (`all-MiniLM-L6-v2`) + NumPy |
| Interface | Streamlit |
| Connexion | PyMongo |

## Prérequis

- Python 3.12
- MongoDB Community Server lancé en local (port 27017)
- Environ 1 Go d'espace disque (PyTorch et le modèle d'embeddings)

## Installation

```bash
git clone git clone https://github.com/marwamouayad07-pixel/semantidoc.git
cd semantidoc
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac / Linux
pip install -r requirements.txt
```

## Configuration

Copier le modèle de configuration puis l'adapter si besoin :

```bash
copy .env.example .env         # Windows
# cp .env.example .env         # Mac / Linux
```

Contenu du fichier `.env` :

```
MONGO_URI=mongodb://localhost:27017
DB_NAME=semantidoc
```

Le fichier `.env` n'est jamais publié (il figure dans `.gitignore`).

## Exécution (dans cet ordre)

```bash
python test_connexion.py             # 1. vérifier la connexion à MongoDB
python scripts/collecter_corpus.py   # 2. (optionnel) télécharger de nouveaux résumés arXiv
python scripts/importer_mongo.py     # 3. importer data/corpus.json dans MongoDB (+ index)
python scripts/generer_embeddings.py # 4. calculer et stocker les embeddings
streamlit run app.py                 # 5. lancer l'interface sur http://localhost:8501
```

Le corpus fourni (`data/corpus.json`, 110 résumés d'articles scientifiques arXiv) permet de
passer directement de l'étape 1 à l'étape 3.

Comparaison sur 10 questions :

```bash
python -m scripts.tests_questions
```

## Structure du projet

```
semantidoc/
├── app.py                      # interface Streamlit (Recherche, Statistiques, Gestion)
├── data/corpus.json            # corpus de 110 documents
├── scripts/
│   ├── collecter_corpus.py     # collecte via l'API arXiv
│   ├── importer_mongo.py       # import + création des index
│   ├── generer_embeddings.py   # vectorisation des documents
│   ├── recherche_motscles.py   # recherche par index textuel ($text)
│   ├── recherche_semantique.py # similarité cosinus (NumPy)
│   ├── requetes.py             # filtres, agrégations, CRUD
│   ├── libelles.py             # noms lisibles des catégories
│   └── tests_questions.py      # comparaison sur 10 questions
├── .streamlit/config.toml      # thème de l'interface
├── .env.example                # modèle de configuration
└── requirements.txt
```

## Modèle de données

Collection `documents` :

```json
{
  "titre": "...",
  "contenu": "...",
  "categorie": "cs.DB",
  "tags": ["cs.DB", "cs.IR"],
  "metadata": {
    "arxiv_id": "...", "auteurs": ["..."], "date": "2026-12-03",
    "langue": "en", "url": "...", "nb_mots": 203
  },
  "embedding": [0.0123, "... 384 valeurs"],
  "modele_embedding": "all-MiniLM-L6-v2"
}
```
## Données

Le corpus (`data/corpus.json`, 110 documents) est composé de résumés d'articles
scientifiques collectés via l'API publique d'arXiv (https://export.arxiv.org/api).
Les métadonnées arXiv sont diffusées sous licence CC0 1.0
(https://info.arxiv.org/help/api/tou.html). Seuls les titres, résumés, auteurs et
identifiants sont utilisés, pas les textes complets.

Thank you to arXiv for use of its open access interoperability.
Fonctionnalités MongoDB exploitées : documents imbriqués (`metadata`), tableaux (`tags`),
index textuel pondéré, index unique (`metadata.arxiv_id`), agrégations (`$group`, `$unwind`).

## Résultats

Sur 10 questions de test, la recherche sémantique retrouve l'article attendu dans le top 5
dans 10 cas sur 10 (8 au premier rang), contre 7 sur 10 (5 au premier rang) pour la recherche
par mots-clés.

## Utilisation de l'IA

Un assistant d'IA générative (Claude) a été utilisé comme aide à la compréhension, à la
génération de code et au débogage. Tout le code a été relu, testé et compris par les auteurs.

## Auteurs

- Marwa Mouayad 
- Fatimaezzahraa Moumni