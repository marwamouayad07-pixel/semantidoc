import html
import time

import pandas as pd
import streamlit as st
from pymongo.errors import PyMongoError
from sentence_transformers import SentenceTransformer

from scripts import requetes
from scripts.libelles import LIBELLES, libelle
from scripts.recherche_motscles import creer_index_texte, recherche_motscles
from scripts.recherche_semantique import (
    MODELE,
    charger_vecteurs,
    recherche_semantique,
)

st.set_page_config(page_title="SemantiDoc", page_icon="🔎", layout="wide")

CSS = """<style>
.block-container{padding-top:2rem;max-width:1250px}
.hero{padding:30px 34px;border-radius:18px;margin-bottom:22px;color:#fff;
background:linear-gradient(135deg,#1e3a8a 0%,#4f46e5 55%,#7c3aed 100%)}
.hero h1{margin:0;font-size:2.3rem;color:#fff !important;padding:0}
.hero p{margin:8px 0 0;opacity:.92;font-size:1.02rem}
.col-title{display:flex;justify-content:space-between;align-items:center;
padding:10px 14px;border-left:5px solid;border-radius:8px;background:#f5f6fa;
font-weight:700;font-size:1.05rem;margin-bottom:4px}
.col-title .temps{font-weight:500;font-size:.8rem;color:#6b7280}
.col-sub{color:#6b7280;font-size:.85rem;margin:0 0 14px 4px}
.card{border:1px solid #e5e7eb;border-radius:14px;padding:14px 16px;margin-bottom:12px;
background:#fff;box-shadow:0 1px 3px rgba(0,0,0,.05)}
.card:hover{box-shadow:0 4px 14px rgba(79,70,229,.15)}
.rank{display:inline-block;min-width:26px;height:26px;line-height:26px;text-align:center;
border-radius:50%;color:#fff;font-weight:700;font-size:.85rem;margin-right:8px}
.titre{font-weight:650;font-size:1rem;color:#111827}
.pill{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.75rem;
font-weight:600;background:#eef2ff;color:#4338ca;margin-top:8px}
.extrait{color:#4b5563;font-size:.86rem;margin:8px 0 10px;line-height:1.45}
.bar{height:6px;border-radius:4px;background:#e5e7eb;overflow:hidden}
.bar>div{height:100%;border-radius:4px}
.meta{display:flex;justify-content:space-between;font-size:.78rem;color:#6b7280;margin-top:6px}
.meta a{color:#4f46e5;text-decoration:none;font-weight:600}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)

COULEUR_MOTS = "#f59e0b"
COULEUR_SEM = "#4f46e5"
EXEMPLES = [
    "how does compressing vectors affect search quality",
    "moving old SQL systems to a distributed platform",
    "searching with several embeddings per item",
    "retrieval augmented generation for question answering",
]


@st.cache_resource
def charger_modele():
    return SentenceTransformer(MODELE)


@st.cache_resource
def charger_base():
    creer_index_texte()
    return charger_vecteurs()


def carte(rang, r, couleur, pct, libelle_score):
    """Construit la carte HTML d'un résultat (texte échappé par sécurité)."""
    titre = html.escape(r["titre"])
    extrait = html.escape(r.get("contenu", "")[:230]) + "…"
    url = r.get("metadata", {}).get("url", "")
    lien = ""
    if url.startswith("http"):
        lien = f'<a href="{html.escape(url)}" target="_blank">Voir sur arXiv ↗</a>'
    return "".join([
        '<div class="card">',
        f'<span class="rank" style="background:{couleur}">{rang}</span>',
        f'<span class="titre">{titre}</span><br>',
        f'<span class="pill">{html.escape(libelle(r["categorie"]))}</span>',
        f'<div class="extrait">{extrait}</div>',
        f'<div class="bar"><div style="width:{pct:.0f}%;background:{couleur}"></div></div>',
        f'<div class="meta"><span>{libelle_score}</span>{lien}</div>',
        '</div>',
    ])


def afficher(res, mode, couleur, ms, titre, sous_titre, vide):
    st.markdown(
        f'<div class="col-title" style="border-color:{couleur}"><span>{titre}</span>'
        f'<span class="temps">{ms:.0f} ms</span></div>'
        f'<p class="col-sub">{sous_titre}</p>',
        unsafe_allow_html=True,
    )
    if not res:
        st.info(vide)
        return
    maxi = max(r["score"] for r in res) or 1
    for i, r in enumerate(res, 1):
        if mode == "mots":
            pct, lib = r["score"] / maxi * 100, f"Score de pertinence : {r['score']:.2f}"
        else:
            pct, lib = max(0, r["score"]) * 100, f"Similarité cosinus : {r['score']:.2f}"
        st.markdown(carte(i, r, couleur, pct, lib), unsafe_allow_html=True)


def declencher_recherche():
    st.session_state["auto"] = True


def choisir(exemple):
    st.session_state["requete"] = exemple
    st.session_state["auto"] = True


def ids_filtres(filtre):
    """Identifiants des documents qui respectent le filtre (requête MongoDB)."""
    return {d["_id"] for d in requetes.db.documents.find(filtre, {"_id": 1})}


def lister_documents():
    return list(requetes.db.documents.find(
        {}, {"titre": 1, "contenu": 1, "metadata.arxiv_id": 1}
    ).sort("titre", 1))


# =====================================================================
# Onglet 1 : Recherche
# =====================================================================
def onglet_recherche(modele, docs, matrice, nb, seuil, categorie, tag):
    champ, bouton = st.columns([5, 1])
    with champ:
        requete = st.text_input(
            "Question", key="requete", on_change=declencher_recherche,
            placeholder="Décris ce que tu cherches, avec tes propres mots…",
            label_visibility="collapsed",
        )
    with bouton:
        lancer = st.button("Rechercher", type="primary", use_container_width=True)

    st.caption("Essaie une de ces questions :")
    cols = st.columns(len(EXEMPLES))
    for col, ex in zip(cols, EXEMPLES):
        col.button(ex, on_click=choisir, args=(ex,), use_container_width=True)

    if not (lancer or st.session_state.pop("auto", False)):
        return

    requete = requete.strip()
    # Validation de la saisie
    if not requete:
        st.warning("Écris une question avant de lancer la recherche.")
        return
    if len(requete) > 300:
        st.warning("La question est trop longue (300 caractères maximum).")
        return

    # Filtre MongoDB (catégorie et/ou tag)
    filtre = {}
    if categorie != "Toutes":
        filtre["categorie"] = categorie
    if tag != "Tous":
        filtre["tags"] = tag

    try:
        autorises = ids_filtres(filtre)
        indices = [i for i, d in enumerate(docs) if d["_id"] in autorises]
        if not indices:
            st.warning("Aucun document ne correspond à ce filtre.")
            return
        docs_f = [docs[i] for i in indices]
        matrice_f = matrice[indices]

        t0 = time.perf_counter()
        res_mots = recherche_motscles(requete, limite=nb, filtre=filtre)
        ms_mots = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        res_sem = recherche_semantique(requete, modele, docs_f, matrice_f, limite=nb)
        ms_sem = (time.perf_counter() - t0) * 1000
    except PyMongoError as erreur:
        st.error(f"Erreur MongoDB : {erreur}")
        return

    # Seuil minimal de similarité
    res_sem = [r for r in res_sem if r["score"] >= seuil]

    st.markdown("---")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        afficher(res_mots, "mots", COULEUR_MOTS, ms_mots,
                 "Recherche par mots-clés", "Index textuel MongoDB ($text)",
                 "Aucun résultat : aucun document ne contient ces mots.")
    with col2:
        afficher(res_sem, "sem", COULEUR_SEM, ms_sem,
                 "Recherche sémantique", "Embeddings + similarité cosinus (NumPy)",
                 "Aucun résultat au-dessus du seuil de similarité choisi.")


# =====================================================================
# Onglet 2 : Statistiques (agrégations MongoDB)
# =====================================================================
def onglet_stats():
    try:
        cats = requetes.stats_par_categorie()
        tags = requetes.tags_frequents(10)
    except PyMongoError as erreur:
        st.error(f"Erreur MongoDB : {erreur}")
        return

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Documents par catégorie")
        st.caption("Agrégation : $group + $sum + $avg")
        df = pd.DataFrame(cats)
        df["catégorie"] = df["_id"].map(libelle)
        df["mots_moyen"] = df["mots_moyen"].round(0).astype(int)
        st.bar_chart(df.set_index("catégorie")["total"])
        st.dataframe(
            df[["catégorie", "total", "mots_moyen"]].rename(
                columns={"total": "documents", "mots_moyen": "mots (moyenne)"}),
            use_container_width=True, hide_index=True,
        )
    with c2:
        st.subheader("Tags les plus fréquents")
        st.caption("Agrégation : $unwind (tableau) + $group + $sort + $limit")
        dft = pd.DataFrame(tags)
        dft["tag"] = dft["_id"].map(libelle)
        dft = dft.rename(columns={"n": "occurrences"})
        st.bar_chart(dft.set_index("tag")["occurrences"])
        st.dataframe(dft[["tag", "occurrences"]],
                     use_container_width=True, hide_index=True)


# =====================================================================
# Onglet 3 : Gestion (ajout, modification, suppression)
# =====================================================================
def onglet_gestion(modele, categories):
    action = st.radio("Action", ["Ajouter", "Modifier", "Supprimer"], horizontal=True)

    if action == "Ajouter":
        with st.form("form_ajout"):
            titre = st.text_input("Titre")
            contenu = st.text_area("Contenu (résumé du document)", height=160)
            categorie = st.selectbox("Catégorie", categories, format_func=libelle)
            tags = st.text_input(
                "Tags (codes séparés par des virgules)",
                placeholder="cs.AI, cs.IR",
                help="Exemples : cs.AI (IA), cs.DB (bases de données), cs.IR (recherche d'information)",
            )
            envoyer = st.form_submit_button("Ajouter le document", type="primary")
        if envoyer:
            try:
                ident = requetes.ajouter_document(
                    titre, contenu, categorie, tags.split(","), modele)
                charger_base.clear()          # on recharge les vecteurs au prochain affichage
                st.success(f"Document ajouté (identifiant : {ident}).")
            except ValueError as erreur:
                st.error(str(erreur))
            except PyMongoError as erreur:
                st.error(f"Erreur MongoDB : {erreur}")
        return

    try:
        liste = lister_documents()
    except PyMongoError as erreur:
        st.error(f"Erreur MongoDB : {erreur}")
        return
    if not liste:
        st.info("La collection est vide.")
        return

    choix = st.selectbox(
        "Document", range(len(liste)),
        format_func=lambda i: liste[i]["titre"][:100],
    )
    doc = liste[choix]
    arxiv_id = doc["metadata"]["arxiv_id"]

    if action == "Modifier":
        nouveau = st.text_area("Nouveau contenu", value=doc["contenu"],
                               height=200, key=f"contenu_{arxiv_id}")
        if st.button("Enregistrer et recalculer l'embedding", type="primary"):
            try:
                requetes.modifier_document(arxiv_id, nouveau, modele)
                charger_base.clear()
                st.success("Document modifié et embedding recalculé.")
            except (ValueError, LookupError) as erreur:
                st.error(str(erreur))
            except PyMongoError as erreur:
                st.error(f"Erreur MongoDB : {erreur}")

    else:  # Supprimer
        st.warning(f"Tu vas supprimer : {doc['titre']}")
        confirme = st.checkbox("Je confirme la suppression")
        if st.button("Supprimer", disabled=not confirme):
            try:
                n = requetes.supprimer_document(arxiv_id)
                charger_base.clear()
                st.success("Document supprimé." if n else "Aucun document supprimé.")
            except PyMongoError as erreur:
                st.error(f"Erreur MongoDB : {erreur}")


# =====================================================================
# Page principale
# =====================================================================
st.markdown(
    '<div class="hero"><h1>SemantiDoc</h1>'
    "<p>Moteur de recherche documentaire : comparez la recherche par mots-clés "
    "et la recherche sémantique, propulsées par MongoDB et l'IA.</p></div>",
    unsafe_allow_html=True,
)

try:
    modele = charger_modele()
    docs, matrice = charger_base()
    tags_dispo = [t["_id"] for t in requetes.tags_frequents(30)]
except PyMongoError as erreur:
    st.error(f"Connexion à MongoDB impossible : {erreur}")
    st.stop()

if len(docs) == 0:
    st.warning("Aucun embedding trouvé. Lance d'abord scripts/generer_embeddings.py")
    st.stop()

categories = sorted({d["categorie"] for d in docs})

# ---------- Barre latérale ----------
st.sidebar.markdown("### Corpus")
st.sidebar.metric("Documents indexés", len(docs))
st.sidebar.metric("Catégories", len(categories))
st.sidebar.markdown("### Paramètres de recherche")
nb = st.sidebar.slider("Nombre de résultats", 1, 10, 5)
seuil = st.sidebar.slider("Seuil minimal de similarité", 0.0, 0.6, 0.20, 0.01)
categorie = st.sidebar.selectbox(
    "Catégorie", ["Toutes"] + categories, format_func=libelle)
tag = st.sidebar.selectbox(
    "Tag (domaine secondaire)", ["Tous"] + tags_dispo, format_func=libelle)
st.sidebar.caption(f"Modèle d'embeddings : {MODELE}")

with st.sidebar.expander("Légende des codes arXiv"):
    codes = sorted(set(categories) | set(tags_dispo))
    st.markdown("\n".join(
        f"- **{c}** : {LIBELLES.get(c, 'autre domaine')}" for c in codes))

tab1, tab2, tab3 = st.tabs(["🔎 Recherche", "📊 Statistiques", "🛠️ Gestion"])
with tab1:
    onglet_recherche(modele, docs, matrice, nb, seuil, categorie, tag)
with tab2:
    onglet_stats()
with tab3:
    onglet_gestion(modele, categories)