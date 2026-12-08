import html
import time

import streamlit as st
from pymongo.errors import PyMongoError
from sentence_transformers import SentenceTransformer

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


def carte(rang, r, couleur, pct, libelle):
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
        f'<span class="pill">{html.escape(r["categorie"])}</span>',
        f'<div class="extrait">{extrait}</div>',
        f'<div class="bar"><div style="width:{pct:.0f}%;background:{couleur}"></div></div>',
        f'<div class="meta"><span>{libelle}</span>{lien}</div>',
        '</div>',
    ])


def afficher(res, mode, couleur, ms, titre, sous_titre):
    st.markdown(
        f'<div class="col-title" style="border-color:{couleur}"><span>{titre}</span>'
        f'<span class="temps">{ms:.0f} ms</span></div>'
        f'<p class="col-sub">{sous_titre}</p>',
        unsafe_allow_html=True,
    )
    if not res:
        st.info("Aucun résultat : aucun document ne contient ces mots.")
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


# ---------- En-tête ----------
st.markdown(
    '<div class="hero"><h1>SemantiDoc</h1>'
    "<p>Moteur de recherche documentaire : comparez la recherche par mots-clés "
    "et la recherche sémantique, propulsées par MongoDB et l'IA.</p></div>",
    unsafe_allow_html=True,
)

try:
    modele = charger_modele()
    docs, matrice = charger_base()
except PyMongoError as erreur:
    st.error(f"Connexion à MongoDB impossible : {erreur}")
    st.stop()

if len(docs) == 0:
    st.warning("Aucun embedding trouvé. Lance d'abord scripts/generer_embeddings.py")
    st.stop()

# ---------- Barre latérale ----------
nb_categories = len({d["categorie"] for d in docs})
st.sidebar.markdown("### Corpus")
st.sidebar.metric("Documents indexés", len(docs))
st.sidebar.metric("Catégories", nb_categories)
st.sidebar.markdown("### Paramètres")
nb = st.sidebar.slider("Nombre de résultats", 1, 10, 5)
st.sidebar.caption(f"Modèle d'embeddings : {MODELE}")

# ---------- Recherche ----------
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

if lancer or st.session_state.pop("auto", False):
    requete = requete.strip()

    # Validation de la saisie
    if not requete:
        st.warning("Écris une question avant de lancer la recherche.")
        st.stop()
    if len(requete) > 300:
        st.warning("La question est trop longue (300 caractères maximum).")
        st.stop()

    try:
        t0 = time.perf_counter()
        res_mots = recherche_motscles(requete, limite=nb)
        ms_mots = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        res_sem = recherche_semantique(requete, modele, docs, matrice, limite=nb)
        ms_sem = (time.perf_counter() - t0) * 1000
    except PyMongoError as erreur:
        st.error(f"Erreur MongoDB : {erreur}")
        st.stop()

    st.markdown("---")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        afficher(res_mots, "mots", COULEUR_MOTS, ms_mots,
                 "Recherche par mots-clés", "Index textuel MongoDB ($text)")
    with col2:
        afficher(res_sem, "sem", COULEUR_SEM, ms_sem,
                 "Recherche sémantique", "Embeddings + similarité cosinus (NumPy)")