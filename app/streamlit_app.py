"""Démo : streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.compliance import FR, depuis_resultat_yolo, evaluer  # noqa: E402

MODEL = Path(__file__).resolve().parent.parent / "models" / "ppe_yolo11n.pt"
st.set_page_config(page_title="Contrôle EPI chantier", page_icon="🦺", layout="wide")
st.title("🦺 Contrôle des équipements de protection sur chantier")
st.caption("YOLO11n fine-tuné sur 12 classes : casque, gilet, gants, lunettes, chaussures et leur absence, personne, chariot élévateur.")


@st.cache_resource
def load():
    from ultralytics import YOLO

    return YOLO(MODEL)


conf = st.sidebar.slider("Seuil de confiance", 0.1, 0.9, 0.4, 0.05)
fichier = st.file_uploader("Photo de chantier", type=["jpg", "jpeg", "png"])
if fichier:
    img = Image.open(fichier).convert("RGB")
    res = load().predict(img, conf=conf, verbose=False)[0]
    rapport = evaluer(depuis_resultat_yolo(res), seuil=conf)
    col1, col2 = st.columns([3, 2])
    col1.image(res.plot()[:, :, ::-1], caption="Détections", use_container_width=True)
    couleur = {"CONFORME": "green", "À VÉRIFIER": "orange", "NON CONFORME": "red"}[rapport.statut]
    col2.markdown(f"### Statut : :{couleur}[{rapport.statut}]")
    col2.metric("Personnes détectées", rapport.personnes)
    for a in rapport.alertes:
        col2.write(a)
    if rapport.comptes:
        col2.dataframe({"objet": [FR.get(k, k) for k in rapport.comptes], "nombre": list(rapport.comptes.values())},
                       hide_index=True)
