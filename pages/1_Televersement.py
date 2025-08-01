import streamlit as st
import pandas as pd

st.title("1. Téléversement de fichier")

fichier = st.file_uploader("Choisissez un fichier CSV", type="csv")

if fichier is not None:
    with st.spinner("Chargement du fichier..."):
        donnees = pd.read_csv(fichier)
        st.success("Fichier chargé avec succès!")
        st.dataframe(donnees.head())
