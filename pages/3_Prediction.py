import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.title("3. Prédiction avec un modèle")

modele_fichier = st.file_uploader("Téléversez votre modèle .pkl", type="pkl")

if modele_fichier is not None:
    modele = joblib.load(modele_fichier)
    st.success("Modèle chargé avec succès!")

    try:
        nb_colonnes = modele.n_features_in_
        st.info(f"Le modèle a été entraîné avec **{nb_colonnes} colonnes**.")

        valeurs = []
        for i in range(nb_colonnes):
            valeur = st.number_input(f"Valeur {i+1}", value=0.0)
            valeurs.append(valeur)

        if st.button("Faire une prédiction"):
            valeurs_array = np.array([valeurs])
            prediction = modele.predict(valeurs_array)
            st.success(f"Résultat de la prédiction : **{prediction[0]}**")

    except Exception as e:
        st.error(f"Erreur lors de la prédiction : {e}")

