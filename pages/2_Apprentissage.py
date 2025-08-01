import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, mean_squared_error, r2_score

st.title("2. Entraînement de Modèles")

fichier = st.file_uploader("Re-téléversez un fichier pour entraînement", type="csv")

if fichier is not None:
    donnees = pd.read_csv(fichier)
    st.dataframe(donnees.head())

    cible = st.selectbox("Choisissez la variable cible (output)", donnees.columns)

    X = donnees.drop(columns=[cible])
    y = donnees[cible]

    #convertion pour int, pour pas avoir un probleme de type.
    if y.dtype == float and all(y.dropna() == y.dropna().astype(int)):
        y = y.astype(int)

    # Détecter le type de problème
    if y.dtype == object:
        type_probleme = "Classification"
    elif np.issubdtype(y.dtype, np.integer) and y.nunique() <= 10:
        type_probleme = "Classification"
    else:
        type_probleme = "Régression"

    st.info(f"Problème détecté automatiquement : **{type_probleme}**")

    normalisation = st.selectbox("Méthode de normalisation", ["Aucune", "Standard", "MinMax", "Normalizer"])

    # Type de Normalisation
    if normalisation == "Standard":
        X = StandardScaler().fit_transform(X)
    elif normalisation == "MinMax":
        X = MinMaxScaler().fit_transform(X)
    elif normalisation == "Normalizer":
        X = Normalizer().fit_transform(X)

    # Séparation 
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

    # Choix des modèles
    if type_probleme == "Classification":
        modeles = {
            "Régression Logistique": LogisticRegression(max_iter=500),
            "Arbre de Décision": DecisionTreeClassifier(),
            "Forêt Aléatoire": RandomForestClassifier(),
            "Naive Bayes": GaussianNB()
        }
    else:
        modeles = {
            "Régression Linéaire": LinearRegression(),
            "Arbre de Régression": DecisionTreeRegressor(),
            "Forêt Aléatoire": RandomForestRegressor(),
            "Régression Ridge": LinearRegression()
        }

    #Entraînement et affichage
    for nom, modele in modeles.items():
        try:
            modele.fit(X_train, y_train)
            y_pred = modele.predict(X_test)

            st.subheader(nom)

            if type_probleme == "Classification":
                rapport = classification_report(y_test, y_pred, output_dict=True)
                st.write(pd.DataFrame(rapport).transpose())
            else:
                st.write("MAE :", mean_squared_error(y_test, y_pred))
                st.write("R² :", r2_score(y_test, y_pred))

        except Exception as e:
            st.warning(f"Erreur avec le modèle **{nom}** : {e}")
