# TP Streamlit et Machine Learning — Bank Marketing

Application web interactive d'analyse et de prédiction des souscriptions à un dépôt
bancaire à terme (jeu de données *Bank Marketing*, UCI Machine Learning Repository).

## Structure

```
TP_BankMarketing/
├── app.py               # application Streamlit (6 pages)
├── bank_ml.py           # classes BankDataset, DataVisualizer, BankModel (bonus POO)
├── data/bank-full.csv   # jeu de données (séparateur ;)
├── requirements.txt
└── README.md
```

## Installation et lancement

```bash
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre sur http://localhost:8501.

## Pages

| Page | Contenu |
|---|---|
| Accueil | titre, nombre de clients (45 211), variables retenues (8), taux de souscription |
| Données | import CSV, 10 premières lignes, dimensions, statistiques, valeurs manquantes, filtre âge |
| Visualisation | camembert des souscriptions, histogramme des âges, taux par profession, boxplot du solde |
| Apprentissage | choix du modèle (régression logistique / arbre / forêt), hyperparamètre (C / max_depth / n_estimators), option de pondération des classes, entraînement |
| Évaluation | Accuracy, Precision, Recall, F1, matrice de confusion, comparaison graphique, validation croisée |
| Prédiction | formulaire client → classe prédite et probabilité de souscription |

Les modèles entraînés sont conservés dans `st.session_state` pendant la navigation.
