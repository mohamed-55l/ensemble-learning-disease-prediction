# Ensemble Learning pour la prédiction de maladies

Projet 2 du module **4IET_MLA** : étude comparative de **15 variantes d'ensemble** (Bagging, Boosting, Stacking) sur **16 jeux de données médicaux**, en reproduisant et en analysant l'article :

> P. Mahajan, S. Uddin, F. Hajati, M. A. Moni, E. Gide. *A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets.* Health and Technology 14, 597–613 (2024). [doi:10.1007/s12553-024-00835-w](https://doi.org/10.1007/s12553-024-00835-w) (PDF dans `docs/`)

## Structure

```
├── data/raw/            # un CSV par jeu de données : Dxx_nom.csv (colonne cible = "target")
├── docs/                # article de référence
├── notebooks/           # un notebook par jeu : Dxx_nom.ipynb (+ comparaison globale)
├── results/             # Dxx_results.csv + figures/ (générés par les notebooks)
├── src/                 # code PARTAGÉ (ne pas modifier sans prévenir le groupe)
│   ├── ensemble_models.py   # les 15 variantes + grilles d'hyperparamètres
│   ├── evaluation.py        # protocole : split, GridSearchCV, 6 métriques
│   ├── paper_results.py     # résultats publiés dans l'article (Tables 3, 9, 11)
│   └── plots.py             # figures communes
├── GUIDE_GROUPE.md      # organisation du travail et workflow Git
└── requirements.txt
```

## Les 16 jeux de données (Table 2 de l'article)

| ID | Jeu de données | Maladie | Source | Instances |
|---|---|---|---|---|
| D1 | [Heart Disease Dataset (Comprehensive)](https://www.kaggle.com/datasets/sid321axn/heart-statlog-cleveland-hungary-final) | Cœur | Kaggle | 1190 |
| D2 | [Health care: Heart attack possibility](https://www.kaggle.com/datasets/nareshbhat/health-care-data-set-on-heart-attack-possibility) | Cœur | Kaggle | 303 |
| D3 | [Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) | Cœur | Kaggle | 1025 |
| D4 | [Heart Failure Prediction](https://www.kaggle.com/datasets/andrewmvd/heart-failure-clinical-data) | Cœur | Kaggle | 299 |
| D5 | [Liver Disorders](https://archive.ics.uci.edu/dataset/60/liver+disorders) | Foie | UCI | 345 |
| D6 | [Indian Liver Patient Dataset](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset) | Foie | UCI | 583 |
| D7 | [COVID-19 Effect on Liver Cancer](https://www.kaggle.com/datasets/fedesoriano/covid19-effect-on-liver-cancer-prediction-dataset) | Foie | Kaggle | 450 |
| D8 | [Early-stage diabetes risk prediction](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset) | Diabète | UCI | 520 |
| D9 | [Diabetes prediction (KNN)](https://www.kaggle.com/datasets/abdallamahgoub/diabetes) | Diabète | Kaggle | 768 |
| D10 | [Diabetes Dataset 2019](https://www.kaggle.com/datasets/tigganeha4/diabetes-dataset-2019) | Diabète | Kaggle | 952 |
| D11 | [Diabetic Retinopathy Debrecen](https://archive.ics.uci.edu/dataset/329/diabetic+retinopathy+debrecen) | Diabète | UCI | 1151 |
| D12 | [Chronic Kidney Dataset](https://www.kaggle.com/datasets/mansoordaku/ckdisease) | Rein | Kaggle | 400 |
| D13 | [Chronic Kidney Disease](https://www.kaggle.com/datasets/abhia1999/chronic-kidney-disease) | Rein | Kaggle | 400 |
| D14 | [Kidney Stone Dataset](https://www.kaggle.com/datasets/harshghadiya/kidneystone) | Rein | Kaggle | 90 |
| D15 | [Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) (métadonnées) | Peau | Kaggle | 10015 |
| D16 | [Dermatology](https://archive.ics.uci.edu/dataset/33/dermatology) | Peau | UCI | 366 |

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac : source .venv/bin/activate)
pip install -r requirements.txt
```

Puis ouvrir un notebook (VS Code, ou `jupyter notebook`) avec le noyau `.venv`.

> **Windows :** `scikit-learn` est fixé à 1.6.1, car *Smart App Control* bloque une DLL de la version 1.10 (`ImportError: DLL load failed ... stratégie de contrôle d'application`).

## Protocole expérimental (commun aux 16 jeux)

- Séparation **stratifiée 80 % / 20 %** (`random_state = 42`) : le test ne sert qu'à l'évaluation finale.
- **Normalisation** (`StandardScaler`) dans un `Pipeline`, donc sans fuite de données.
- **GridSearchCV, validation croisée stratifiée 5 folds** sur le train (comme dans l'article), critère F1.
- **6 mesures** sur le test : Accuracy, Precision, Recall, F1, AUC, AUPRC, plus les matrices de confusion. Pour D15 et D16 (multiclasse), moyennes pondérées.
- Comparaison systématique avec les valeurs publiées (`src/paper_results.py`).
