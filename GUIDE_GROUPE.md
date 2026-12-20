# 📘 Guide l groupe (5 personnes)

## 👥 1. T9assim les datasets

| 👤 Chkoun | Datasets |
|---|---|
| Membre 1 | D1, D2, D3 |
| Membre 2 | D4, D5, D6 |
| Membre 3 | D7, D8, D9, D10 |
| **Membre 4** | **D11 ✅, D12, D13** |
| Membre 5 | D14, D15, D16 (D15 w D16 multiclasse) |

✏️ Baddlou l asami w t9assim 7asb ma ttafa9tou.

## 🧩 2. Kifech ta3mel notebook mte3ek (5 étapes)

1. 📥 **Telechargi l dataset** (les liens fel `README.md`). Kaggle yest7a99 compte (gratuit).
2. 🧹 **7ottou fi `data/raw/`** b esm `Dxx_nom.csv`, w **sammi colonne l cible `target`** (0/1, wala les classes ken multiclasse).
3. 📋 **Copy notebook `notebooks/D11_diabetic_retinopathy.ipynb`** w sammih `Dxx_nom.ipynb`.
4. ✏️ **Baddel:** `DATASET_ID`, `DATA_PATH`, tableau mta3 les variables, w **les interprétations** (houma elli ykhallou l note tetla3 📈).
5. ▶️ **Lanci kol chay** (*Run All*). Ya5la9 `results/Dxx_results.csv` w les figures.

⚠️ **Ma tbaddlouch `src/`** (les modèles w l protocole) bla ma t9oulou lel groupe, sinon les résultats ywalliw mouch comparables.

💡 Ken dataset fih **texte** (par exemple "yes"/"no", "male"/"female"), lezem t7awlou ar9am 9bal (`map`, `pd.get_dummies`), w ken fih **valeurs manquantes**, 3abbihom (médiane). Ikteb fel notebook chnowa 3malt w 3lech.

## 🐙 3. Git: kifech te5dem m3a l groupe

### Marra loula bark
```bash
git clone https://github.com/<owner>/<repo>.git
cd <repo>
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Kol marra te5dem
```bash
git pull                              # 1. jib a5er version 9bal ma tebda
# ... te5dem 3la notebook mte3ek ...
git add notebooks/D05_* data/raw/D05_* results/D05_* results/figures/D05_*
git commit -m "D05 : notebook Liver Disorders"
git pull                              # 2. jib 5edmet s7abek 9bal l push
git push                              # 3. ab3ath 5edmtek
```

✅ **Kol wa7ed ya5dem ken 3la fichiers mte3ou** (`D05_*`), donc ma ykounch conflit.
❌ **Ma ta3mlouch `git add .`** ken mouch mét'akked, bech ma tab3athch fichiers mta3 s7abek mbaddlin.

## 🧠 4. Les concepts l lezem tfehmouhom

| Famille | Kifech te5dem | Chnowa tsalla7 |
|---|---|---|
| 🌳🌳 **Bagging** | Barcha arbres **en parallèle**, kol wa7ed 3la partie mel data, w ba3d **vote** | **Variance** (overfitting) |
| 🪜 **Boosting** | Arbres **wa7ed ba3d wa7ed**, kol wa7ed yesalla7 ghaltat elli 9ablou | **Biais** (underfitting) |
| 🧑‍⚖️ **Stacking** | Modèles **mo5talfin** w **méta-modèle** yet3allem kifech ylemmhom | Ya5ou l a7sen men kol modèle |

| Métrique | Ma3neha |
|---|---|
| ✅ Accuracy | % elli s7a7 men kol chay |
| 🎯 Precision | Men elli 9olna 3lihom malades, 9adech s7i7 malades |
| 🔍 Recall | Men l malades l 7a9i9iyin, 9adech l9inehom (⚠️ l a7sen fel médecine) |
| ⚖️ F1 | Équilibre bin Precision w Recall |
| 📈 AUC | 9odret l modèle yfar9 bin l classes (0.5 = hasard, 1 = parfait) |
| 📉 AUPRC | Kima AUC ama a7sen ki les classes mouch mta3adlin |

## 🗣️ 5. As2la yes2alha l prof

1. Far9 bin Bagging w Boosting? 👉 parallèle/variance vs séquentiel/biais
2. 3lech Stacking houwa l a7sen fel article? 👉 ylemm modèles mo5talfin elli ghaltathom mouch nafs'ha
3. 3lech split train/test **w** CV? 👉 CV bech nchoufou a7sen hyperparamètres, test bech n9isou l performance b nzaha
4. Chnowa *data leakage* w kifech tjanbtouh? 👉 Pipeline: l normalisation tet3allem ken 3al train
5. 3lech résultatkom mouch kif l article? 👉 split mo5talef, grilles mo5talfa, w l article ma yfassarch kifech 3mal kol variante (w barcha 100 % fel article: ynajem ykoun overfitting/leakage)
