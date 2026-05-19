# The Digital Scout — AI-Powered Football Player Valuation

> **BIA 652 — Multivariate Analysis Final Project**  
> **Author:** Saket Kachchhi | Stevens Institute of Technology  
> **Dataset:** Big 5 European Leagues · 4 Seasons (2022-23 through 2025-26)  
> **Tools:** Python · scikit-learn · XGBoost · LightGBM · K-Means · Gradio

---

## Project Overview

The Digital Scout is an end-to-end machine learning system that predicts whether a professional football player has a **high market value** using only their on-pitch performance statistics — no agent fees, no rumour mills, just data.

Football clubs spend hundreds of millions of euros on player transfers every year. Traditional scouting is slow, subjective, and inconsistent. This project builds a data-driven alternative:

| What it does | How |
|---|---|
| **Discover player archetypes** | K-Means clustering (k=9) on FBref performance stats |
| **Predict market value tier** | 4 binary classifiers trained on merged FBref + Transfermarkt data |
| **Deploy as interactive app** | Gradio web interface with real-time predictions |

---

## Dataset

| Source | Contents |
|---|---|
| **FBref** (via Excel export) | Season-level player statistics — goals, assists, minutes, yellow cards, per-90 metrics |
| **Transfermarkt** (via Kaggle) | Player market values, sub-positions, and physical attributes |

- **Coverage:** Big 5 European Leagues — Premier League, La Liga, Serie A, Bundesliga, Ligue 1
- **Seasons:** 2022-23, 2023-24, 2024-25, 2025-26
- **Merge key:** Player name + Season

The two datasets were merged to produce `digital_scout_dataset_final.csv`, which powers all analysis in the notebook.

---

## Methodology

```
FBref Stats + Transfermarkt Values
          │
          ▼
   Data Preprocessing
   (leakage removal, imputation,
    one-hot encoding, StandardScaler)
          │
     ┌────┴────┐
     │         │
     ▼         ▼
K-Means      Binary
Clustering   Classification
  (k=9)      (4 models)
     │         │
     ▼         ▼
Player       High Value / Low Value
Archetypes   Prediction + Confidence
     │         │
     └────┬────┘
          ▼
    Gradio App
 (Interactive Scouting Tool)
```

### Section-by-Section Breakdown

| Section | Topic |
|---------|-------|
| 1 | Problem definition and research question |
| 2 | Analysis task and methodology overview |
| 3 | Dataset description and feature table |
| 4 | Data loading and exploratory data analysis (EDA) |
| 5 | Data preprocessing — leakage removal, encoding, scaling |
| 6 | K-Means clustering — player archetype discovery |
| 7 | 4 supervised classification models with hyperparameter tuning |
| 8 | Model evaluation — ROC, PR curves, confusion matrices, feature importance |
| 9 | Discussion and limitations |
| 10 | Conclusion |
| 11 | Interactive Gradio deployment |

---

## Models and Results

All four models were tuned using `RandomizedSearchCV` with 5-fold `StratifiedKFold` cross-validation. The scaler was fit **only on training data** to prevent data leakage.

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| Decision Tree | 0.7655 | 0.7798 | 0.7737 |
| Random Forest | 0.7857 | 0.7899 | 0.7964 |
| XGBoost | 0.7916 | 0.7960 | 0.8063 |
| **LightGBM (Best)** | **0.7922** | **0.7988** | **0.8096** |

**LightGBM** achieved the best performance across all metrics, confirming that gradient boosting on tabular data outperforms simpler models.

### Key Predictors of Market Value (from feature importance)
1. **Age** — young players with strong stats command a future-potential premium
2. **Goals + Assists per 90** — direct match-impact stats drive valuation
3. **Minutes played (90s)** — proxy for fitness, reliability, and managerial trust
4. **League** — Premier League affiliation is independently associated with higher values
5. **Player archetype (K-Means cluster)** — style context beyond raw position labels

---

## Player Archetypes (K-Means, k=9)

K-Means was run on performance features (`Goals_p90`, `Assists_p90`, `GplusAminusPK_p90`, `Yellow Cards`, `90s played`, `Age`, `Position`). The 9 discovered clusters were validated against Transfermarkt's traditional sub-position labels.

| Archetype | Median Market Value |
|---|---|
| Striker | High |
| Right / Left Winger | High–Medium |
| Attacking Midfielder | High |
| Central Midfielder | Medium |
| Defensive Midfielder | Low–Medium |
| Right / Left Back | Medium |
| Centre-Back | Low–Medium |

A heatmap of traditional labels vs. K-Means clusters shows **diagonal dominance**, meaning the data-driven grouping largely validates traditional football positions while uncovering meaningful sub-roles.

---

## Repository Structure

```
the-digital-scout/
├── The_Digital_Scout_BIA652.ipynb      ← Main analysis notebook (run in Colab)
├── The_Digital_Scout_Presentation.pdf  ← Slide deck with methodology and results
├── README.md                           ← This file
└── The_Digital_Scout_BIA652_Colab.pdf  ← PDF export of the notebook
```

**Dataset file** (`digital_scout_dataset_final.csv`) is not included in this repository due to size. Upload it to your Colab session or mount it from Google Drive when running the notebook.

---

## How to Run

### Option 1 — Google Colab (Recommended)
1. Open `The_Digital_Scout_BIA652.ipynb` in Google Colab
2. Upload `digital_scout_dataset_final.csv` to the Colab file browser
3. Run all cells top-to-bottom (`Runtime → Run all`)
4. The final cell launches a Gradio app with a public shareable link (valid 72 hours)

### Option 2 — Local Jupyter
```bash
pip install jupyter lightgbm xgboost gradio scikit-learn pandas numpy matplotlib seaborn
jupyter notebook The_Digital_Scout_BIA652.ipynb
```

---

## Data Leakage Prevention

This project is careful to avoid target leakage:

- `market_value_eur` — dropped (it IS the target)
- `market_value_log` — dropped (log-transformed version of the target)
- `tm_position` / `tm_sub_position` — dropped (Transfermarkt labels are highly correlated with value)
- `height_cm` — dropped (physical attribute from Transfermarkt, minimal on-pitch signal)
- **StandardScaler** is fit **only on the training set** and then applied to both train and test — preventing any distribution leakage from the test set

---

## Research Question

> *Can we predict whether a professional football player has a high market value using only their on-pitch performance statistics?*

**Answer: Yes — meaningfully.** LightGBM achieves a test ROC-AUC of **0.7988** and PR-AUC of **0.8096**, well above the 0.50 random baseline. The model is not perfect — market values are influenced by many off-pitch factors not in our data — but it provides a statistically meaningful, objective signal that can supplement traditional scouting.

---

## Limitations

1. **No defensive stats** — tackles, interceptions, and pressures are absent; defenders are undervalued by goal-based metrics
2. **Off-pitch factors excluded** — injuries, contract length, media profile, agent relationships
3. **Market volatility** — values shift rapidly; a model trained on past seasons may lag current prices
4. **Binary simplification** — a €50M player and a €500M player are both "High Value"
5. **Goalkeepers excluded** — their performance metrics are structurally different

---

## Future Work

- Add defensive and pressing stats (via FBref Advanced Stats tables)
- Switch to regression to predict actual euro values
- Incorporate xG / xA (expected goals and assists) for stronger signal
- Train across more seasons for temporal robustness
- Extend to lower leagues and international competitions

---

## Academic Context

This project was completed as the **BIA 652 Multivariate Analysis Final Project** at Stevens Institute of Technology. It demonstrates the application of:

- **Unsupervised learning** — K-Means clustering with PCA visualization
- **Supervised learning** — binary classification with ensemble methods
- **Cross-validation** — StratifiedKFold + RandomizedSearchCV for robust model selection
- **Evaluation** — ROC-AUC, PR-AUC, confusion matrices, classification reports
- **Deployment** — Gradio interactive web application

---

*The Digital Scout · BIA 652 Final Project · Stevens Institute of Technology · 2026*
