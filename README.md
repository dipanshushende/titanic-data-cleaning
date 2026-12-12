# 🚢 Titanic Survival Prediction — Automated Data Preprocessing & EDA Dashboard

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)

> **Live Web App:** [Launch Interactive Dashboard](https://titanic-data-cleaning-week1.onrender.com) *(Update with your live deployment link)*  
> **Source Code:** [`dipanshushende/titanic-data-cleaning-week1`](https://github.com/dipanshushende/titanic-data-cleaning-week1)

An interactive web-based **Data Cleaning, Feature Engineering, and Exploratory Data Analysis (EDA) Pipeline** built with Python, Flask, Pandas, Scikit-Learn, and Seaborn. Users can inspect raw dataset diagnostics, run automated missing-value imputation and categorical encoding, visualize post-imputation distributions, and export a machine-learning-ready CSV directly from the browser.

---

## ✨ Key Features

- **Automated Data Profiling:** Computes schema metadata (`.info()`), statistical summaries (`.describe()`), and before-and-after missing-value audits in real time.
- **Robust Imputation Pipeline:** Handles numerical skewness and missing categorical entries using Scikit-Learn's `SimpleImputer`.
- **Feature Engineering & Encoding:** Extracts binary cabin availability (`Has_Cabin`) and encodes categorical features (`Sex`, `Embarked`) without introducing ordinal bias or multicollinearity.
- **Dynamic Visualization:** Generates high-resolution Seaborn Kernel Density Estimate (KDE) histograms on the fly to verify post-imputation distributions.
- **Custom CSV Upload & One-Click Export:** Supports both default dataset loading and custom `.csv` file uploads with instant download of the cleaned dataset (`titanic_cleaned.csv`).

---

## ⚙️ Preprocessing Pipeline Architecture

```text
Raw Dataset (Titanic-Dataset.csv / Custom CSV)
       │
       ├──► 1. Missing Value Imputation (SimpleImputer)
       │       ├── Age      ──► Median Imputation (robust to right-skewed outliers)
       │       ├── Fare     ──► Mean Imputation
       │       ├── Embarked ──► Most Frequent (Mode) Imputation
       │       └── Cabin    ──► Binary Feature Engineering ('Has_Cabin': 0 or 1)
       │
       ├──► 2. Categorical Feature Encoding
       │       ├── Sex      ──► LabelEncoder (female → 0, male → 1)
       │       └── Embarked ──► OneHotEncoder (Embarked_Q, Embarked_S)
       │
       └──► 3. Exploratory Visualization & Export
               ├── Seaborn Histplot + KDE (Age Distribution)
               └── Exported Output: titanic_cleaned.csv
