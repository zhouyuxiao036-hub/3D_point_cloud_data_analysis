# Stat HW5 — 3D Point Cloud Feasibility Classification

An end-to-end machine-learning pipeline that classifies 3D point cloud designs as **feasible** or **infeasible**, with an interactive Streamlit web application for online inference.

## Project Structure

```
Stathw5/
├── app.py                    # Streamlit web application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── Dataset-2/                # Point cloud dataset
│   ├── feasible/             # 300 feasible .ply files
│   └── infeasible/           # 197 infeasible .ply files
├── hw5_analysis.ipynb        # Q1: Visualization, dimensionality reduction, clustering
├── hw5_q2_sampling.ipynb     # Q2: Sequential sampling & class imbalance
├── hw5_q3_features.ipynb     # Q3: Literature review & augmented feature engineering
├── hw5_q4_pipelines.ipynb    # Q4: 50+ pipeline system & misclassification diagnosis
└── hw5_q5_deployment.ipynb   # Q5: Deployment documentation
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit app locally

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

### 3. Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Connect your GitHub account and select this repository.
4. Set the main file path to `app.py`.
5. Click **Deploy**.

## Features

- **Upload PLY files** — drag-and-drop one or multiple `.ply` point cloud files
- **Select pipeline** — choose from 10 pre-configured pipelines (varying classifiers, scalers, feature selectors)
- **Instant prediction** — get feasible/infeasible classification with confidence indicators
- **3D visualization** — interactive 3D scatter plot of the uploaded point cloud
- **Feature inspection** — view all 77 extracted geometric features
- **Batch analysis** — upload and classify multiple files at once

## Pipeline Components

Each pipeline consists of four stages:

| Stage | Options |
|---|---|
| Feature Extraction | 77 geometric features (baseline + local eigenvalues + density + spatial bins + shape ratios) |
| Scaler | StandardScaler, RobustScaler, MinMaxScaler |
| Feature Selector | None, PCA(20), SelectKBest(ANOVA) |
| Classifier | RandomForest, GradientBoosting, ExtraTrees, SVM, KNN, LogisticRegression, MLP |

## Dataset

- **497 total samples**: 300 feasible + 197 infeasible
- Each sample is a PLY-format ASCII point cloud (~250k–276k vertices)
- Features: x, y, z coordinates per vertex

## Notebooks Summary

| Notebook | Topic |
|---|---|
| `hw5_analysis.ipynb` | 3D visualization, PCA/t-SNE/UMAP, K-Means/DBSCAN clustering |
| `hw5_q2_sampling.ipynb` | Sequential sampling strategies, class imbalance analysis |
| `hw5_q3_features.ipynb` | Literature review (5 references), augmented feature engineering |
| `hw5_q4_pipelines.ipynb` | 50+ pipeline comparison, F1 ranking, misclassification diagnosis |
| `hw5_q5_deployment.ipynb` | Streamlit deployment documentation |
