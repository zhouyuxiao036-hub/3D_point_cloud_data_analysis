"""
Streamlit App — 3D Point Cloud Feasibility Classifier
Uses pipelines from Q4 to classify uploaded PLY files as feasible or infeasible.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from io import StringIO

from scipy.spatial import ConvexHull
from scipy.stats import skew, kurtosis, zscore

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               ExtraTreesClassifier)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

import os, glob

# ============================================================
# Page Configuration
# ============================================================
st.set_page_config(
    page_title="3D Point Cloud Classifier",
    page_icon="🔬",
    layout="wide",
)

st.title("3D Point Cloud Feasibility Classifier")
st.markdown("""
Upload a `.ply` point cloud file and select a classification pipeline to predict
whether the design is **feasible** or **infeasible**.
""")

# ============================================================
# Feature Extraction Functions (from Q1 & Q3)
# ============================================================

@st.cache_data
def parse_ply(file_content):
    """Parse PLY file content (string) into numpy array (N, 3)."""
    lines = file_content.strip().split('\n')
    points = []
    header_end = False
    for line in lines:
        if header_end:
            parts = line.strip().split()
            if len(parts) == 3:
                points.append([float(parts[0]), float(parts[1]), float(parts[2])])
        elif line.strip() == 'end_header':
            header_end = True
    return np.array(points)


def clean_points(points):
    """Remove duplicates and z-score outliers."""
    pts = np.unique(points, axis=0)
    z = np.abs(zscore(pts, axis=0))
    return pts[(z < 3).all(axis=1)]


def extract_baseline_features(pts):
    """Extract 26 baseline geometric features."""
    n = len(pts)
    mean = pts.mean(axis=0); std = pts.std(axis=0)
    mins = pts.min(axis=0); maxs = pts.max(axis=0); ranges = maxs - mins
    sk = skew(pts, axis=0); kurt_vals = kurtosis(pts, axis=0)
    cov_mat = np.cov(pts.T)
    eigvals = np.sort(np.linalg.eigvalsh(cov_mat))[::-1]
    try:
        sub = pts[np.random.choice(n, min(10000, n), replace=False)]
        hull = ConvexHull(sub)
        hull_vol, hull_area = hull.volume, hull.area
    except Exception:
        hull_vol, hull_area = 0.0, 0.0
    return {
        'n_points': n,
        'mean_x': mean[0], 'mean_y': mean[1], 'mean_z': mean[2],
        'std_x': std[0], 'std_y': std[1], 'std_z': std[2],
        'min_x': mins[0], 'min_y': mins[1], 'min_z': mins[2],
        'max_x': maxs[0], 'max_y': maxs[1], 'max_z': maxs[2],
        'range_x': ranges[0], 'range_y': ranges[1], 'range_z': ranges[2],
        'skew_x': sk[0], 'skew_y': sk[1], 'skew_z': sk[2],
        'kurt_x': kurt_vals[0], 'kurt_y': kurt_vals[1], 'kurt_z': kurt_vals[2],
        'eig1': eigvals[0], 'eig2': eigvals[1], 'eig3': eigvals[2],
        'hull_volume': hull_vol, 'hull_area': hull_area,
    }


def extract_local_eigenvalue_features(pts, n_sample=2000, k=30):
    """Weinmann et al. local eigenvalue descriptors — 12 features."""
    idx = np.random.choice(len(pts), min(n_sample, len(pts)), replace=False)
    sub = pts[idx]
    nn = NearestNeighbors(n_neighbors=k); nn.fit(sub)
    _, indices = nn.kneighbors(sub)
    descs = {k: [] for k in ['linearity','planarity','sphericity',
                              'omnivariance','anisotropy','surface_variation']}
    for i in range(len(sub)):
        nb = sub[indices[i]]; cov = np.cov(nb.T)
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        e1, e2, e3 = max(ev[0], 1e-10), ev[1], ev[2]; es = e1+e2+e3
        descs['linearity'].append((e1-e2)/e1)
        descs['planarity'].append((e2-e3)/e1)
        descs['sphericity'].append(e3/e1)
        descs['omnivariance'].append((e1*e2*e3)**(1/3))
        descs['anisotropy'].append((e1-e3)/e1)
        descs['surface_variation'].append(e3/es)
    feats = {}
    for name, vals in descs.items():
        a = np.array(vals)
        feats[f'local_{name}_mean'] = np.mean(a)
        feats[f'local_{name}_std'] = np.std(a)
    return feats


def extract_density_features(pts, n_sample=3000, k=10):
    """k-NN density features — 5 features."""
    idx = np.random.choice(len(pts), min(n_sample, len(pts)), replace=False)
    sub = pts[idx]
    nn = NearestNeighbors(n_neighbors=k+1); nn.fit(sub)
    dists, _ = nn.kneighbors(sub); dists = dists[:, 1:]
    md = dists.mean(axis=1); ld = 1.0 / (md + 1e-10)
    return {'knn_dist_mean': np.mean(md), 'knn_dist_std': np.std(md),
            'knn_dist_max': np.max(md), 'density_mean': np.mean(ld),
            'density_std': np.std(ld)}


def extract_spatial_bin_features(pts, n_bins=3):
    """Spatial bin distribution — 28 features."""
    mins = pts.min(axis=0); maxs = pts.max(axis=0)
    ranges = maxs - mins; ranges[ranges == 0] = 1e-10
    norm = (pts - mins) / ranges
    bi = np.clip((norm * n_bins).astype(int), 0, n_bins-1)
    total = len(pts); bc = np.zeros(n_bins**3)
    for i in range(len(pts)):
        bc[bi[i, 0]*n_bins**2 + bi[i, 1]*n_bins + bi[i, 2]] += 1
    bf = bc / total
    feats = {f'bin_frac_{i}': bf[i] for i in range(len(bf))}
    feats['bin_frac_std'] = np.std(bf)
    return feats


def extract_shape_ratio_features(pts, base):
    """Shape ratio features — 6 features."""
    e1, e2, e3 = base['eig1'], base['eig2'], base['eig3']
    hv, ha = base['hull_volume'], base['hull_area']
    rx, ry, rz = base['range_x'], base['range_y'], base['range_z']
    comp = (hv**(2/3)) / (ha+1e-10) if hv > 0 else 0
    return {
        'compactness': comp,
        'elongation': e2 / (e1+1e-10),
        'flatness': e3 / (e2+1e-10),
        'bbox_aspect_xy': rx / (ry+1e-10),
        'bbox_aspect_xz': rx / (rz+1e-10),
        'bbox_aspect_yz': ry / (rz+1e-10),
    }


def extract_all_features(pts):
    """Extract all 77 features from a cleaned point cloud."""
    base = extract_baseline_features(pts)
    feats = {}
    feats.update(base)
    feats.update(extract_local_eigenvalue_features(pts))
    feats.update(extract_density_features(pts))
    feats.update(extract_spatial_bin_features(pts))
    feats.update(extract_shape_ratio_features(pts, base))
    return feats


# ============================================================
# Pipeline Definitions
# ============================================================

PIPELINES = {
    "P01: RF (balanced) + Std + All features": {
        "scaler": StandardScaler(),
        "selector": None,
        "classifier": RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
    },
    "P02: GradientBoosting + Std + All features": {
        "scaler": StandardScaler(),
        "selector": None,
        "classifier": GradientBoostingClassifier(n_estimators=200, random_state=42),
    },
    "P03: ExtraTrees (balanced) + Std + All features": {
        "scaler": StandardScaler(),
        "selector": None,
        "classifier": ExtraTreesClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
    },
    "P04: SVM (rbf, balanced) + Std + All features": {
        "scaler": StandardScaler(),
        "selector": None,
        "classifier": SVC(kernel='rbf', random_state=42, class_weight='balanced', probability=True),
    },
    "P05: KNN (k=5) + MinMax + All features": {
        "scaler": MinMaxScaler(),
        "selector": None,
        "classifier": KNeighborsClassifier(n_neighbors=5),
    },
    "P06: LogisticRegression (balanced) + Std + All features": {
        "scaler": StandardScaler(),
        "selector": None,
        "classifier": LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    },
    "P07: MLP + Std + All features": {
        "scaler": StandardScaler(),
        "selector": None,
        "classifier": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
    },
    "P08: RF (balanced) + Robust + PCA(20)": {
        "scaler": RobustScaler(),
        "selector": PCA(n_components=20),
        "classifier": RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
    },
    "P09: GradientBoosting + Std + ANOVA top-20": {
        "scaler": StandardScaler(),
        "selector": SelectKBest(f_classif, k=20),
        "classifier": GradientBoostingClassifier(n_estimators=200, random_state=42),
    },
    "P10: ExtraTrees (balanced) + Robust + All features": {
        "scaler": RobustScaler(),
        "selector": None,
        "classifier": ExtraTreesClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
    },
}


# ============================================================
# Train Models on Dataset
# ============================================================

@st.cache_resource
def load_dataset_and_train():
    """Load all PLY files, extract features, train all pipelines."""
    np.random.seed(42)
    data_dir = "Dataset-2"
    feasible_dir = os.path.join(data_dir, "feasible")
    infeasible_dir = os.path.join(data_dir, "infeasible")

    # Check if dataset exists
    if not os.path.exists(data_dir):
        return None, None, None, "Dataset-2 folder not found."

    feasible_files = sorted([f for f in os.listdir(feasible_dir) if f.endswith('.ply')])
    infeasible_files = sorted([f for f in os.listdir(infeasible_dir) if f.endswith('.ply')])

    records, labels = [], []

    for fname in feasible_files:
        raw = np.array([])
        pts_list = []
        with open(os.path.join(feasible_dir, fname), 'r') as f:
            for _ in range(7): f.readline()
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    pts_list.append([float(parts[0]), float(parts[1]), float(parts[2])])
        pts = clean_points(np.array(pts_list))
        records.append(extract_all_features(pts))
        labels.append(1)

    for fname in infeasible_files:
        pts_list = []
        with open(os.path.join(infeasible_dir, fname), 'r') as f:
            for _ in range(7): f.readline()
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    pts_list.append([float(parts[0]), float(parts[1]), float(parts[2])])
        pts = clean_points(np.array(pts_list))
        records.append(extract_all_features(pts))
        labels.append(0)

    df_train = pd.DataFrame(records)
    feature_cols = list(df_train.columns)
    X_train = df_train.values
    y_train = np.array(labels)

    # Train each pipeline
    trained_pipelines = {}
    for name, config in PIPELINES.items():
        from sklearn.base import clone
        sc = clone(config["scaler"])
        X_sc = sc.fit_transform(X_train)

        sel = None
        if config["selector"] is not None:
            sel = clone(config["selector"])
            X_sel = sel.fit_transform(X_sc, y_train)
        else:
            X_sel = X_sc

        clf = clone(config["classifier"])
        clf.fit(X_sel, y_train)

        trained_pipelines[name] = {"scaler": sc, "selector": sel, "classifier": clf}

    return trained_pipelines, feature_cols, y_train, None


# ============================================================
# App Layout
# ============================================================

# Sidebar
st.sidebar.header("Pipeline Selection")
pipeline_name = st.sidebar.selectbox(
    "Choose a classification pipeline:",
    list(PIPELINES.keys())
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Pipeline Details")
pipe_cfg = PIPELINES[pipeline_name]
st.sidebar.write(f"**Scaler:** {type(pipe_cfg['scaler']).__name__}")
st.sidebar.write(f"**Selector:** {type(pipe_cfg['selector']).__name__ if pipe_cfg['selector'] else 'None (all features)'}")
st.sidebar.write(f"**Classifier:** {type(pipe_cfg['classifier']).__name__}")

st.sidebar.markdown("---")
st.sidebar.info("Upload one or more `.ply` files to classify them as feasible or infeasible.")

# Load and train models
with st.spinner("Loading dataset and training models (first run only)..."):
    trained_pipelines, feature_cols, y_train_all, error_msg = load_dataset_and_train()

if error_msg:
    st.error(error_msg)
    st.stop()

st.success(f"Models trained on {len(y_train_all)} samples. Ready for inference.")

# File upload
st.markdown("## Upload Point Cloud Files")
uploaded_files = st.file_uploader(
    "Upload .ply files (one or multiple)",
    type=["ply"],
    accept_multiple_files=True
)

if uploaded_files:
    results_list = []

    for uploaded_file in uploaded_files:
        st.markdown(f"---\n### File: `{uploaded_file.name}`")

        # Parse file
        content = uploaded_file.read().decode('utf-8')
        raw_pts = parse_ply(content)

        if len(raw_pts) == 0:
            st.error(f"Could not parse {uploaded_file.name}. Please check the file format.")
            continue

        pts = clean_points(raw_pts)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("#### 3D Point Cloud Preview")
            # Down-sample for visualization
            n_vis = min(5000, len(pts))
            vis_pts = pts[np.random.choice(len(pts), n_vis, replace=False)]

            fig = plt.figure(figsize=(6, 5))
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(vis_pts[:, 0], vis_pts[:, 1], vis_pts[:, 2],
                       s=0.3, alpha=0.5, c='steelblue')
            ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
            ax.set_title(f"{uploaded_file.name} ({len(raw_pts):,} pts)")
            st.pyplot(fig)
            plt.close(fig)

        with col2:
            st.markdown("#### Classification Result")

            # Extract features
            np.random.seed(42)
            feats = extract_all_features(pts)
            X_new = np.array([[feats[c] for c in feature_cols]])

            # Run selected pipeline
            pipe = trained_pipelines[pipeline_name]
            X_sc = pipe["scaler"].transform(X_new)
            if pipe["selector"] is not None:
                X_sc = pipe["selector"].transform(X_sc)
            prediction = pipe["classifier"].predict(X_sc)[0]

            label = "FEASIBLE" if prediction == 1 else "INFEASIBLE"
            color = "green" if prediction == 1 else "red"

            st.markdown(f"### Prediction: :{color}[**{label}**]")
            st.markdown(f"**Pipeline:** {pipeline_name}")
            st.markdown(f"**Points (after cleaning):** {len(pts):,}")

            results_list.append({
                'Filename': uploaded_file.name,
                'Prediction': label,
                'N_Points': len(pts),
            })

        # Expandable feature table
        with st.expander(f"View extracted features for {uploaded_file.name}"):
            feat_df = pd.DataFrame([feats])
            st.dataframe(feat_df.T.rename(columns={0: 'Value'}), height=400)

    # Summary table for batch uploads
    if len(results_list) > 1:
        st.markdown("---\n## Batch Summary")
        summary_df = pd.DataFrame(results_list)
        st.dataframe(summary_df, use_container_width=True)

        n_feas = sum(1 for r in results_list if r['Prediction'] == 'FEASIBLE')
        n_infeas = len(results_list) - n_feas
        st.markdown(f"**Total:** {len(results_list)} files | "
                    f"**Feasible:** {n_feas} | **Infeasible:** {n_infeas}")
else:
    st.markdown("---")
    st.markdown("#### No files uploaded yet.")
    st.markdown("Upload `.ply` point cloud files above to get started.")
