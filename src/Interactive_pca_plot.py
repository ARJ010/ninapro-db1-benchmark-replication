import os
import numpy as np
import scipy.io as sio
import plotly.graph_objs as go
from sklearn.decomposition import PCA

# -----------------------------------------------
# CONFIG
# -----------------------------------------------
# In src/Interactive_pca_plot.py AND src/PCA_Trajectories.py

# CHANGE THIS LINE:
# Old: DATASET_ROOT = "dataset"
# New:
DATASET_ROOT = "data/dataset" 


chosen_movements = [1, 3, 8]
colors = {1: "red", 3: "blue", 8: "green"}
labels = {1: "Rest", 3: "Large Grasp", 8: "Pinch"}

# CHANGE OUTPUT PATHS:
# Old: output_html = "interactive_pca_all_subjects.html"
# New:
output_html = "results/interactive_pca_all_subjects.html"
# (For PCA_Trajectories.py, change output to "results/pca_all_subjects.png")


# -----------------------------------------------
# LOAD ALL SUBJECTS
# -----------------------------------------------
all_emg, all_stim = [], []

subject_folders = sorted([
    os.path.join(DATASET_ROOT, d)
    for d in os.listdir(DATASET_ROOT)
    if os.path.isdir(os.path.join(DATASET_ROOT, d))
])

print("Detected subjects:", subject_folders)

for subj_path in subject_folders:
    mat_files = sorted([
        f for f in os.listdir(subj_path) if f.endswith(".mat")
    ])

    emg_list, stim_list = [], []
    for f in mat_files:
        mat = sio.loadmat(os.path.join(subj_path, f))
        emg_list.append(mat["emg"])
        stim_list.append(mat["stimulus"].ravel())

    all_emg.append(np.vstack(emg_list))
    all_stim.append(np.hstack(stim_list))

# Combine all subjects
emg_full = np.vstack(all_emg)
stim_full = np.hstack(all_stim)


# -----------------------------------------------
# EXTRACT SEGMENTS FOR PCA
# -----------------------------------------------
def extract_segments(emg, stim, mv_id, max_len=1500):
    idx = np.where(stim == mv_id)[0]
    if len(idx) == 0:
        return None
    segment = emg[idx]
    if len(segment) > max_len:
        segment = segment[:max_len]
    return segment


segments = []
seg_labels = []

for mv in chosen_movements:
    seg = extract_segments(emg_full, stim_full, mv)
    if seg is not None:
        segments.append(seg)
        seg_labels.append(np.full(len(seg), mv))

X = np.vstack(segments)
y = np.hstack(seg_labels)

print("Final PCA input shape:", X.shape)


# -----------------------------------------------
# RUN PCA (3D)
# -----------------------------------------------
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X)

print("Explained variance:", pca.explained_variance_ratio_)


# -----------------------------------------------
# BUILD INTERACTIVE 3D FIGURE
# -----------------------------------------------
fig = go.Figure()

for mv in chosen_movements:
    idx = (y == mv)

    fig.add_trace(go.Scatter3d(
        x=X_pca[idx, 0],
        y=X_pca[idx, 1],
        z=X_pca[idx, 2],
        mode='lines',
        line=dict(color=colors[mv], width=3),
        name=labels[mv]
    ))

fig.update_layout(
    title="Interactive Combined PCA Trajectories (All Subjects)",
    scene=dict(
        xaxis_title="PC1",
        yaxis_title="PC2",
        zaxis_title="PC3",
    ),
    width=900,
    height=700
)

fig.write_html(output_html)
print(f"\nInteractive plot saved to: {output_html}")
print("Open it in your browser to rotate & zoom freely!")

