import os
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# -----------------------------------------------
# CONFIG
# -----------------------------------------------
DATASET_ROOT = "dataset"
chosen_movements = [1, 3, 8]
colors = {1: "red", 3: "blue", 8: "green"}
labels = {1: "Rest", 3: "Large Grasp", 8: "Pinch"}

output_path = "pca_all_subjects.png"


# -----------------------------------------------
# LOAD ALL SUBJECT DATA
# -----------------------------------------------
all_emg, all_stim = [], []

subject_folders = sorted([
    os.path.join(DATASET_ROOT, d)
    for d in os.listdir(DATASET_ROOT)
    if os.path.isdir(os.path.join(DATASET_ROOT, d))
])

print("Detected subject folders:", subject_folders)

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


# -----------------------------------------------
# STACK ALL SUBJECTS (big dataset)
# -----------------------------------------------
emg_full = np.vstack(all_emg)
stim_full = np.hstack(all_stim)

print("All EMG shape:", emg_full.shape)
print("All stimulus shape:", stim_full.shape)


# -----------------------------------------------
# Extract movement windows for PCA
# -----------------------------------------------
def extract_movement_segments(emg, stim, mv_id, max_len=1500):
    idx = np.where(stim == mv_id)[0]
    if len(idx) == 0:
        return None
    segment = emg[idx]
    # Limit to avoid PCA overload
    if len(segment) > max_len:
        segment = segment[:max_len]
    return segment


segments = []
segment_labels = []

for mv in chosen_movements:
    seg = extract_movement_segments(emg_full, stim_full, mv)
    if seg is not None:
        segments.append(seg)
        segment_labels.append(np.full(len(seg), mv))

X = np.vstack(segments)
y = np.hstack(segment_labels)

print("Combined PCA dataset:", X.shape)


# -----------------------------------------------
# PCA
# -----------------------------------------------
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X)

print("Explained variance:", pca.explained_variance_ratio_)


# -----------------------------------------------
# PLOT (All subjects combined)
# -----------------------------------------------
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")

for mv in chosen_movements:
    idx = (y == mv)
    ax.plot(
        X_pca[idx, 0],
        X_pca[idx, 1],
        X_pca[idx, 2],
        color=colors[mv],
        alpha=0.7,
        linewidth=0.8,
        label=labels[mv]
    )

ax.set_title("Combined PCA Trajectories Across All Subjects")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")
ax.legend()

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print("Saved:", output_path)

