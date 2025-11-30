import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

# -----------------------------------------
# Load datasets
# -----------------------------------------
# In src/graphs.py

memmap = pd.read_csv("results/results_27x7x5_cpu_memmap_combined.csv")
lean = pd.read_csv("results/lean_cpu_benchmark_results_27x3x5_subjects.csv")
full = pd.read_csv("results/full_benchmark_results_27x5x5_subjects.csv")

# CHANGE OUTPUT PATH:
# Old: os.makedirs("thesis_plots", exist_ok=True)
# New:
output_dir = "docs/thesis_plots"
os.makedirs(output_dir, exist_ok=True)

def savefig(name):
    # Old: plt.savefig(f"thesis_plots/{name}.png", ...
    # New:
    plt.savefig(f"{output_dir}/{name}.png", dpi=300, bbox_inches="tight")

# ------------------------------------------------------------
# 1. Track Comparison Plots
# ------------------------------------------------------------
plt.figure()
combined.groupby("Track")["Accuracy (%)"].mean().plot(kind="bar")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy Comparison Across Tracks")
savefig("accuracy_across_tracks")

plt.figure()
combined.groupby("Track")["Train Time (s)"].mean().plot(kind="bar")
plt.ylabel("Train Time (s)")
plt.title("Train Time Comparison Across Tracks")
savefig("train_time_across_tracks")

plt.figure()
combined.groupby("Track")["Pred. Time (s)"].mean().plot(kind="bar")
plt.ylabel("Prediction Time (s)")
plt.title("Prediction Time Comparison Across Tracks")
savefig("prediction_time_across_tracks")

# ------------------------------------------------------------
# 2. Full 7x5 Benchmark Plots (Track 3)
# ------------------------------------------------------------
track3 = memmap.copy()

# Accuracy by feature
plt.figure()
track3.groupby("Feature")["Accuracy (%)"].mean().plot(kind="bar")
plt.ylabel("Accuracy (%)")
plt.title("Average Accuracy by Feature (7×5 Benchmark)")
savefig("7x5_accuracy_by_feature")

# Accuracy by classifier
plt.figure()
track3.groupby("Classifier")["Accuracy (%)"].mean().plot(kind="bar")
plt.ylabel("Accuracy (%)")
plt.title("Average Accuracy by Classifier (7×5 Benchmark)")
savefig("7x5_accuracy_by_classifier")

# Subject variability (STFT + MLP)
# Auto-detect correct classifier names
clf_names = track3["Classifier"].unique()
mlp_name = next((c for c in clf_names if "mlp" in c.lower()), None)
rbf_name = next((c for c in clf_names if "rbf" in c.lower() or "svc" in c.lower()), None)

print("Detected classifiers:", clf_names)
print("MLP Detected As:", mlp_name)
print("RBF-SVM Detected As:", rbf_name)

# Subject variability STFT+MLP
stft_mlp = track3[(track3["Feature"] == "STFT") & (track3["Classifier"] == mlp_name)]

plt.figure()
plt.boxplot(stft_mlp["Accuracy (%)"])
plt.ylabel("Accuracy (%)")
plt.title("Subject Variability: STFT + MLP (7×5 Benchmark)")
savefig("7x5_subject_variability_stft_mlp")

# Accuracy vs Prediction Time (log scale)
sub1 = track3[track3["Subject"] == 1]

plt.figure()
plt.scatter(sub1["Pred. Time (s)"], sub1["Accuracy (%)"])
plt.xscale("log")
plt.xlabel("Prediction Time (s, log-scale)")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy vs Prediction Time (Subject 1, 7×5 Benchmark)")
savefig("7x5_accuracy_vs_prediction_time")

# ------------------------------------------------------------
# 3. Insight Plots (Observations Section)
# ------------------------------------------------------------
feature_dims = {
    "MAV": 10, "VAR": 10, "WL": 10,
    "HIST": 100, "CC": 130,
    "STFT": 550, "mDWT": 600
}

track3["Dim"] = track3["Feature"].map(feature_dims)

plt.figure()
plt.scatter(track3["Dim"], track3["Accuracy (%)"])
plt.xlabel("Feature Dimensionality")
plt.ylabel("Accuracy (%)")
plt.title("Effect of Feature Dimensionality on Accuracy (7×5 Benchmark)")
savefig("dimensionality_vs_accuracy")

# Classifier efficiency: Accuracy vs Train Time
plt.figure()
group = track3.groupby("Classifier")[["Accuracy (%)", "Train Time (s)"]].mean()
plt.scatter(group["Train Time (s)"], group["Accuracy (%)"])

for c in group.index:
    plt.annotate(c, (group.loc[c, "Train Time (s)"], group.loc[c, "Accuracy (%)"]))

plt.xlabel("Train Time (s)")
plt.ylabel("Accuracy (%)")
plt.title("Classifier Efficiency: Accuracy vs Train Time (7×5)")
savefig("classifier_efficiency_accuracy_vs_train_time")

# MLP vs RBF Latency (auto-detected)
comp = track3[track3["Classifier"].isin([mlp_name, rbf_name])]

plt.figure()
comp.groupby("Classifier")["Pred. Time (s)"].mean().plot(kind="bar")
plt.ylabel("Prediction Time (s)")
plt.title("MLP vs RBF-SVM Prediction Latency (7×5 Benchmark)")
savefig("mlp_vs_rbf_latency")

print("\nAll thesis-required plots generated in 'thesis_plots/'")

