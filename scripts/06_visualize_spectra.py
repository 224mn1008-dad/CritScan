"""
Spectral visualization module.

Generates publication-quality charts from the training dataset and scan log:
mineral fingerprints, per-mineral profiles, comparative bar charts,
heatmap of all scans, and per-session confidence plots.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ---- Path setup ----
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
CHARTS_DIR = os.path.join(SCRIPT_DIR, "..", "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)


# ---- Load data ----
data = pd.read_csv(os.path.join(DATA_DIR, "mineral_training_data.csv"))
channels = [c for c in data.columns if c != "mineral"]
wavelengths = [int(c.replace("ch_", "").replace("nm", "")) for c in channels]


# ---- Style ----
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 100,
})

MINERAL_COLORS = {
    "Monazite": "#9C27B0",
    "Xenotime": "#E91E63",
    "Quartz":   "#2196F3",
    "Hematite": "#FF5722",
    "Calcite":  "#4CAF50",
}

REE_MINERALS = ["Monazite", "Xenotime", "Bastnasite", "Allanite"]


# ---- Chart 1: Average spectral fingerprint per mineral ----
plt.figure(figsize=(11, 6))
for mineral_name, color in MINERAL_COLORS.items():
    mineral_data = data[data["mineral"] == mineral_name]
    avg_spectrum = mineral_data[channels].mean()
    plt.plot(wavelengths, avg_spectrum,
             label=mineral_name, color=color,
             linewidth=2.2, marker="o", markersize=4)

plt.title("Average Spectral Fingerprint per Mineral", fontweight="bold")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Reflectance Intensity")
plt.legend(loc="upper right", framealpha=0.95)
plt.grid(True, alpha=0.25, linestyle="--")

plt.axvspan(380, 500, alpha=0.05, color="blue")
plt.axvspan(500, 700, alpha=0.05, color="yellow")
plt.axvspan(700, 1000, alpha=0.05, color="red")
plt.text(440, plt.ylim()[1] * 0.95, "UV–Blue", ha="center", fontsize=9, color="gray")
plt.text(600, plt.ylim()[1] * 0.95, "Visible", ha="center", fontsize=9, color="gray")
plt.text(820, plt.ylim()[1] * 0.95, "NIR", ha="center", fontsize=9, color="gray")

plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "01_mineral_fingerprints.png"), dpi=150)
plt.close()


# ---- Chart 2: Individual mineral profiles with variability ----
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
axes = axes.flatten()

for idx, (mineral_name, color) in enumerate(MINERAL_COLORS.items()):
    ax = axes[idx]
    mineral_data = data[data["mineral"] == mineral_name]

    for _, row in mineral_data.head(20).iterrows():
        ax.plot(wavelengths, row[channels].values,
                color=color, alpha=0.2, linewidth=0.8)

    avg = mineral_data[channels].mean()
    ax.plot(wavelengths, avg, color=color, linewidth=2.5,
            marker="o", markersize=4, label="Average")

    is_ree = mineral_name in REE_MINERALS
    title_color = "#D32F2F" if is_ree else "#212121"
    title_text = mineral_name + (" (REE)" if is_ree else "")
    ax.set_title(title_text, fontweight="bold", color=title_color)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.set_ylim(50, 350)

axes[5].axis("off")
axes[5].text(0.5, 0.5,
             "Light lines = individual scans\nBold line = average",
             ha="center", va="center", fontsize=11,
             bbox=dict(boxstyle="round", facecolor="#f0f0f0", alpha=0.8))

plt.suptitle("Individual Mineral Spectral Profiles with Scan Variability",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "02_individual_profiles.png"),
            dpi=150, bbox_inches="tight")
plt.close()


# ---- Chart 3: Comparative bar chart (REE vs non-REE) ----
monazite_avg = data[data["mineral"] == "Monazite"][channels].mean()
quartz_avg = data[data["mineral"] == "Quartz"][channels].mean()

fig, ax = plt.subplots(figsize=(13, 6))
x = np.arange(len(channels))
width = 0.4

ax.bar(x - width / 2, monazite_avg, width,
       label="Monazite (REE)", color=MINERAL_COLORS["Monazite"], alpha=0.85)
ax.bar(x + width / 2, quartz_avg, width,
       label="Quartz (non-REE)", color=MINERAL_COLORS["Quartz"], alpha=0.85)

ax.set_xlabel("Spectral Channel")
ax.set_ylabel("Average Reflectance")
ax.set_title("Discriminative Features Between Monazite (REE) and Quartz",
             fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([f"{w}nm" for w in wavelengths], rotation=45, ha="right")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.25, axis="y", linestyle="--")

plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "03_monazite_vs_quartz.png"), dpi=150)
plt.close()


# ---- Chart 4: Heatmap of all scans ----
sorted_data = data.sort_values("mineral").reset_index(drop=True)

fig, ax = plt.subplots(figsize=(12, 7))
heatmap = ax.imshow(sorted_data[channels].values,
                    aspect="auto", cmap="viridis", interpolation="nearest")

mineral_boundaries = []
prev_mineral = None
for i, mineral in enumerate(sorted_data["mineral"]):
    if mineral != prev_mineral:
        mineral_boundaries.append((i, mineral))
        prev_mineral = mineral

ax.set_yticks([b[0] + 25 for b in mineral_boundaries])
ax.set_yticklabels([b[1] for b in mineral_boundaries])

for boundary, _ in mineral_boundaries[1:]:
    ax.axhline(boundary - 0.5, color="white", linewidth=1.5)

ax.set_xticks(range(len(channels)))
ax.set_xticklabels([f"{w}" for w in wavelengths], rotation=45)
ax.set_xlabel("Wavelength (nm)")
ax.set_title("Spectral Heatmap of All Training Scans (sorted by mineral)",
             fontweight="bold")

cbar = plt.colorbar(heatmap, ax=ax)
cbar.set_label("Reflectance Intensity")

plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "04_heatmap_all_scans.png"), dpi=150)
plt.close()


# ---- Chart 5: Scan log confidence (if present) ----
scan_log_path = os.path.join(DATA_DIR, "scan_log.csv")
if os.path.exists(scan_log_path):
    scan_log = pd.read_csv(scan_log_path)

    fig, ax = plt.subplots(figsize=(11, 6))
    for mineral_name in scan_log["mineral"].unique():
        subset = scan_log[scan_log["mineral"] == mineral_name]
        color = MINERAL_COLORS.get(mineral_name, "#999999")
        ax.scatter(subset.index, subset["confidence"],
                   color=color, s=120, alpha=0.85,
                   edgecolors="black", linewidth=0.8,
                   label=mineral_name)

    ax.axhline(85, color="gray", linestyle="--", alpha=0.5,
               label="High-confidence threshold (85%)")
    ax.set_xlabel("Scan Number")
    ax.set_ylabel("Confidence (%)")
    ax.set_title("Classification Confidence Across Field Scan Session",
                 fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "05_scan_confidence.png"), dpi=150)
    plt.close()


# ---- Summary ----
charts_made = sorted([f for f in os.listdir(CHARTS_DIR) if f.endswith(".png")])
print(f"Generated {len(charts_made)} charts in {CHARTS_DIR}")
for chart in charts_made:
    print(f"  {chart}")