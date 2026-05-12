"""
Synthetic spectral training data generator.

Generates simulated AS7265x 18-channel spectral readings for known minerals.
Used to train the classification model during development before real
sensor data is available. Each mineral has a defined spectral fingerprint
with realistic noise applied to simulate sensor variability.
"""

import os
import random
import numpy as np
import pandas as pd

# ---- Path setup ----
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)


# ---- AS7265x channel wavelengths (nanometers) ----
CHANNELS = [
    "ch_410nm", "ch_435nm", "ch_460nm", "ch_485nm", "ch_510nm", "ch_535nm",
    "ch_560nm", "ch_585nm", "ch_610nm", "ch_645nm", "ch_680nm", "ch_705nm",
    "ch_730nm", "ch_760nm", "ch_810nm", "ch_860nm", "ch_900nm", "ch_940nm",
]


# ---- Reference spectral fingerprints per mineral ----
MINERAL_FINGERPRINTS = {
    "Monazite": [120, 145, 165, 180, 195, 220, 240, 255, 270, 280, 285, 290, 285, 275, 260, 245, 225, 200],
    "Quartz":   [280, 285, 290, 295, 300, 305, 310, 315, 320, 325, 320, 315, 310, 305, 300, 295, 290, 285],
    "Xenotime": [130, 155, 175, 190, 210, 235, 250, 265, 275, 285, 290, 285, 275, 265, 250, 235, 215, 195],
    "Hematite": [80,  85,  90,  100, 120, 140, 165, 190, 215, 235, 250, 255, 250, 240, 225, 205, 185, 165],
    "Calcite":  [220, 230, 240, 250, 260, 270, 275, 280, 285, 285, 285, 280, 275, 270, 260, 250, 240, 230],
}

SCANS_PER_MINERAL = 50
NOISE_RANGE = 0.10   # +/- 10% sensor noise

# ---- Reproducibility ----
random.seed(42)
np.random.seed(42)


def generate_noisy_scan(fingerprint, noise_range=NOISE_RANGE):
    """Apply random noise to a fingerprint to simulate sensor reading variation."""
    return [
        round(value * (1 + np.random.uniform(-noise_range, noise_range)), 1)
        for value in fingerprint
    ]


# ---- Generate dataset ----
all_scans = []

for mineral_name, fingerprint in MINERAL_FINGERPRINTS.items():
    print(f"Generating {SCANS_PER_MINERAL} scans for {mineral_name}")
    for _ in range(SCANS_PER_MINERAL):
        scan_record = dict(zip(CHANNELS, generate_noisy_scan(fingerprint)))
        scan_record["mineral"] = mineral_name
        all_scans.append(scan_record)


# ---- Build dataframe, shuffle, save ----
df = pd.DataFrame(all_scans)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

output_path = os.path.join(DATA_DIR, "mineral_training_data.csv")
df.to_csv(output_path, index=False)

print(f"\nGenerated {len(df)} total scans across {len(MINERAL_FINGERPRINTS)} minerals")
print(f"Saved to: {output_path}")
print("\nClass distribution:")
print(df["mineral"].value_counts())