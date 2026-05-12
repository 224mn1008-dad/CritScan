"""
Data handling utilities using pandas.

Demonstrates the data operations used throughout CritScan:
CSV read/write, filtering, grouping, sorting, and aggregation.
"""

import os
import pandas as pd

# ---- Path setup ----
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)


# ---- Sample dataset ----
scans = [
    {"timestamp": "2026-04-30 09:15:22", "lat": 22.2587, "lon": 84.9012, "mineral": "Monazite",   "confidence": 87},
    {"timestamp": "2026-04-30 09:18:45", "lat": 22.2589, "lon": 84.9015, "mineral": "Quartz",     "confidence": 95},
    {"timestamp": "2026-04-30 09:22:10", "lat": 22.2592, "lon": 84.9019, "mineral": "Xenotime",   "confidence": 78},
    {"timestamp": "2026-04-30 09:25:38", "lat": 22.2595, "lon": 84.9022, "mineral": "Hematite",   "confidence": 82},
    {"timestamp": "2026-04-30 09:28:55", "lat": 22.2598, "lon": 84.9025, "mineral": "Bastnasite", "confidence": 91},
    {"timestamp": "2026-04-30 09:32:14", "lat": 22.2601, "lon": 84.9028, "mineral": "Calcite",    "confidence": 88},
    {"timestamp": "2026-04-30 09:35:42", "lat": 22.2604, "lon": 84.9031, "mineral": "Monazite",   "confidence": 73},
    {"timestamp": "2026-04-30 09:39:08", "lat": 22.2607, "lon": 84.9034, "mineral": "Quartz",     "confidence": 92},
    {"timestamp": "2026-04-30 09:42:33", "lat": 22.2610, "lon": 84.9037, "mineral": "Xenotime",   "confidence": 85},
    {"timestamp": "2026-04-30 09:45:55", "lat": 22.2613, "lon": 84.9040, "mineral": "Magnetite",  "confidence": 89},
]

df = pd.DataFrame(scans)
df.to_csv(os.path.join(DATA_DIR, "scan_database.csv"), index=False)


# ---- Read back from CSV ----
data = pd.read_csv(os.path.join(DATA_DIR, "scan_database.csv"))


# ---- Basic statistics ----
print(f"Total scans: {len(data)}")
print(f"Average confidence: {data['confidence'].mean():.1f}%")
print(f"Highest confidence: {data['confidence'].max()}%")
print(f"Lowest confidence: {data['confidence'].min()}%")


# ---- Filter REE-bearing minerals ----
REE_MINERALS = ["Monazite", "Xenotime", "Bastnasite", "Allanite"]
ree_scans = data[data["mineral"].isin(REE_MINERALS)]
print(f"\nREE-bearing scans: {len(ree_scans)} / {len(data)}")


# ---- Combined filter: REE + high confidence ----
priority = data[
    (data["mineral"].isin(REE_MINERALS)) & (data["confidence"] > 80)
]
priority.to_csv(os.path.join(DATA_DIR, "priority_scans.csv"), index=False)
print(f"Priority scans (REE + confidence > 80%): {len(priority)}")


# ---- Aggregation ----
print("\nScan count per mineral:")
print(data["mineral"].value_counts())

print("\nAverage confidence per mineral:")
print(data.groupby("mineral")["confidence"].mean().round(1))


# ---- Add REE flag column and save enhanced dataset ----
data["is_ree"] = data["mineral"].isin(REE_MINERALS)
data.to_csv(os.path.join(DATA_DIR, "scan_database_enhanced.csv"), index=False)
print("\nEnhanced dataset saved with is_ree column.")