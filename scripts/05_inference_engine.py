"""
Real-time mineral classification inference engine.

Loads the trained classification model and performs real-time mineral
identification from spectral sensor readings. Logs all scans with
GPS coordinates and timestamp to a CSV file for field session tracking.

Currently uses simulated sensor and GPS data. When hardware is integrated,
the read_sensor() and read_gps() functions will be replaced with real
AS7265x and Neo-6M driver calls; the rest of the pipeline is unchanged.
"""

import os
import random
import time
from datetime import datetime
import pandas as pd
import joblib

# ---- Path setup ----
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
MODELS_DIR = os.path.join(SCRIPT_DIR, "..", "models")
os.makedirs(DATA_DIR, exist_ok=True)


# ---- Configuration ----
REE_MINERALS = ["Monazite", "Xenotime", "Bastnasite", "Allanite"]

CHANNELS = [
    "ch_410nm", "ch_435nm", "ch_460nm", "ch_485nm", "ch_510nm", "ch_535nm",
    "ch_560nm", "ch_585nm", "ch_610nm", "ch_645nm", "ch_680nm", "ch_705nm",
    "ch_730nm", "ch_760nm", "ch_810nm", "ch_860nm", "ch_900nm", "ch_940nm",
]

MINERAL_FINGERPRINTS = {
    "Monazite": [120, 145, 165, 180, 195, 220, 240, 255, 270, 280, 285, 290, 285, 275, 260, 245, 225, 200],
    "Quartz":   [280, 285, 290, 295, 300, 305, 310, 315, 320, 325, 320, 315, 310, 305, 300, 295, 290, 285],
    "Xenotime": [130, 155, 175, 190, 210, 235, 250, 265, 275, 285, 290, 285, 275, 265, 250, 235, 215, 195],
    "Hematite": [80,  85,  90,  100, 120, 140, 165, 190, 215, 235, 250, 255, 250, 240, 225, 205, 185, 165],
    "Calcite":  [220, 230, 240, 250, 260, 270, 275, 280, 285, 285, 285, 280, 275, 270, 260, 250, 240, 230],
}


# ---- Load trained model ----
model_path = os.path.join(MODELS_DIR, "mineral_model.pkl")
try:
    model = joblib.load(model_path)
except FileNotFoundError:
    print(f"Model file not found at {model_path}")
    print("Run 04_train_model.py first to generate the trained model.")
    raise SystemExit(1)


# ---- Sensor interface (simulated; replace with hardware driver) ----
def read_sensor(mineral_hint=None):
    """Returns an 18-channel spectral reading. Simulated for development."""
    if mineral_hint is None:
        mineral_hint = random.choice(list(MINERAL_FINGERPRINTS.keys()))
    fingerprint = MINERAL_FINGERPRINTS[mineral_hint]
    return [round(v * (1 + random.uniform(-0.10, 0.10)), 1) for v in fingerprint]


def read_gps():
    """Returns (latitude, longitude). Simulated for development."""
    base_lat, base_lon = 22.2587, 84.9012
    lat = base_lat + random.uniform(-0.005, 0.005)
    lon = base_lon + random.uniform(-0.005, 0.005)
    return round(lat, 6), round(lon, 6)


# ---- Classification ----
def classify(spectral_values):
    """Classifies a spectral reading and returns (mineral, confidence, is_ree)."""
    scan_df = pd.DataFrame([spectral_values], columns=CHANNELS)
    predicted_mineral = model.predict(scan_df)[0]
    probabilities = model.predict_proba(scan_df)[0]
    confidence = max(probabilities) * 100
    is_ree = predicted_mineral in REE_MINERALS
    return predicted_mineral, confidence, is_ree


# ---- Logging ----
def log_scan(spectral_values, lat, lon, mineral, confidence, is_ree):
    """Appends a scan record to scan_log.csv."""
    log_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "lat": lat,
        "lon": lon,
    }
    log_entry.update(dict(zip(CHANNELS, spectral_values)))
    log_entry["mineral"] = mineral
    log_entry["confidence"] = round(confidence, 1)
    log_entry["is_ree"] = is_ree

    log_file = os.path.join(DATA_DIR, "scan_log.csv")
    log_df = pd.DataFrame([log_entry])

    if os.path.exists(log_file):
        log_df.to_csv(log_file, mode="a", header=False, index=False)
    else:
        log_df.to_csv(log_file, index=False)


# ---- Scan workflow ----
def perform_scan(scan_number, mineral_hint=None):
    """Executes a full scan: read sensor, get GPS, classify, log, display."""
    print(f"\nScan #{scan_number}")
    print("-" * 40)

    spectral_values = read_sensor(mineral_hint)
    lat, lon = read_gps()
    mineral, confidence, is_ree = classify(spectral_values)

    print(f"  GPS:        {lat}, {lon}")
    print(f"  Mineral:    {mineral}")
    print(f"  Confidence: {confidence:.1f}%")
    print(f"  REE flag:   {'YES — recommend lab analysis' if is_ree else 'No'}")

    log_scan(spectral_values, lat, lon, mineral, confidence, is_ree)
    return mineral, confidence, is_ree


# ---- Demo session ----
if __name__ == "__main__":
    test_minerals = ["Monazite", "Quartz", "Xenotime", "Hematite", "Calcite", None]

    print("Starting field scan session")
    print("=" * 40)

    for i, hint in enumerate(test_minerals, 1):
        perform_scan(i, hint)
        time.sleep(0.3)

    print("\n" + "=" * 40)
    print("Session complete.")
    print(f"Log file: {os.path.join(DATA_DIR, 'scan_log.csv')}")