# CritScan

A low-cost, AI-enabled portable spectral device for real-time field identification and classification of critical minerals and REE-bearing rocks.

## Overview

CritScan is a handheld Raspberry Pi-based device that uses an 18-channel spectral sensor (AS7265x) and a trained machine learning classifier to identify minerals in the field — without internet or laboratory equipment. Each scan takes under one second, and every reading is automatically GPS-tagged and logged for spatial mineral mapping.

The device costs under ₹15,000 to build, compared to ₹5–20 lakh for commercial portable XRF instruments.

## Problem

Identifying REE-bearing rocks and critical mineral deposits in the field currently requires expensive laboratory analysis (XRF, ICP-MS) that costs lakhs of rupees and takes days to weeks. There is no affordable, portable, AI-powered solution in the Indian market for real-time mineral screening during field surveys.

## How It Works

1. **Scan** — the AS7265x sensor reads 18 spectral channels (UV to NIR) from a rock sample
2. **Classify** — a Random Forest model running locally on the Raspberry Pi predicts the mineral type
3. **Flag** — REE-bearing minerals (Monazite, Xenotime, Bastnasite) are automatically flagged
4. **Log** — every reading is saved with GPS coordinates and timestamp to a CSV database
5. **Map** — scan data is visualized on a web dashboard showing mineral distribution spatially

## Hardware

| Component | Purpose |
|-----------|---------|
| Raspberry Pi Zero 2W | Main computing unit |
| SparkFun AS7265x Triad | 18-channel spectral sensor (372–966nm) |
| Waveshare 3.5" TFT LCD | Display for results |
| u-blox Neo-6M | GPS module for location tagging |
| 2x 18650 Li-ion cells | Battery power (6–8 hrs) |
| TP4056 + MT3608 | Charging and voltage regulation |

## Software

| Component | Technology |
|-----------|-----------|
| Language | Python 3.13 |
| ML model | scikit-learn Random Forest classifier |
| Data handling | pandas |
| Visualization | matplotlib |
| Model format | joblib (.pkl) |

## Project Structure

CritScan/
├── README.md
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── 01_python_basics.py          # Python reference module
│   ├── 02_data_handling.py          # Data operations with pandas
│   ├── 03_generate_training_data.py # Synthetic spectral data generator
│   ├── 04_train_model.py            # Model training and evaluation
│   ├── 05_inference_engine.py       # Real-time classification engine
│   └── 06_visualize_spectra.py      # Publication-quality chart generator
├── data/
│   ├── mineral_training_data.csv    # Training dataset (250 scans)
│   └── scan_log.csv                 # Field session log
├── models/
│   └── mineral_model.pkl            # Trained classifier
└── charts/
├── 01_mineral_fingerprints.png
├── 02_individual_profiles.png
├── 03_monazite_vs_quartz.png
├── 04_heatmap_all_scans.png
└── 05_scan_confidence.png

## Current Results

- Classification accuracy: **98%** on test data (5 mineral classes)
- Inference time: **< 500ms** per scan
- Minerals supported: Monazite (REE), Xenotime (REE), Quartz, Hematite, Calcite
- REE detection: Automatic flagging with confidence percentage

## Sample Output

Scan #1
GPS:        22.259701, 84.901220
Mineral:    Monazite
Confidence: 83.0%
REE flag:   YES — recommend lab analysis

## Setup

```bash
# Clone the repository
git clone https://github.com/224mn1008-dad/CritScan.git
cd CritScan

# Install dependencies
pip install -r requirements.txt

# Generate training data
python scripts/03_generate_training_data.py

# Train the model
python scripts/04_train_model.py

# Run the inference engine
python scripts/05_inference_engine.py

# Generate visualization charts
python scripts/06_visualize_spectra.py
```

## TEXMiN Problem Statement

This project addresses **TEXMiN Problem Statement A(i)6**: REE and PGE exploration using AI and hyperspectral data, under the FTBI–TEXMiN Mining CPS Center of Excellence at NIT Rourkela.

## Author

**Deependra Kumar Dwivedi**
M.Tech Mining Engineering (2nd Year), NIT Rourkela
Roll No: 224MN1008

Faculty Mentor: Prof. Singam Jayanthu, Department of Mining Engineering, NIT Rourkela

## License

This project is developed under the FTBI–TEXMiN CoE Pre-Incubation Program. All intellectual property rights are governed by the FTBI–TEXMiN IP Policy.