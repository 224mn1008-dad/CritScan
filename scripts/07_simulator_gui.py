"""
CritScan Desktop Simulator.

A graphical interface that simulates the CritScan device workflow.
Allows users to perform virtual scans, view real-time classification
results, inspect spectral fingerprints, and review session history.
"""

import os
import random
import tkinter as tk
from tkinter import ttk
from datetime import datetime
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ---- Paths ----
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
MODELS_DIR = os.path.join(SCRIPT_DIR, "..", "models")

# ---- Configuration ----
REE_MINERALS = ["Monazite", "Xenotime", "Bastnasite", "Allanite"]

CHANNELS = [
    "ch_410nm", "ch_435nm", "ch_460nm", "ch_485nm", "ch_510nm", "ch_535nm",
    "ch_560nm", "ch_585nm", "ch_610nm", "ch_645nm", "ch_680nm", "ch_705nm",
    "ch_730nm", "ch_760nm", "ch_810nm", "ch_860nm", "ch_900nm", "ch_940nm",
]

WAVELENGTHS = [int(c.replace("ch_", "").replace("nm", "")) for c in CHANNELS]

MINERAL_FINGERPRINTS = {
    "Monazite": [120, 145, 165, 180, 195, 220, 240, 255, 270, 280, 285, 290, 285, 275, 260, 245, 225, 200],
    "Quartz":   [280, 285, 290, 295, 300, 305, 310, 315, 320, 325, 320, 315, 310, 305, 300, 295, 290, 285],
    "Xenotime": [130, 155, 175, 190, 210, 235, 250, 265, 275, 285, 290, 285, 275, 265, 250, 235, 215, 195],
    "Hematite": [80,  85,  90,  100, 120, 140, 165, 190, 215, 235, 250, 255, 250, 240, 225, 205, 185, 165],
    "Calcite":  [220, 230, 240, 250, 260, 270, 275, 280, 285, 285, 285, 280, 275, 270, 260, 250, 240, 230],
}

# ---- Theme ----
COLORS = {
    "bg_dark": "#0F1419",
    "bg_panel": "#1A1F2E",
    "bg_card": "#242938",
    "accent": "#00D9C5",
    "accent_hover": "#00B8A5",
    "text_primary": "#FFFFFF",
    "text_secondary": "#9CA3AF",
    "text_dim": "#6B7280",
    "ree": "#EF4444",
    "safe": "#10B981",
    "warning": "#F59E0B",
    "border": "#374151",
}


# ---- Sensor / GPS simulation ----
def read_sensor(mineral_hint=None):
    if mineral_hint is None or mineral_hint == "Random":
        mineral_hint = random.choice(list(MINERAL_FINGERPRINTS.keys()))
    fingerprint = MINERAL_FINGERPRINTS[mineral_hint]
    return [round(v * (1 + random.uniform(-0.10, 0.10)), 1) for v in fingerprint]


def read_gps():
    lat = round(22.2587 + random.uniform(-0.005, 0.005), 6)
    lon = round(84.9012 + random.uniform(-0.005, 0.005), 6)
    return lat, lon


# ---- CritScan App ----
class CritScanApp:
    def __init__(self, root):
        self.root = root
        self.root.title("CritScan — Portable Mineral Classifier (Simulator)")
        self.root.geometry("1200x780")
        self.root.configure(bg=COLORS["bg_dark"])
        self.root.minsize(1100, 720)

        # Load trained model
        model_path = os.path.join(MODELS_DIR, "mineral_model.pkl")
        try:
            self.model = joblib.load(model_path)
        except FileNotFoundError:
            self.model = None

        self.scan_count = 0
        self.scan_history = []

        self._build_ui()
        self._show_idle_state()

    # ---- UI construction ----
    def _build_ui(self):
        # Header bar
        header = tk.Frame(self.root, bg=COLORS["bg_panel"], height=70)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        tk.Label(header, text="CRITSCAN",
                 fg=COLORS["accent"], bg=COLORS["bg_panel"],
                 font=("Segoe UI", 22, "bold")).pack(side="left", padx=24)

        tk.Label(header, text="Portable Mineral Classifier",
                 fg=COLORS["text_secondary"], bg=COLORS["bg_panel"],
                 font=("Segoe UI", 11)).pack(side="left")

        # Status indicator on right
        self.status_label = tk.Label(header, text="● READY",
                                     fg=COLORS["safe"], bg=COLORS["bg_panel"],
                                     font=("Segoe UI", 11, "bold"))
        self.status_label.pack(side="right", padx=24)

        # Main content area
        main = tk.Frame(self.root, bg=COLORS["bg_dark"])
        main.pack(fill="both", expand=True, padx=16, pady=16)

        # Left column — controls
        left = tk.Frame(main, bg=COLORS["bg_panel"], width=320)
        left.pack(side="left", fill="y", padx=(0, 12))
        left.pack_propagate(False)

        self._build_controls(left)

        # Right column — results
        right = tk.Frame(main, bg=COLORS["bg_dark"])
        right.pack(side="left", fill="both", expand=True)

        self._build_result_panel(right)
        self._build_chart_panel(right)
        self._build_log_panel(right)

    def _build_controls(self, parent):
        # Section title
        tk.Label(parent, text="SCAN CONTROL",
                 fg=COLORS["text_secondary"], bg=COLORS["bg_panel"],
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=20, pady=(20, 8))

        # Mineral selector (for simulation testing)
        tk.Label(parent, text="Simulate mineral:",
                 fg=COLORS["text_primary"], bg=COLORS["bg_panel"],
                 font=("Segoe UI", 10)).pack(anchor="w", padx=20, pady=(4, 4))

        self.mineral_var = tk.StringVar(value="Random")

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Sim.TCombobox",
                        fieldbackground=COLORS["bg_card"],
                        background=COLORS["bg_card"],
                        foreground=COLORS["text_primary"],
                        arrowcolor=COLORS["accent"],
                        borderwidth=0)

        mineral_options = ["Random"] + list(MINERAL_FINGERPRINTS.keys())
        self.mineral_dropdown = ttk.Combobox(parent,
                                             textvariable=self.mineral_var,
                                             values=mineral_options,
                                             state="readonly",
                                             style="Sim.TCombobox",
                                             font=("Segoe UI", 10))
        self.mineral_dropdown.pack(fill="x", padx=20, pady=(0, 24))

        # Big SCAN button
        self.scan_button = tk.Button(parent, text="◉  SCAN",
                                     fg=COLORS["bg_dark"], bg=COLORS["accent"],
                                     activebackground=COLORS["accent_hover"],
                                     font=("Segoe UI", 16, "bold"),
                                     relief="flat", cursor="hand2",
                                     command=self.perform_scan, padx=20, pady=16)
        self.scan_button.pack(fill="x", padx=20)

        # Separator
        tk.Frame(parent, bg=COLORS["border"], height=1).pack(fill="x", padx=20, pady=24)

        # Device info section
        tk.Label(parent, text="DEVICE INFO",
                 fg=COLORS["text_secondary"], bg=COLORS["bg_panel"],
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=20, pady=(0, 8))

        info_lines = [
            ("Sensor", "AS7265x Triad"),
            ("Channels", "18 (UV–NIR)"),
            ("Range", "372–966 nm"),
            ("Model", "Random Forest"),
            ("Compute", "Raspberry Pi Zero 2W"),
        ]
        for label, value in info_lines:
            row = tk.Frame(parent, bg=COLORS["bg_panel"])
            row.pack(fill="x", padx=20, pady=2)
            tk.Label(row, text=label, fg=COLORS["text_dim"],
                     bg=COLORS["bg_panel"], font=("Segoe UI", 9)).pack(side="left")
            tk.Label(row, text=value, fg=COLORS["text_primary"],
                     bg=COLORS["bg_panel"], font=("Segoe UI", 9, "bold")).pack(side="right")

        # Spacer
        tk.Frame(parent, bg=COLORS["bg_panel"]).pack(fill="both", expand=True)

        # Footer in left panel
        tk.Label(parent, text=f"Session scans: 0",
                 fg=COLORS["text_dim"], bg=COLORS["bg_panel"],
                 font=("Segoe UI", 9)).pack(anchor="w", padx=20, pady=12)
        self.session_label = parent.winfo_children()[-1]

    def _build_result_panel(self, parent):
        result_frame = tk.Frame(parent, bg=COLORS["bg_panel"], height=180)
        result_frame.pack(fill="x", pady=(0, 12))
        result_frame.pack_propagate(False)

        # Mineral name (huge)
        self.mineral_label = tk.Label(result_frame, text="—",
                                      fg=COLORS["text_primary"],
                                      bg=COLORS["bg_panel"],
                                      font=("Segoe UI", 36, "bold"))
        self.mineral_label.pack(pady=(20, 4))

        # Confidence
        self.confidence_label = tk.Label(result_frame, text="Confidence: —",
                                         fg=COLORS["text_secondary"],
                                         bg=COLORS["bg_panel"],
                                         font=("Segoe UI", 14))
        self.confidence_label.pack(pady=(0, 8))

        # REE flag
        self.ree_label = tk.Label(result_frame, text="",
                                  fg=COLORS["text_dim"],
                                  bg=COLORS["bg_panel"],
                                  font=("Segoe UI", 11, "bold"))
        self.ree_label.pack(pady=4)

        # GPS line
        self.gps_label = tk.Label(result_frame, text="GPS: —",
                                  fg=COLORS["text_dim"],
                                  bg=COLORS["bg_panel"],
                                  font=("Segoe UI", 9))
        self.gps_label.pack(pady=(0, 16))

    def _build_chart_panel(self, parent):
        chart_frame = tk.Frame(parent, bg=COLORS["bg_panel"], height=260)
        chart_frame.pack(fill="x", pady=(0, 12))
        chart_frame.pack_propagate(False)

        tk.Label(chart_frame, text="SPECTRAL SIGNATURE",
                 fg=COLORS["text_secondary"], bg=COLORS["bg_panel"],
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=16, pady=(12, 4))

        # Matplotlib figure embedded
        self.fig = Figure(figsize=(8, 2.4), dpi=90, facecolor=COLORS["bg_panel"])
        self.ax = self.fig.add_subplot(111)
        self._reset_chart()

        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=(0, 12))

    def _build_log_panel(self, parent):
        log_frame = tk.Frame(parent, bg=COLORS["bg_panel"])
        log_frame.pack(fill="both", expand=True)

        tk.Label(log_frame, text="SCAN HISTORY",
                 fg=COLORS["text_secondary"], bg=COLORS["bg_panel"],
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=16, pady=(12, 4))

        # Scrollable text widget
        text_frame = tk.Frame(log_frame, bg=COLORS["bg_panel"])
        text_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        self.log_text = tk.Text(text_frame, bg=COLORS["bg_card"],
                                fg=COLORS["text_primary"],
                                font=("Consolas", 9), relief="flat",
                                wrap="word", padx=12, pady=8,
                                insertbackground=COLORS["accent"])
        self.log_text.pack(side="left", fill="both", expand=True)

        scrollbar = tk.Scrollbar(text_frame, command=self.log_text.yview,
                                 bg=COLORS["bg_panel"], troughcolor=COLORS["bg_dark"])
        scrollbar.pack(side="right", fill="y")
        self.log_text.config(yscrollcommand=scrollbar.set)

        self.log_text.insert("end", "No scans yet — click the SCAN button to begin.\n")
        self.log_text.config(state="disabled")

    # ---- States ----
    def _show_idle_state(self):
        if self.model is None:
            self.mineral_label.config(text="MODEL NOT FOUND", fg=COLORS["ree"])
            self.confidence_label.config(text="Run 04_train_model.py first.")
            self.scan_button.config(state="disabled")
            self.status_label.config(text="● NO MODEL", fg=COLORS["ree"])

    def _reset_chart(self):
        self.ax.clear()
        self.ax.set_facecolor(COLORS["bg_panel"])
        self.ax.tick_params(colors=COLORS["text_dim"], labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_color(COLORS["border"])
        self.ax.spines["top"].set_visible(False)
        self.ax.spines["right"].set_visible(False)
        self.ax.set_xlabel("Wavelength (nm)", color=COLORS["text_dim"], fontsize=9)
        self.ax.set_ylabel("Reflectance", color=COLORS["text_dim"], fontsize=9)
        self.ax.grid(True, alpha=0.15, color=COLORS["border"])

    def _update_chart(self, spectral_values, mineral_color):
        self._reset_chart()
        self.ax.bar(WAVELENGTHS, spectral_values,
                    width=22, color=mineral_color, alpha=0.85,
                    edgecolor=mineral_color, linewidth=1)
        self.ax.set_ylim(0, max(spectral_values) * 1.15)
        self.fig.tight_layout()
        self.canvas.draw()

    # ---- Scan logic ----
    def perform_scan(self):
        if self.model is None:
            return

        self.status_label.config(text="● SCANNING…", fg=COLORS["warning"])
        self.scan_button.config(state="disabled", text="SCANNING…")
        self.root.update()

        # Brief delay to simulate real scan timing
        self.root.after(500, self._execute_scan)

    def _execute_scan(self):
        # Read fake sensor + GPS
        hint = self.mineral_var.get()
        spectral_values = read_sensor(hint)
        lat, lon = read_gps()

        # Classify
        scan_df = pd.DataFrame([spectral_values], columns=CHANNELS)
        predicted = self.model.predict(scan_df)[0]
        confidence = max(self.model.predict_proba(scan_df)[0]) * 100
        is_ree = predicted in REE_MINERALS

        # Mineral colors
        mineral_colors = {
            "Monazite": "#A855F7", "Xenotime": "#EC4899",
            "Quartz": "#3B82F6", "Hematite": "#F97316", "Calcite": "#22C55E",
        }
        color = mineral_colors.get(predicted, COLORS["accent"])

        # Update display
        self.mineral_label.config(text=predicted.upper(), fg=color)
        self.confidence_label.config(text=f"Confidence: {confidence:.1f}%")

        if is_ree:
            self.ree_label.config(text="⚠  REE INDICATOR — RECOMMEND LAB ANALYSIS",
                                  fg=COLORS["ree"])
        else:
            self.ree_label.config(text="Non-REE mineral", fg=COLORS["safe"])

        self.gps_label.config(text=f"GPS: {lat}, {lon}   |   {datetime.now().strftime('%H:%M:%S')}")

        # Update chart
        self._update_chart(spectral_values, color)

        # Update log
        self.scan_count += 1
        self.session_label.config(text=f"Session scans: {self.scan_count}")

        timestamp = datetime.now().strftime("%H:%M:%S")
        ree_tag = "[REE]" if is_ree else "     "
        log_line = f"#{self.scan_count:02d}  {timestamp}  {ree_tag}  {predicted:<12s}  {confidence:5.1f}%   ({lat}, {lon})\n"

        self.log_text.config(state="normal")
        if self.scan_count == 1:
            self.log_text.delete("1.0", "end")
        self.log_text.insert("end", log_line)
        self.log_text.see("end")
        self.log_text.config(state="disabled")

        # Save to CSV
        self._save_scan(spectral_values, lat, lon, predicted, confidence, is_ree)

        # Reset button
        self.scan_button.config(state="normal", text="◉  SCAN")
        self.status_label.config(text="● READY", fg=COLORS["safe"])

    def _save_scan(self, spectral_values, lat, lon, mineral, confidence, is_ree):
        os.makedirs(DATA_DIR, exist_ok=True)
        log_file = os.path.join(DATA_DIR, "scan_log.csv")

        entry = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                 "lat": lat, "lon": lon}
        entry.update(dict(zip(CHANNELS, spectral_values)))
        entry["mineral"] = mineral
        entry["confidence"] = round(confidence, 1)
        entry["is_ree"] = is_ree

        log_df = pd.DataFrame([entry])
        if os.path.exists(log_file):
            log_df.to_csv(log_file, mode="a", header=False, index=False)
        else:
            log_df.to_csv(log_file, index=False)


# ---- Entry point ----
if __name__ == "__main__":
    root = tk.Tk()
    app = CritScanApp(root)
    root.mainloop()