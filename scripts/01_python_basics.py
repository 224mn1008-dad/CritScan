"""
Python fundamentals reference module.

Demonstrates core Python concepts used throughout the CritScan project:
variables, lists, dictionaries, loops, conditionals, and functions.
Used internally for development reference and onboarding.
"""

# ---- Variables ----
mineral_name = "Monazite"
confidence = 87.5
is_ree = True

print("Mineral detected:", mineral_name)
print("Confidence:", confidence, "%")
print("Is REE indicator?", is_ree)


# ---- Lists ----
spectral_readings = [120, 145, 167, 189, 201, 234, 256, 278, 290,
                     305, 312, 298, 280, 265, 240, 220, 195, 170]

print("\nTotal channels:", len(spectral_readings))
print("First reading:", spectral_readings[0])
print("Last reading:", spectral_readings[-1])
print("Highest reading:", max(spectral_readings))
print("Lowest reading:", min(spectral_readings))


# ---- Conditionals ----
if confidence > 80:
    print("\nHigh confidence — trustworthy result")
elif confidence > 60:
    print("\nMedium confidence — verify in lab")
else:
    print("\nLow confidence — rescan needed")


# ---- Functions ----
def check_ree_status(mineral):
    """Returns whether a mineral is classified as REE-bearing."""
    ree_minerals = ["Monazite", "Xenotime", "Bastnasite", "Allanite"]
    if mineral in ree_minerals:
        return "REE INDICATOR — Send to lab"
    return "Not REE-bearing"


print("\nREE Status Check:")
print("Monazite:", check_ree_status("Monazite"))
print("Quartz:", check_ree_status("Quartz"))
print("Xenotime:", check_ree_status("Xenotime"))
print("Calcite:", check_ree_status("Calcite"))


# ---- Dictionaries ----
scan_result = {
    "mineral": "Monazite",
    "confidence": 87.5,
    "is_ree": True,
    "gps_lat": 22.2587,
    "gps_lon": 84.9012,
    "timestamp": "2026-04-30 14:32:18"
}

print("\nScan Record:")
for key, value in scan_result.items():
    print(f"  {key}: {value}")


# ---- Aggregation over a list of dictionaries ----
all_scans = [
    {"mineral": "Monazite", "confidence": 87, "lat": 22.25, "lon": 84.90},
    {"mineral": "Quartz", "confidence": 92, "lat": 22.26, "lon": 84.91},
    {"mineral": "Xenotime", "confidence": 78, "lat": 22.27, "lon": 84.92},
    {"mineral": "Calcite", "confidence": 88, "lat": 22.28, "lon": 84.93},
    {"mineral": "Monazite", "confidence": 90, "lat": 22.29, "lon": 84.94},
]

ree_minerals = ["Monazite", "Xenotime", "Bastnasite"]
ree_count = sum(1 for scan in all_scans if scan["mineral"] in ree_minerals)

print(f"\nTotal scans: {len(all_scans)}")
print(f"REE-bearing scans: {ree_count}")