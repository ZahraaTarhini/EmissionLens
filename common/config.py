"""Shared constants: one source of truth for app, training and monitoring."""

FEATURES = ["AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY", "CDP"]
TARGET = "CO"
OTHER_TARGET = "NOX"  # never a feature
YEAR_COL = "year"  # metadata only, never a feature

UNITS = {
    "AT": "°C", "AP": "mbar", "AH": "%", "AFDP": "mbar", "GTEP": "mbar",
    "TIT": "°C", "TAT": "°C", "TEY": "MWh", "CDP": "mbar",
}

# Plausible physical ranges (generous, wider than observed UCI ranges).
RANGES = {
    "AT": (-15.0, 55.0),
    "AP": (950.0, 1060.0),
    "AH": (0.0, 110.0),
    "AFDP": (0.0, 15.0),
    "GTEP": (10.0, 50.0),
    "TIT": (900.0, 1200.0),
    "TAT": (450.0, 650.0),
    "TEY": (80.0, 220.0),
    "CDP": (5.0, 25.0),
}
CO_MAX_PLAUSIBLE = 100.0

DEFAULT_MODEL_NAME = "emissionlens-co"
CHAMPION_ALIAS = "champion"

# Drift: shared by CT and live monitoring
N_BINS = 10
DRIFT_THRESHOLD = 0.20
DRIFT_WINDOW = 500
DRIFT_EVERY = 100

# Sample inputs (illustrative operating points, not real measurements)
PRESETS = {
    "Typical": dict(AT=6.86, AP=1007.9, AH=96.8, AFDP=3.5, GTEP=19.66, TIT=1059.2,
                    TAT=550.0, TEY=114.7, CDP=10.6),
    "High load": dict(AT=15.0, AP=1010.0, AH=70.0, AFDP=4.5, GTEP=25.0, TIT=1090.0,
                      TAT=535.0, TEY=135.0, CDP=13.0),
    "Low load": dict(AT=20.0, AP=1005.0, AH=60.0, AFDP=3.0, GTEP=18.0, TIT=1045.0,
                     TAT=548.0, TEY=105.0, CDP=10.0),
}
