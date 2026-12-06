"""Shared paths, predictor lists, and random-forest settings."""

import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("LAKE_MP_ROOT", Path(__file__).resolve().parents[2])).resolve()
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "outputs"

TARGET_VARIABLE = "ln"

MODEL_FEATURES = [
    "Lake_area",
    "Shore_dev",
    "Vol_total",
    "Res_time",
    "Total_POP_SERVED",
    "Average_DF",
    "Primary_Waste_Discharge",
    "Secondary_Waste_Discharge",
    "Advanced_Waste_Discharge",
    "RSE_paved",
    "RSE_gravel",
    "RSE_other",
    "prec",
    "emis_tyre_TSP_HEG",
    "emis_brake_TSP_HEG",
    "PM2_5",
    "PM10",
    "Mismanaged",
    "Total_Plast",
    "fish_gdp_sqkm",
    "Cultivated_land",
    "Artificial_surface",
]

FEATURE_GROUPS = {
    "Atmospheric": [
        "prec",
        "emis_tyre_TSP_HEG",
        "emis_brake_TSP_HEG",
        "PM2_5",
        "PM10",
    ],
    "Hydrological": [
        "Total_POP_SERVED",
        "Average_DF",
        "Primary_Waste_Discharge",
        "Secondary_Waste_Discharge",
        "Advanced_Waste_Discharge",
    ],
    "Watershed": [
        "Mismanaged",
        "Total_Plast",
        "fish_gdp_sqkm",
        "Cultivated_land",
        "Artificial_surface",
    ],
}

RF_PARAMS = {
    "bootstrap": True,
    "max_depth": 10,
    "max_features": 0.5,
    "min_samples_leaf": 1,
    "min_samples_split": 10,
    "n_estimators": 500,
    "random_state": 42,
    "n_jobs": -1,
    "oob_score": False,
}

RANDOM_STATE = 42
SURFACE_LAYER_DEPTH_M = 5.0
