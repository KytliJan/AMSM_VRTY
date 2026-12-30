"""Centralized project configuration."""

from pathlib import Path

DATA_PATH = Path("data/VRTY_student.pkl")
FEATURE_CACHE_PATH = Path("data/features_v1.npy")
SEGMENTED_FEATURE_CACHE_PATH = Path("data/features_segmented_v1.npy")
DIAGNOSTICS_DIR = Path("graphs/diagnostika")

RANDOM_STATE = 42
NUMBER_OF_CHANNELS = 4
NUMBER_OF_CLASSES = 5
NUMBER_OF_SEGMENTS = 6
FEATURES_PER_SEGMENT = 4
EXPECTED_FEATURE_COUNT = 56
EXPECTED_SEGMENTED_FEATURE_COUNT = 96

# Feature selection and classification are intentionally restricted to
# the original classes 1, 2 and 3 for experiments B2-B4.
TARGET_CLASSES = (1, 2, 3)
FEATURE_COUNTS = (5, 10, 15)
