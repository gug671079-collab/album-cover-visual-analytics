from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "train-00000-of-00001-f37f5042abc5be8d.parquet"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FEATURE_PATH = OUTPUT_DIR / "features" / "album_cover_features.csv"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"

RANDOM_STATE = 42
SAMPLES_PER_CLASS = 500

LABEL_NAMES = [
    "Blues",
    "Classical",
    "Country",
    "DeathMetal",
    "DoomMetal",
    "DrumNBass",
    "Electronic",
    "Folk",
    "Grime",
    "HeavyMetal",
    "HipHop",
    "Jazz",
    "LoFi",
    "Pop",
    "PsychedelicRock",
    "Punk",
    "Reggae",
    "Rock",
    "Soul",
    "Techno",
]

MODEL_FEATURES = [
    "mean_r",
    "mean_g",
    "mean_b",
    "std_r",
    "std_g",
    "std_b",
    "mean_h",
    "mean_s",
    "mean_v",
    "std_h",
    "std_s",
    "std_v",
    "brightness_mean",
    "brightness_std",
    "contrast",
    "colorfulness",
    "dark_ratio",
    "bright_ratio",
    "dominant_r",
    "dominant_g",
    "dominant_b",
    "edge_density",
]

APP_COMPARISON_FEATURES = [
    "brightness_mean",
    "mean_s",
    "contrast",
    "colorfulness",
    "dark_ratio",
    "bright_ratio",
    "edge_density",
]

FEATURE_LABELS = {
    "brightness_mean": "平均亮度",
    "mean_s": "平均饱和度",
    "contrast": "对比度",
    "colorfulness": "色彩丰富度",
    "dark_ratio": "暗部比例",
    "bright_ratio": "亮部比例",
    "edge_density": "边缘密度",
}
