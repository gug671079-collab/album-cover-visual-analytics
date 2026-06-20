from __future__ import annotations

import math
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import numpy as np
from PIL import Image, ImageFilter, ImageOps


def decode_image(image_value: Any, project_root: Path | None = None) -> Image.Image:
    if isinstance(image_value, dict):
        image_bytes = image_value.get("bytes")
        image_path = image_value.get("path")
    else:
        image_bytes = getattr(image_value, "bytes", None)
        image_path = getattr(image_value, "path", None)

    if image_bytes:
        return Image.open(BytesIO(image_bytes)).convert("RGB")

    if image_path:
        candidate = Path(image_path)
        if not candidate.is_absolute() and project_root is not None:
            candidate = project_root / candidate
        return Image.open(candidate).convert("RGB")

    raise ValueError("Image record has neither bytes nor path.")


def dominant_rgb(image: Image.Image) -> tuple[float, float, float]:
    small = image.resize((64, 64))
    quantized = small.quantize(colors=1, method=Image.Quantize.MEDIANCUT)
    palette = quantized.getpalette()
    if not palette:
        return 0.0, 0.0, 0.0
    return float(palette[0]), float(palette[1]), float(palette[2])


def calculate_edge_density(image: Image.Image) -> float:
    gray = ImageOps.grayscale(image.resize((128, 128)))
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_array = np.asarray(edges, dtype=np.float32) / 255.0
    return float((edge_array > 0.18).mean())


def extract_visual_features(image: Image.Image) -> dict[str, float]:
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size

    array = np.asarray(image, dtype=np.float32)
    rgb_normalized = array / 255.0
    hsv = mcolors.rgb_to_hsv(rgb_normalized)

    red = array[:, :, 0]
    green = array[:, :, 1]
    blue = array[:, :, 2]
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    brightness = 0.299 * red + 0.587 * green + 0.114 * blue
    red_green = np.abs(red - green)
    yellow_blue = np.abs(0.5 * (red + green) - blue)
    colorfulness = math.sqrt(
        float(red_green.std() ** 2 + yellow_blue.std() ** 2)
    ) + 0.3 * math.sqrt(
        float(red_green.mean() ** 2 + yellow_blue.mean() ** 2)
    )
    dominant_red, dominant_green, dominant_blue = dominant_rgb(image)

    return {
        "width": float(width),
        "height": float(height),
        "aspect_ratio": float(width / height) if height else float("nan"),
        "mean_r": float(red.mean()),
        "mean_g": float(green.mean()),
        "mean_b": float(blue.mean()),
        "std_r": float(red.std()),
        "std_g": float(green.std()),
        "std_b": float(blue.std()),
        "mean_h": float(hue.mean()),
        "mean_s": float(saturation.mean()),
        "mean_v": float(value.mean()),
        "std_h": float(hue.std()),
        "std_s": float(saturation.std()),
        "std_v": float(value.std()),
        "brightness_mean": float(brightness.mean()),
        "brightness_std": float(brightness.std()),
        "contrast": float(brightness.std()),
        "colorfulness": float(colorfulness),
        "dark_ratio": float((brightness < 50).mean()),
        "bright_ratio": float((brightness > 205).mean()),
        "dominant_r": dominant_red,
        "dominant_g": dominant_green,
        "dominant_b": dominant_blue,
        "edge_density": calculate_edge_density(image),
    }
