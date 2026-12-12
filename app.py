from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import streamlit as st

from task_01_color_processing.grayscale import convert_to_grayscale
from task_01_color_processing.rgb_separation import separate_channels
from task_02_arithmetic.arithmetic import (
    Addition_Default,
    Division_default,
    Multiplication_Default,
    Subtraction_Default,
    apply_operation,
)
from task_03_solarization.solarization import Solarization_Threshold, solarize
from task_04_channel_elimination.channel_elimination import Channels, eliminate_channel
from task_05_histogram.histogram import stretch_histogram
from task_06_noise_reduction.noise import add_salt_and_pepper_noise
from task_06_noise_reduction.smoothing import Median_kernel, median_filter
from task_07_sharpening.sharpening import (
    average_blur,
    laplacian_kernel,
    laplacian_sharpening,
)
from task_08_edge_detection.edge_detection import sobel
from task_09_morphology_segmentation.morphology_segmentation import (
    closing,
    dilation,
    erosion,
    make_kernel,
    opening,
)


BACKGROUND = "#0D0B0D"
SURFACE = "#191316"
DARK_WINE = "#491526"
PRIMARY_WINE = "#781F3A"
ROSE_WINE = "#A83D59"
TEXT = "#E8DDE1"


FILTERS = (
    ("grayscale", "Grayscale"),
    ("rgb_separation", "RGB Separation"),
    ("addition", "Addition"),
    ("subtraction", "Subtraction"),
    ("multiplication", "Multiplication"),
    ("division", "Division"),
    ("solarization", "Solarization"),
    ("remove_red", "Remove Red"),
    ("remove_green", "Remove Green"),
    ("remove_blue", "Remove Blue"),
    ("histogram_stretching", "Histogram Stretching"),
    ("salt_pepper_noise", "Salt & Pepper Noise"),
    ("median_filter", "Median Filter"),
    ("sharpening", "Sharpening"),
    ("sobel", "Sobel Edge Detection"),
    ("erosion", "Erosion"),
    ("dilation", "Dilation"),
    ("opening", "Opening"),
    ("closing", "Closing"),
)

FILTER_LABELS = [label for _, label in FILTERS]
FILTER_IDS = {label: filter_id for filter_id, label in FILTERS}

ARITHMETIC_OPTIONS = {
    "addition": ("Addition", Addition_Default),
    "subtraction": ("Subtraction", Subtraction_Default),
    "multiplication": ("Multiplication", Multiplication_Default),
    "division": ("Division", Division_default),
}

MORPHOLOGY_FUNCTIONS = {
    "erosion": erosion,
    "dilation": dilation,
    "opening": opening,
    "closing": closing,
}


CSS = f"""
<style>
:root {{
    --pixel-background: {BACKGROUND};
    --pixel-surface: {SURFACE};
    --pixel-dark-wine: {DARK_WINE};
    --pixel-primary: {PRIMARY_WINE};
    --pixel-accent: {ROSE_WINE};
    --pixel-text: {TEXT};
}}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {{
    background: var(--pixel-background);
    color: var(--pixel-text);
}}

[data-testid="stHeader"] {{
    background: var(--pixel-background);
}}

.block-container {{
    max-width: 1180px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}}

h1, h2, h3, p, label, [data-testid="stMarkdownContainer"] {{
    color: var(--pixel-text);
}}

[data-baseweb="select"] > div {{
    background-color: var(--pixel-surface);
    border-color: var(--pixel-dark-wine);
    color: var(--pixel-text);
}}

[data-baseweb="popover"] ul {{
    background-color: var(--pixel-surface);
}}

[data-baseweb="popover"] li {{
    color: var(--pixel-text);
}}

[data-testid="stFileUploader"] section {{
    background-color: var(--pixel-surface);
    border: 1px solid var(--pixel-dark-wine);
    border-radius: 0.75rem;
}}

[data-testid="stFileUploader"] section:hover {{
    border-color: var(--pixel-accent);
}}

[data-testid="stFileUploaderDropzoneInstructions"] {{
    color: var(--pixel-text);
}}

div.stButton > button {{
    width: 100%;
    background-color: var(--pixel-primary);
    border: 1px solid var(--pixel-primary);
    border-radius: 0.6rem;
    color: var(--pixel-text);
    font-weight: 600;
}}

div.stButton > button:hover {{
    background-color: var(--pixel-accent);
    border-color: var(--pixel-accent);
    color: var(--pixel-text);
}}

[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: var(--pixel-surface);
    border-color: var(--pixel-dark-wine);
}}
</style>
"""


def decode_image(image_bytes: bytes) -> dict[str, np.ndarray]:
    """Decode uploaded bytes with OpenCV and normalize channels with NumPy."""
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    if encoded.size == 0:
        raise ValueError("The uploaded file is empty.")

    decoded = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError("The uploaded file could not be decoded as an image.")
    if decoded.dtype != np.uint8:
        raise ValueError("Pixel Lab currently supports 8-bit images only.")

    if decoded.ndim == 2:
        bgr = np.repeat(decoded[:, :, None], 3, axis=2)
    elif decoded.ndim == 3 and decoded.shape[2] in (3, 4):
        bgr = decoded[:, :, :3]
    else:
        raise ValueError("The image must be grayscale, RGB, or RGBA.")

    bgr = np.ascontiguousarray(bgr)
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    return {"rgb": rgb, "bgr": bgr}


def rgb_to_gray(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image to grayscale using NumPy only."""
    return (
        0.299 * image[:, :, 0]
        + 0.587 * image[:, :, 1]
        + 0.114 * image[:, :, 2]
    )


def binary_from_rgb(image: np.ndarray) -> np.ndarray:
    """Match Task 09's default binary threshold without using its Pillow loader."""
    gray = rgb_to_gray(image)
    return (gray > 128).astype(np.uint8)


def median_filter_rgb(image: np.ndarray) -> np.ndarray:
    """Apply the protected two-dimensional median function per RGB channel."""
    filtered_channels = [
        median_filter(image[:, :, channel], size=Median_kernel)
        for channel in range(image.shape[2])
    ]
    return np.stack(filtered_channels, axis=2)


def prepare_for_display(image: np.ndarray, mode: str = "auto") -> np.ndarray:
    """Prepare an algorithm result for display without changing the stored result."""
    array = np.asarray(image)

    if mode == "binary":
        return np.ascontiguousarray((array > 0).astype(np.uint8) * 255)

    if mode == "signed_laplacian":
        response = np.asarray(array, dtype=np.float64)
        response = np.nan_to_num(response, nan=0.0, posinf=0.0, neginf=0.0)
        max_abs = float(np.max(np.abs(response)))
        if max_abs == 0:
            return np.full(response.shape, 127, dtype=np.uint8)
        normalized = 127.5 + (response / max_abs) * 127.5
        return np.ascontiguousarray(np.clip(normalized, 0, 255).astype(np.uint8))

    if mode == "normalize":
        values = np.asarray(array, dtype=np.float64)
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        minimum = float(values.min())
        maximum = float(values.max())
        if maximum <= minimum:
            return np.zeros(values.shape, dtype=np.uint8)
        normalized = (values - minimum) * (255.0 / (maximum - minimum))
        return np.ascontiguousarray(np.clip(normalized, 0, 255).astype(np.uint8))

    if array.dtype.kind == "f":
        array = np.nan_to_num(array, nan=0.0, posinf=255.0, neginf=0.0)
    array = np.clip(array, 0, 255).astype(np.uint8)

    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim not in (2, 3):
        raise ValueError("The processed result has an unsupported display shape.")

    return np.ascontiguousarray(array)


def process_filter(filter_id: str, images: dict[str, np.ndarray]) -> list[tuple[str, np.ndarray, str]]:
    """Dispatch one selected filter to the existing task implementation."""
    rgb = images["rgb"]
    bgr = images["bgr"]

    if filter_id == "grayscale":
        return [("Processed Image", convert_to_grayscale(rgb), "auto")]

    if filter_id == "rgb_separation":
        red, green, blue = separate_channels(bgr)

        red_rgb = np.zeros((*red.shape, 3), dtype=np.uint8)
        red_rgb[:, :, 0] = red

        green_rgb = np.zeros((*green.shape, 3), dtype=np.uint8)
        green_rgb[:, :, 1] = green

        blue_rgb = np.zeros((*blue.shape, 3), dtype=np.uint8)
        blue_rgb[:, :, 2] = blue

        return [
            ("Red Channel", red_rgb, "auto"),
            ("Green Channel", green_rgb, "auto"),
            ("Blue Channel", blue_rgb, "auto"),
        ]

    if filter_id in ARITHMETIC_OPTIONS:
        operation, value = ARITHMETIC_OPTIONS[filter_id]
        return [("Processed Image", apply_operation(rgb, operation, value), "auto")]

    if filter_id == "solarization":
        return [("Processed Image", solarize(rgb, Solarization_Threshold), "auto")]

    if filter_id in {"remove_red", "remove_green", "remove_blue"}:
        channel_name = {
            "remove_red": "Red",
            "remove_green": "Green",
            "remove_blue": "Blue",
        }[filter_id]
        return [
            (
                "Processed Image",
                eliminate_channel(rgb, Channels[channel_name]),
                "auto",
            )
        ]

    if filter_id == "histogram_stretching":
        return [("Processed Image", stretch_histogram(rgb), "auto")]

    if filter_id == "salt_pepper_noise":
        noisy = add_salt_and_pepper_noise(rgb)
        return [("Noisy Image", noisy, "auto")]

    if filter_id == "median_filter":
        noisy = add_salt_and_pepper_noise(rgb)
        filtered = median_filter_rgb(noisy)
        return [
            ("Noisy Image", noisy, "auto"),
            ("After Median Filter", filtered, "auto"),
        ]

    if filter_id == "sharpening":
        blurred = average_blur(rgb)
        blurred_gray = rgb_to_gray(blurred)
        response = laplacian_sharpening(blurred_gray, laplacian_kernel)
        return [
            ("Blurred Image", blurred, "auto"),
            ("Laplacian Response", response, "signed_laplacian"),
        ]

    if filter_id == "sobel":
        return [("Sobel Response", sobel(rgb), "normalize")]

    if filter_id in MORPHOLOGY_FUNCTIONS:
        binary = binary_from_rgb(rgb)
        kernel = make_kernel(shape="rect", size=3)
        processed = MORPHOLOGY_FUNCTIONS[filter_id](binary, kernel)
        return [
            ("Binary Image", binary, "binary"),
            ("Processed Result", processed, "binary"),
        ]

    raise ValueError(f"Unsupported filter: {filter_id}")


def render_results(original: np.ndarray, stages: list[tuple[str, np.ndarray, str]]) -> None:
    """Render the original image and all selected filter stages side by side."""
    results = [("Original Image", original, "auto"), *stages]
    columns = st.columns(len(results))
    for column, (caption, image, mode) in zip(columns, results):
        with column:
            column.image(
                prepare_for_display(image, mode),
                caption=caption,
                use_container_width=True,
            )


def main() -> None:
    st.set_page_config(page_title="Pixel Lab", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Pixel Lab")

    selected_label = st.selectbox("Select a filter", FILTER_LABELS)
    filter_id = FILTER_IDS[selected_label]

    uploaded_file = st.file_uploader(
        "Upload an image for this filter",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
        key=f"uploader_{filter_id}",
    )

    bytes_key = f"image_bytes_{filter_id}"
    if uploaded_file is not None:
        st.session_state[bytes_key] = uploaded_file.getvalue()

    if st.button("Load", key=f"load_{filter_id}"):
        image_bytes = st.session_state.get(bytes_key)
        if not image_bytes:
            st.warning("Upload an image before clicking Load.")
        else:
            try:
                images = decode_image(image_bytes)
                stages = process_filter(filter_id, images)
                st.session_state[f"result_{filter_id}"] = {
                    "original": images["rgb"],
                    "stages": stages,
                }
                st.session_state.pop(f"error_{filter_id}", None)
            except Exception as error:
                st.session_state[f"result_{filter_id}"] = None
                st.session_state[f"error_{filter_id}"] = str(error)

    error_message = st.session_state.get(f"error_{filter_id}")
    if error_message:
        st.error(f"Could not process the image: {error_message}")

    result = st.session_state.get(f"result_{filter_id}")
    if result is not None:
        render_results(result["original"], result["stages"])


if __name__ == "__main__":
    main()
