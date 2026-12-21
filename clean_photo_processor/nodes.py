"""Clean Photo Processor — standalone ComfyUI custom node pack.

100% original clean-room implementation using only NumPy, Pillow, PyTorch (built into ComfyUI),
and optional piexif for clean EXIF export. Zero dependencies on INSTARAW, rgthree, or any
third-party workflow pack.
"""

from __future__ import annotations

import io
import math
import os
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

try:
    import folder_paths
except ImportError:  # Allows standalone unit testing outside ComfyUI
    folder_paths = None

try:
    import piexif
except ImportError:
    piexif = None


def _luminance(arr: np.ndarray) -> np.ndarray:
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def _tensor_to_np_list(image) -> list[np.ndarray]:
    batch = image.detach().cpu().numpy().astype(np.float32)
    return [np.clip(batch[i], 0.0, 1.0) for i in range(batch.shape[0])]


def _np_list_to_tensor(frames: list[np.ndarray], device):
    import torch

    return torch.from_numpy(np.stack(frames, axis=0).astype(np.float32)).to(device)


def _blur_2d(channel: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.05:
        return channel
    scale = max(float(np.abs(channel).max()), 1e-6)
    encoded = np.clip((channel / scale) * 127.0 + 128.0, 0, 255).astype(np.uint8)
    pil_ch = Image.fromarray(encoded, mode="L").filter(ImageFilter.GaussianBlur(radius=sigma))
    return (np.asarray(pil_ch, dtype=np.float32) - 128.0) / 127.0 * scale


def _jpeg_roundtrip(img: Image.Image, quality: int, subsampling: int = 2) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(np.clip(quality, 40, 100)), subsampling=subsampling)
    buf.seek(0)
    with Image.open(buf) as reopened:
        return reopened.convert("RGB").copy()


def _to_dms_rational(deg: float) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    abs_deg = abs(deg)
    d = int(abs_deg)
    m_float = (abs_deg - d) * 60.0
    m = int(m_float)
    s = int(round((m_float - m) * 60.0 * 100))
    return ((d, 1), (m, 1), (s, 100))


def _build_exif(
    *,
    camera_make: str,
    camera_model: str,
    software_version: str,
    gps_lat: float | None,
    gps_lon: float | None,
    seed: int,
) -> bytes:
    if piexif is None:
        raise RuntimeError(
            "piexif is required for EXIF injection. Install it in ComfyUI's Python with: pip install piexif"
        )
    py_rng = random.Random(seed)
    shot_dt = datetime.now() - timedelta(
        days=py_rng.randint(0, 4),
        hours=py_rng.randint(0, 23),
        minutes=py_rng.randint(0, 59),
        seconds=py_rng.randint(0, 59),
    )
    dt_bytes = shot_dt.strftime("%Y:%m:%d %H:%M:%S").encode("ascii")

    exif_dict = {
        "0th": {
            piexif.ImageIFD.Make: camera_make.encode("ascii", errors="ignore"),
            piexif.ImageIFD.Model: camera_model.encode("ascii", errors="ignore"),
            piexif.ImageIFD.Software: software_version.encode("ascii", errors="ignore"),
            piexif.ImageIFD.DateTime: dt_bytes,
            piexif.ImageIFD.Orientation: 1,
        },
        "Exif": {
            piexif.ExifIFD.DateTimeOriginal: dt_bytes,
            piexif.ExifIFD.DateTimeDigitized: dt_bytes,
            piexif.ExifIFD.LensMake: camera_make.encode("ascii", errors="ignore"),
            piexif.ExifIFD.LensModel: f"{camera_model} back camera 6.765mm f/1.78".encode("ascii", errors="ignore"),
            piexif.ExifIFD.ISOSpeedRatings: py_rng.choice([64, 80, 100, 125, 200, 320]),
            piexif.ExifIFD.FNumber: (178, 100),
            piexif.ExifIFD.FocalLength: (6765, 1000),
            piexif.ExifIFD.FocalLengthIn35mmFilm: 24,
        },
    }
    if gps_lat is not None and gps_lon is not None:
        lat = gps_lat + py_rng.uniform(-0.025, 0.025)
        lon = gps_lon + py_rng.uniform(-0.030, 0.030)
        exif_dict["GPS"] = {
            piexif.GPSIFD.GPSLatitudeRef: b"N" if lat >= 0 else b"S",
            piexif.GPSIFD.GPSLatitude: _to_dms_rational(lat),
            piexif.GPSIFD.GPSLongitudeRef: b"E" if lon >= 0 else b"W",
            piexif.GPSIFD.GPSLongitude: _to_dms_rational(lon),
        }
    return piexif.dump(exif_dict)


# ---------------------------------------------------------------------------
# Pure NumPy step functions (shared by modular nodes & all-in-one node)
# ---------------------------------------------------------------------------

def _step_resize(arr: np.ndarray, min_total_pixels: int, max_side_length: int, multiple_of: int) -> np.ndarray:
    u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")
    w, h = img.size
    scale = 1.0
    if w * h < min_total_pixels:
        scale = math.sqrt(min_total_pixels / max(1, w * h))
    if max(w * scale, h * scale) > max_side_length:
        scale = max_side_length / max(w, h)

    new_w, new_h = w * scale, h * scale
    m = max(1, multiple_of)
    if w * h < min_total_pixels and max(w * scale, h * scale) < max_side_length:
        target_w = max(m, int(math.ceil(new_w / m)) * m)
        target_h = max(m, int(math.ceil(new_h / m)) * m)
    else:
        target_w = max(m, int(round(new_w / m)) * m)
        target_h = max(m, int(round(new_h / m)) * m)

    if (target_w, target_h) == (w, h):
        return arr.astype(np.float32)
    return np.asarray(img.resize((target_w, target_h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0


def _step_auto_wb(arr: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return arr
    lum = _luminance(arr)
    low, high = np.percentile(lum, [5, 95])
    mask = (lum >= low) & (lum <= high)
    if not np.any(mask):
        return arr
    means = arr[mask].mean(axis=0)
    gray = float(means.mean())
    gains = np.clip(gray / np.maximum(means, 1e-4), 0.85, 1.15)
    balanced = np.clip(arr * gains, 0.0, 1.0)
    return (arr * (1.0 - strength) + balanced * strength).astype(np.float32)


def _step_tone_curve(arr: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return arr
    curved = arr - 0.025 * np.sin(2.0 * math.pi * arr)
    warmth = np.array([1.015, 1.002, 0.985], dtype=np.float32)
    toned = np.clip(curved * warmth, 0.0, 1.0)
    lum = _luminance(toned)[..., None]
    sat = np.max(toned, axis=2, keepdims=True) - np.min(toned, axis=2, keepdims=True)
    toned = np.clip(lum + (toned - lum) * (1.0 + 0.08 * (1.0 - sat)), 0.0, 1.0)
    return (arr * (1.0 - strength) + toned * strength).astype(np.float32)


def _step_fft_smooth(arr: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return arr
    h, w, _ = arr.shape
    lum = _luminance(arr)
    spec = np.fft.rfft2(lum)
    mag = np.abs(spec)
    phase = np.angle(spec)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    radius = np.sqrt(fy * fy + fx * fx)
    fit_mask = (radius >= 0.05) & (radius <= 0.45) & (mag > 1e-6)
    if np.count_nonzero(fit_mask) < 32:
        return arr
    slope, intercept = np.polyfit(np.log(radius[fit_mask]), np.log(mag[fit_mask]), 1)
    target_mag = mag.copy()
    valid = radius >= 0.08
    envelope = np.exp(intercept + slope * np.log(np.maximum(radius[valid], 1e-6)))
    ratio = mag[valid] / np.maximum(envelope, 1e-6)
    damped = np.where(ratio > 1.35, envelope * (1.35 + (ratio - 1.35) * 0.25), mag[valid])
    target_mag[valid] = mag[valid] * (1.0 - strength) + damped * strength
    new_lum = np.fft.irfft2(target_mag * np.exp(1j * phase), s=(h, w)).astype(np.float32)
    return np.clip(arr + (new_lum - lum)[..., None], 0.0, 1.0).astype(np.float32)


def _step_texture_dither(arr: np.ndarray, strength: float, distance: int, seed: int) -> np.ndarray:
    if strength <= 0.0:
        return arr
    rng = np.random.default_rng(seed)
    d = max(1, int(distance))
    lum = _luminance(arr)
    dx = np.abs(lum - np.roll(lum, d, axis=1))
    dy = np.abs(lum - np.roll(lum, d, axis=0))
    flat_mask = np.clip(1.0 - 0.5 * (dx + dy) * 18.0, 0.0, 1.0)[..., None]
    neighbor = 0.25 * (
        np.roll(arr, d, axis=0)
        + np.roll(arr, -d, axis=0)
        + np.roll(arr, d, axis=1)
        + np.roll(arr, -d, axis=1)
    )
    dither = rng.normal(0.0, 0.012, size=arr.shape).astype(np.float32)
    return np.clip(arr + strength * ((neighbor - arr) * 0.35 + dither * flat_mask), 0.0, 1.0).astype(np.float32)


def _step_pixel_perturb(arr: np.ndarray, magnitude: float, seed: int) -> np.ndarray:
    if magnitude <= 0.0:
        return arr
    rng = np.random.default_rng(seed)
    perturb = rng.uniform(-magnitude, magnitude, size=arr.shape).astype(np.float32)
    return np.clip(arr + perturb, 0.0, 1.0).astype(np.float32)


def _step_noise_grain(
    arr: np.ndarray,
    luma_noise: float,
    chroma_noise: float,
    highlights_protection: float,
    grain_intensity: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    work = arr.copy()
    h, w, _ = work.shape
    lum = _luminance(work)
    hp = float(np.clip(highlights_protection, 0.0, 1.0))
    weight = np.clip(1.0 - (lum ** 1.6) * hp, 0.15, 1.0).astype(np.float32)

    if luma_noise > 0.0:
        corr_l = _blur_2d(rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32), 1.6)
        corr_l /= max(float(corr_l.std()), 1e-6)
        work += (corr_l * luma_noise * weight)[..., None]

    if chroma_noise > 0.0:
        for c_idx in range(3):
            corr_c = _blur_2d(rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32), 2.0)
            corr_c /= max(float(corr_c.std()), 1e-6)
            work[..., c_idx] += corr_c * (chroma_noise * 0.5) * weight

    if grain_intensity > 0.0:
        g = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
        mid_weight = (0.35 + 2.6 * lum * (1.0 - lum)).astype(np.float32)
        work += (g * grain_intensity * mid_weight)[..., None]

    return np.clip(work, 0.0, 1.0).astype(np.float32)


def _step_jpeg_recompress(
    arr: np.ndarray,
    initial_quality: int,
    cycles: int,
    min_quality: int,
    max_quality: int,
    seed: int,
) -> np.ndarray:
    py_rng = random.Random(seed)
    u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")
    if 0 < initial_quality < 100:
        img = _jpeg_roundtrip(img, initial_quality, subsampling=2)
    q_lo = min(min_quality, max_quality)
    q_hi = max(min_quality, max_quality)
    for _ in range(max(0, cycles)):
        img = _jpeg_roundtrip(img, py_rng.randint(q_lo, q_hi), subsampling=2)
    return np.asarray(img, dtype=np.float32) / 255.0


def _process_single(
    arr: np.ndarray,
    *,
    seed: int,
    min_total_pixels: int,
    max_side_length: int,
    multiple_of: int,
    auto_wb_strength: float,
    color_curve_strength: float,
    fft_smooth_strength: float,
    texture_norm_strength: float,
    pixel_perturb_magnitude: float,
    luma_noise_intensity: float,
    chroma_noise_intensity: float,
    highlights_protection: float,
    grain_intensity: float,
    jpeg_cycles: int,
    jpeg_min_quality: int,
    jpeg_max_quality: int,
) -> np.ndarray:
    work = _step_resize(arr, min_total_pixels, max_side_length, multiple_of)
    work = _step_auto_wb(work, auto_wb_strength)
    work = _step_tone_curve(work, color_curve_strength)
    work = _step_fft_smooth(work, fft_smooth_strength)
    work = _step_texture_dither(work, texture_norm_strength, 2, seed + 11)
    work = _step_pixel_perturb(work, pixel_perturb_magnitude, seed + 23)
    work = _step_noise_grain(
        work,
        luma_noise_intensity,
        chroma_noise_intensity,
        highlights_protection,
        grain_intensity,
        seed + 37,
    )
    return _step_jpeg_recompress(work, 98, jpeg_cycles, jpeg_min_quality, jpeg_max_quality, seed + 53)


# ---------------------------------------------------------------------------
# Modular ComfyUI nodes (clearly named by what each step does)
# ---------------------------------------------------------------------------

CATEGORY_INTERNAL = "Clean Photo/Internal Steps"
CATEGORY_MAIN = "Clean Photo"


class ResolutionNormalizer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "min_total_pixels": ("INT", {"default": 921600, "min": 0, "max": 16777216, "step": 1024}),
                "max_side_length": ("INT", {"default": 4096, "min": 256, "max": 8192, "step": 64}),
                "multiple_of": ("INT", {"default": 8, "min": 1, "max": 64}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CATEGORY_INTERNAL

    def run(self, image, min_total_pixels: int, max_side_length: int, multiple_of: int):
        out = [_step_resize(a, min_total_pixels, max_side_length, multiple_of) for a in _tensor_to_np_list(image)]
        return (_np_list_to_tensor(out, image.device),)


class AutoWhiteBalance:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "strength": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CATEGORY_INTERNAL

    def run(self, image, strength: float):
        return (_np_list_to_tensor([_step_auto_wb(a, strength) for a in _tensor_to_np_list(image)], image.device),)


class NaturalToneCurve:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "strength": ("FLOAT", {"default": 0.06, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CATEGORY_INTERNAL

    def run(self, image, strength: float):
        return (_np_list_to_tensor([_step_tone_curve(a, strength) for a in _tensor_to_np_list(image)], image.device),)


class FFTSpectrumSmoother:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "strength": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CATEGORY_INTERNAL

    def run(self, image, strength: float):
        return (_np_list_to_tensor([_step_fft_smooth(a, strength) for a in _tensor_to_np_list(image)], image.device),)


class TextureMicroDither:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "strength": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 1.0, "step": 0.01}),
                "distance": ("INT", {"default": 2, "min": 1, "max": 8}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CATEGORY_INTERNAL

    def run(self, image, strength: float, distance: int, seed: int):
        out = [
            _step_texture_dither(a, strength, distance, (seed + i) & 0xFFFFFFFFFFFFFFFF)
            for i, a in enumerate(_tensor_to_np_list(image))
        ]
        return (_np_list_to_tensor(out, image.device),)


class PixelMicroPerturb:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "magnitude": ("FLOAT", {"default": 0.004, "min": 0.0, "max": 0.05, "step": 0.001}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CATEGORY_INTERNAL

    def run(self, image, magnitude: float, seed: int):
        out = [
            _step_pixel_perturb(a, magnitude, (seed + i) & 0xFFFFFFFFFFFFFFFF)
            for i, a in enumerate(_tensor_to_np_list(image))
        ]
        return (_np_list_to_tensor(out, image.device),)


class SensorNoiseAndGrain:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "luma_noise": ("FLOAT", {"default": 0.0045, "min": 0.0, "max": 0.15, "step": 0.0005}),
                "chroma_noise": ("FLOAT", {"default": 0.0025, "min": 0.0, "max": 0.15, "step": 0.0005}),
                "highlights_protection": ("FLOAT", {"default": 0.77, "min": 0.0, "max": 1.0, "step": 0.01}),
                "grain_intensity": ("FLOAT", {"default": 0.0035, "min": 0.0, "max": 0.15, "step": 0.0005}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CATEGORY_INTERNAL

    def run(
        self,
        image,
        luma_noise: float,
        chroma_noise: float,
        highlights_protection: float,
        grain_intensity: float,
        seed: int,
    ):
        out = [
            _step_noise_grain(
                a, luma_noise, chroma_noise, highlights_protection, grain_intensity, (seed + i) & 0xFFFFFFFFFFFFFFFF
            )
            for i, a in enumerate(_tensor_to_np_list(image))
        ]
        return (_np_list_to_tensor(out, image.device),)


class JPEGRecompression:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "initial_quality": ("INT", {"default": 98, "min": 40, "max": 100}),
                "cycles": ("INT", {"default": 1, "min": 0, "max": 5}),
                "min_quality": ("INT", {"default": 85, "min": 40, "max": 100}),
                "max_quality": ("INT", {"default": 85, "min": 40, "max": 100}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CATEGORY_INTERNAL

    def run(
        self,
        image,
        initial_quality: int,
        cycles: int,
        min_quality: int,
        max_quality: int,
        seed: int,
    ):
        out = [
            _step_jpeg_recompress(a, initial_quality, cycles, min_quality, max_quality, (seed + i) & 0xFFFFFFFFFFFFFFFF)
            for i, a in enumerate(_tensor_to_np_list(image))
        ]
        return (_np_list_to_tensor(out, image.device),)


# ---------------------------------------------------------------------------
# All-in-one node + Clean EXIF Saver (what users see on the outer canvas)
# ---------------------------------------------------------------------------

class CleanPhotoProcessor:
    """All-in-one smartphone post-processing node (zero external pack dependencies)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "min_total_pixels": ("INT", {"default": 921600, "min": 0, "max": 16777216, "step": 1024}),
                "max_side_length": ("INT", {"default": 4096, "min": 256, "max": 8192, "step": 64}),
                "multiple_of": ("INT", {"default": 8, "min": 1, "max": 64}),
                "auto_wb_strength": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 1.0, "step": 0.01}),
                "color_curve_strength": ("FLOAT", {"default": 0.06, "min": 0.0, "max": 1.0, "step": 0.01}),
                "fft_smooth_strength": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 1.0, "step": 0.01}),
                "texture_norm_strength": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 1.0, "step": 0.01}),
                "pixel_perturb_magnitude": ("FLOAT", {"default": 0.004, "min": 0.0, "max": 0.05, "step": 0.001}),
                "luma_noise_intensity": ("FLOAT", {"default": 0.0045, "min": 0.0, "max": 0.15, "step": 0.0005}),
                "chroma_noise_intensity": ("FLOAT", {"default": 0.0025, "min": 0.0, "max": 0.15, "step": 0.0005}),
                "highlights_protection": ("FLOAT", {"default": 0.77, "min": 0.0, "max": 1.0, "step": 0.01}),
                "grain_intensity": ("FLOAT", {"default": 0.0035, "min": 0.0, "max": 0.15, "step": 0.0005}),
                "jpeg_cycles": ("INT", {"default": 1, "min": 0, "max": 5}),
                "jpeg_min_quality": ("INT", {"default": 85, "min": 40, "max": 100}),
                "jpeg_max_quality": ("INT", {"default": 85, "min": 40, "max": 100}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "process"
    CATEGORY = CATEGORY_MAIN

    def process(
        self,
        image,
        seed: int,
        min_total_pixels: int,
        max_side_length: int,
        multiple_of: int,
        auto_wb_strength: float,
        color_curve_strength: float,
        fft_smooth_strength: float,
        texture_norm_strength: float,
        pixel_perturb_magnitude: float,
        luma_noise_intensity: float,
        chroma_noise_intensity: float,
        highlights_protection: float,
        grain_intensity: float,
        jpeg_cycles: int,
        jpeg_min_quality: int,
        jpeg_max_quality: int,
    ):
        frames = [
            _process_single(
                arr,
                seed=(seed + idx) & 0xFFFFFFFFFFFFFFFF,
                min_total_pixels=min_total_pixels,
                max_side_length=max_side_length,
                multiple_of=multiple_of,
                auto_wb_strength=auto_wb_strength,
                color_curve_strength=color_curve_strength,
                fft_smooth_strength=fft_smooth_strength,
                texture_norm_strength=texture_norm_strength,
                pixel_perturb_magnitude=pixel_perturb_magnitude,
                luma_noise_intensity=luma_noise_intensity,
                chroma_noise_intensity=chroma_noise_intensity,
                highlights_protection=highlights_protection,
                grain_intensity=grain_intensity,
                jpeg_cycles=jpeg_cycles,
                jpeg_min_quality=jpeg_min_quality,
                jpeg_max_quality=jpeg_max_quality,
            )
            for idx, arr in enumerate(_tensor_to_np_list(image))
        ]
        return (_np_list_to_tensor(frames, image.device),)


class CleanEXIFSaver:
    """Save clean JPEG with all AI metadata stripped and optional custom camera EXIF."""

    GPS_PRESETS = {
        "Nemecko (Berlin)": (52.5200, 13.4050),
        "Nemecko (Mnichov)": (48.1351, 11.5820),
        "Cesko (Praha)": (50.0755, 14.4378),
        "Slovensko (Bratislava)": (48.1486, 17.1077),
        "Rakousko (Viden)": (48.2082, 16.3738),
        "Svycarsko (Curych)": (47.3769, 8.5417),
        "Polsko (Varsava)": (52.2297, 21.0122),
        "USA (New York)": (40.7128, -74.0060),
        "USA (Los Angeles)": (34.0522, -118.2437),
        "USA (Miami)": (25.7617, -80.1918),
        "Velka Britanie (Londyn)": (51.5072, -0.1276),
        "Francie (Pariz)": (48.8566, 2.3522),
        "Spanelsko (Madrid)": (40.4168, -3.7038),
        "Spanelsko (Barcelona)": (41.3874, 2.1686),
        "Italie (Milan)": (45.4642, 9.1900),
        "Bez GPS": "NONE",
        "Vlastni": None,
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "clean_photo"}),
                "output_quality": ("INT", {"default": 92, "min": 50, "max": 100}),
                "inject_exif": ("BOOLEAN", {"default": True}),
                "camera_make": ("STRING", {"default": "Apple"}),
                "camera_model": ("STRING", {"default": "iPhone 15 Pro"}),
                "software_version": ("STRING", {"default": "18.2"}),
                "gps_zeme": (list(cls.GPS_PRESETS.keys()), {"default": "Nemecko (Berlin)"}),
                "gps_lat": ("FLOAT", {"default": 52.5200, "min": -90.0, "max": 90.0, "step": 0.0001}),
                "gps_lon": ("FLOAT", {"default": 13.4050, "min": -180.0, "max": 180.0, "step": 0.0001}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            }
        }

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = CATEGORY_MAIN

    def save(
        self,
        images,
        filename_prefix: str,
        output_quality: int,
        inject_exif: bool,
        camera_make: str,
        camera_model: str,
        software_version: str,
        gps_zeme: str,
        gps_lat: float,
        gps_lon: float,
        seed: int,
    ):
        output_dir = Path(folder_paths.get_output_directory()) if folder_paths is not None else Path("output")
        output_dir.mkdir(parents=True, exist_ok=True)
        safe_prefix = os.path.basename(filename_prefix.strip() or "clean_photo")
        results = []

        preset = self.GPS_PRESETS.get(gps_zeme)
        if preset == "NONE":
            resolved_lat, resolved_lon = None, None
        elif preset is None:
            resolved_lat, resolved_lon = gps_lat, gps_lon
        else:
            resolved_lat, resolved_lon = preset

        for idx, arr in enumerate(_tensor_to_np_list(images)):
            u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
            img = Image.fromarray(u8, mode="RGB")

            counter = 1
            while True:
                fname = f"{safe_prefix}_{counter:05d}.jpg"
                fpath = output_dir / fname
                if not fpath.exists():
                    break
                counter += 1

            save_kwargs = {"format": "JPEG", "quality": int(output_quality), "subsampling": 0}
            if inject_exif:
                save_kwargs["exif"] = _build_exif(
                    camera_make=camera_make,
                    camera_model=camera_model,
                    software_version=software_version,
                    gps_lat=resolved_lat,
                    gps_lon=resolved_lon,
                    seed=(seed + idx) & 0xFFFFFFFFFFFFFFFF,
                )
            img.save(fpath, **save_kwargs)
            results.append({"filename": fname, "subfolder": "", "type": "output"})

        return {"ui": {"images": results}}


class OdezvaResolution:
    """Beginner-friendly aspect-ratio preset selector outputting SD3/Krea2 LATENT directly."""

    PRESETS = {
        "9:16 (Reelsko / Story)": (1088, 1920),
        "4:5 (Instagram post)": (1024, 1280),
        "3:4 (Portret)": (1088, 1440),
        "1:1 (Ctverec)": (1024, 1024),
        "5:4 (Na sirku)": (1280, 1024),
        "4:3 (Na sirku)": (1440, 1088),
        "16:9 (Selfie na siroko)": (1920, 1088),
        "Vlastni": None,
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pomer_stran": (list(cls.PRESETS.keys()), {"default": "9:16 (Reelsko / Story)"}),
                "vlastni_sirka": ("INT", {"default": 1088, "min": 256, "max": 4096, "step": 16}),
                "vlastni_vyska": ("INT", {"default": 1920, "min": 256, "max": 4096, "step": 16}),
                "pocet_fotek": ("INT", {"default": 1, "min": 1, "max": 8}),
            }
        }

    RETURN_TYPES = ("LATENT", "INT", "INT")
    RETURN_NAMES = ("LATENT", "sirka", "vyska")
    FUNCTION = "generate"
    CATEGORY = CATEGORY_MAIN

    def generate(self, pomer_stran: str, vlastni_sirka: int, vlastni_vyska: int, pocet_fotek: int):
        import torch

        preset = self.PRESETS.get(pomer_stran)
        if preset is None:
            w = max(16, (int(vlastni_sirka) // 16) * 16)
            h = max(16, (int(vlastni_vyska) // 16) * 16)
        else:
            w, h = preset
        latent = torch.zeros([int(pocet_fotek), 16, h // 8, w // 8], dtype=torch.float32)
        return ({"samples": latent}, w, h)


NODE_CLASS_MAPPINGS = {
    "CleanPhotoProcessor": CleanPhotoProcessor,
    "CleanEXIFSaver": CleanEXIFSaver,
    "OdezvaResolution": OdezvaResolution,
    "ResolutionNormalizer": ResolutionNormalizer,
    "AutoWhiteBalance": AutoWhiteBalance,
    "NaturalToneCurve": NaturalToneCurve,
    "FFTSpectrumSmoother": FFTSpectrumSmoother,
    "TextureMicroDither": TextureMicroDither,
    "PixelMicroPerturb": PixelMicroPerturb,
    "SensorNoiseAndGrain": SensorNoiseAndGrain,
    "JPEGRecompression": JPEGRecompression,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CleanPhotoProcessor": "Clean Photo Processor (All-in-One)",
    "CleanEXIFSaver": "Clean EXIF Saver (JPEG)",
    "OdezvaResolution": "Odezva Studio · Rozliseni",
    "ResolutionNormalizer": "1. Resolution Normalizer",
    "AutoWhiteBalance": "2. Auto White Balance",
    "NaturalToneCurve": "3. Natural Tone Curve",
    "FFTSpectrumSmoother": "4. FFT Spectrum Smoother",
    "TextureMicroDither": "5. Texture Micro-Dither",
    "PixelMicroPerturb": "6. Pixel Micro-Perturb",
    "SensorNoiseAndGrain": "7. Sensor Noise & Grain",
    "JPEGRecompression": "8. JPEG Recompression",
}
