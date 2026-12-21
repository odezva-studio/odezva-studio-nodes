"""Clean-room LoRA Dataset Creator ComfyUI node.

Generates 10, 18, or 25 identity-consistent dataset images + matching .txt LoRA
training captions from ONE fixed reference image by calling an image-edit API
independently for every pose/angle/lighting template (never chaining outputs).

Supported providers (standard library urllib only — zero extra pip deps):
- gemini    : Google Gemini REST generateContent (gemini-2.5-flash-image / gemini-3-pro-image-preview)
- wavespeed : WaveSpeed AI v3 media upload + google/nano-banana/edit polling
- fal       : fal.ai synchronous fal-ai/nano-banana/edit with data URI input
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import folder_paths
except ImportError:  # Allows unit testing outside ComfyUI
    folder_paths = None

from .prompts import IDENTITY_LOCK_PREFIX, DatasetTemplate, select_templates


def _safe_slug(value: str, fallback: str = "character") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (value or "").strip()).strip("_")
    return cleaned or fallback


def _tensor_frame_to_jpeg_bytes(image_tensor, quality: int = 92) -> bytes:
    arr = image_tensor.detach().cpu().numpy()
    if arr.ndim == 4:
        arr = arr[0]
    u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _bytes_to_pil(raw: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB").copy()


def _pil_to_tensor(img: Image.Image, device):
    import torch

    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr[None, ...]).to(device)


def _http_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = dict(headers or {})
    if payload is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")[:300]
        raise RuntimeError(f"HTTP {exc.code} calling {url}: {body}") from exc


def _http_get_bytes(url: str, timeout: float = 120.0) -> bytes:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _multipart_upload_wavespeed(api_key: str, image_bytes: bytes, filename: str = "ref.jpg") -> str:
    boundary = f"----DatasetCreatorBoundary{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n"
    ).encode("utf-8") + image_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        "https://api.wavespeed.ai/api/v3/media/upload/binary",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err = exc.read().decode("utf-8", errors="ignore")[:300]
        raise RuntimeError(f"WaveSpeed upload HTTP {exc.code}: {err}") from exc

    url = (parsed.get("data") or {}).get("download_url") or parsed.get("download_url")
    if not url:
        raise RuntimeError(f"WaveSpeed upload returned no download_url: {str(parsed)[:200]}")
    return url


def _build_edit_prompt(template: DatasetTemplate, extra_description: str) -> str:
    extra = (extra_description or "").strip()
    extra_clause = f" Additional fixed traits to preserve: {extra}." if extra else ""
    return f"{IDENTITY_LOCK_PREFIX}{template.edit_instruction}{extra_clause}"


def _build_caption(trigger_word: str, template: DatasetTemplate, extra_description: str) -> str:
    parts = [p.strip() for p in (trigger_word, extra_description, template.caption_body) if (p or "").strip()]
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# Provider implementations (verified REST endpoints)
# ---------------------------------------------------------------------------

def call_gemini_edit(
    api_key: str,
    ref_jpeg: bytes,
    prompt: str,
    aspect_ratio: str,
    model_name: str = "gemini-2.5-flash-image",
) -> bytes:
    model = (model_name or "gemini-2.5-flash-image").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "inlineData": {
                            "mimeType": "image/jpeg",
                            "data": base64.b64encode(ref_jpeg).decode("ascii"),
                        }
                    },
                    {"text": prompt},
                ],
            }
        ],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {"aspectRatio": aspect_ratio},
        },
    }
    resp = _http_json(url, method="POST", payload=payload, timeout=180.0)
    for cand in resp.get("candidates", []):
        for part in (cand.get("content") or {}).get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                return base64.b64decode(inline["data"])
    raise RuntimeError(f"Gemini returned no image inlineData: {str(resp)[:250]}")


def call_wavespeed_edit(
    api_key: str,
    ref_url: str,
    prompt: str,
    aspect_ratio: str,
    model_slug: str = "google/nano-banana/edit",
    poll_interval: float = 2.0,
    max_wait_sec: float = 240.0,
) -> bytes:
    slug = (model_slug or "google/nano-banana/edit").strip().strip("/")
    headers = {"Authorization": f"Bearer {api_key}"}
    submit = _http_json(
        f"https://api.wavespeed.ai/api/v3/{slug}",
        method="POST",
        headers=headers,
        payload={"prompt": prompt, "images": [ref_url], "aspect_ratio": aspect_ratio},
        timeout=120.0,
    )
    task_id = (submit.get("data") or {}).get("id") or submit.get("id")
    if not task_id:
        raise RuntimeError(f"WaveSpeed submit returned no task id: {str(submit)[:250]}")

    deadline = time.monotonic() + max_wait_sec
    poll_url = f"https://api.wavespeed.ai/api/v3/predictions/{task_id}/result"
    while time.monotonic() < deadline:
        polled = _http_json(poll_url, method="GET", headers=headers, timeout=60.0)
        data = polled.get("data") or polled
        status = data.get("status")
        if status == "completed":
            outputs = data.get("outputs") or []
            if not outputs:
                raise RuntimeError(f"WaveSpeed task {task_id} completed with empty outputs.")
            return _http_get_bytes(outputs[0])
        if status == "failed":
            raise RuntimeError(f"WaveSpeed task {task_id} failed: {data.get('error', 'unknown')}")
        time.sleep(poll_interval)
    raise TimeoutError(f"WaveSpeed task {task_id} timed out after {max_wait_sec}s.")


def call_fal_edit(
    api_key: str,
    ref_jpeg: bytes,
    prompt: str,
    model_id: str = "fal-ai/nano-banana/edit",
) -> bytes:
    mid = (model_id or "fal-ai/nano-banana/edit").strip().strip("/")
    data_uri = "data:image/jpeg;base64," + base64.b64encode(ref_jpeg).decode("ascii")
    resp = _http_json(
        f"https://fal.run/{mid}",
        method="POST",
        headers={"Authorization": f"Key {api_key}"},
        payload={"prompt": prompt, "image_urls": [data_uri]},
        timeout=180.0,
    )
    images = resp.get("images") or (resp.get("data") or {}).get("images") or []
    if not images or not images[0].get("url"):
        raise RuntimeError(f"fal.ai returned no image url: {str(resp)[:250]}")
    return _http_get_bytes(images[0]["url"])


def run_dataset_generation(
    *,
    ref_jpeg: bytes,
    provider: str,
    api_key: str,
    trigger_word: str,
    extra_description: str,
    dataset_size: str,
    aspect_ratio: str,
    output_dir: Path,
    character_name: str,
    model_override: str = "",
    skip_existing: bool = True,
    write_captions: bool = True,
    zip_output: bool = True,
) -> tuple[Image.Image | None, str]:
    """Generate an identity-locked LoRA dataset + optional .txt captions + .zip archive."""
    key = (api_key or "").strip()
    if not key:
        raise ValueError(f"Missing API key for provider '{provider}'. Paste it into the node or set env var.")

    templates = select_templates(dataset_size)
    slug = _safe_slug(character_name, "character")
    target_dir = output_dir / f"{slug}_dataset"
    target_dir.mkdir(parents=True, exist_ok=True)

    # Save the reference anchor copy for user inspection
    ref_copy = target_dir / "00_reference.jpg"
    if not ref_copy.exists():
        ref_copy.write_bytes(ref_jpeg)

    ws_ref_url: str | None = None
    if provider == "wavespeed":
        # Upload reference ONCE — reused identically for every shot (zero drift).
        ws_ref_url = _multipart_upload_wavespeed(key, ref_jpeg, filename=f"{slug}_ref.jpg")

    generated_lines: list[str] = []
    skipped = 0
    failed = 0
    last_pil: Image.Image | None = None

    for tmpl in templates:
        img_path = target_dir / f"{slug}_{tmpl.id}.png"
        txt_path = target_dir / f"{slug}_{tmpl.id}.txt"

        if write_captions and not txt_path.exists():
            txt_path.write_text(_build_caption(trigger_word, tmpl, extra_description), encoding="utf-8")

        if skip_existing and img_path.exists():
            skipped += 1
            if last_pil is None:
                with Image.open(img_path) as existing:
                    last_pil = existing.convert("RGB").copy()
            continue

        edit_prompt = _build_edit_prompt(tmpl, extra_description)
        try:
            if provider == "gemini":
                out_bytes = call_gemini_edit(
                    key,
                    ref_jpeg,
                    edit_prompt,
                    aspect_ratio,
                    model_name=model_override or "gemini-2.5-flash-image",
                )
            elif provider == "wavespeed":
                assert ws_ref_url is not None
                out_bytes = call_wavespeed_edit(
                    key,
                    ws_ref_url,
                    edit_prompt,
                    aspect_ratio,
                    model_slug=model_override or "google/nano-banana/edit",
                )
            elif provider == "fal":
                out_bytes = call_fal_edit(
                    key,
                    ref_jpeg,
                    edit_prompt,
                    model_id=model_override or "fal-ai/nano-banana/edit",
                )
            else:
                raise ValueError(f"Unsupported provider: {provider}")

            pil_img = _bytes_to_pil(out_bytes)
            pil_img.save(img_path, format="PNG")
            if write_captions:
                txt_path.write_text(_build_caption(trigger_word, tmpl, extra_description), encoding="utf-8")
            last_pil = pil_img
            generated_lines.append(f"  OK  {img_path.name}")
        except Exception as exc:
            failed += 1
            generated_lines.append(f"  ERR {tmpl.id}: {exc}")

    zip_path_str = ""
    if zip_output:
        zip_path = output_dir / f"{slug}_dataset.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(target_dir.iterdir()):
                if item.name == "00_reference.jpg":
                    continue
                if item.suffix.lower() in {".png", ".jpg", ".jpeg", ".txt"}:
                    zf.write(item, arcname=item.name)
        zip_path_str = str(zip_path)

    summary_lines = [
        f"Dataset Creator — {slug} ({dataset_size}, provider={provider})",
        f"  Generated : {len(generated_lines) - failed}",
        f"  Skipped   : {skipped}",
        f"  Failed    : {failed}",
        f"  Folder    : {target_dir}",
    ]
    if zip_path_str:
        summary_lines.append(f"  ZIP ready : {zip_path_str}")
    if generated_lines:
        summary_lines.append("")
        summary_lines.extend(generated_lines)

    return last_pil, "\n".join(summary_lines)


class LoRADatasetCreator:
    """Create an identity-consistent LoRA training dataset + .txt captions from 1 face image."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "face_reference": ("IMAGE",),
                "provider": (["gemini", "wavespeed", "fal"], {"default": "gemini"}),
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "character_name": ("STRING", {"default": "my_model"}),
                "trigger_word": ("STRING", {"default": "mymodelxyz"}),
                "extra_description": ("STRING", {"default": "dark brown hair", "multiline": True}),
                "dataset_size": (["Small (10)", "Medium (18)", "Full (25)"], {"default": "Medium (18)"}),
                "aspect_ratio": (["3:4", "1:1", "9:16"], {"default": "3:4"}),
                "output_subfolder": ("STRING", {"default": "lora_datasets"}),
                "skip_existing": ("BOOLEAN", {"default": True}),
                "write_captions": ("BOOLEAN", {"default": True}),
                "zip_output": ("BOOLEAN", {"default": True}),
                "model_override": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("last_image", "summary")
    FUNCTION = "generate"
    CATEGORY = "Clean Photo"

    def generate(
        self,
        face_reference,
        provider: str,
        api_key: str,
        character_name: str,
        trigger_word: str,
        extra_description: str,
        dataset_size: str,
        aspect_ratio: str,
        output_subfolder: str,
        skip_existing: bool,
        write_captions: bool,
        zip_output: bool,
        model_override: str,
    ):
        env_fallback = {
            "gemini": "GEMINI_API_KEY",
            "wavespeed": "WAVESPEED_API_KEY",
            "fal": "FAL_KEY",
        }.get(provider, "")
        resolved_key = (api_key or "").strip() or os.getenv(env_fallback, "").strip()

        base_out = Path(folder_paths.get_output_directory()) if folder_paths is not None else Path("output")
        safe_sub = _safe_slug(output_subfolder, "lora_datasets")
        out_root = base_out / safe_sub

        ref_jpeg = _tensor_frame_to_jpeg_bytes(face_reference, quality=92)
        last_pil, summary = run_dataset_generation(
            ref_jpeg=ref_jpeg,
            provider=provider,
            api_key=resolved_key,
            trigger_word=trigger_word,
            extra_description=extra_description,
            dataset_size=dataset_size,
            aspect_ratio=aspect_ratio,
            output_dir=out_root,
            character_name=character_name,
            model_override=model_override,
            skip_existing=skip_existing,
            write_captions=write_captions,
            zip_output=zip_output,
        )

        out_tensor = _pil_to_tensor(last_pil, face_reference.device) if last_pil is not None else face_reference[:1]
        return (out_tensor, summary)


NODE_CLASS_MAPPINGS = {
    "LoRADatasetCreator": LoRADatasetCreator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoRADatasetCreator": "LoRA Dataset Creator (Identity-Locked)",
}
