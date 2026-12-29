"""Odezva Studio — uploads a LoRA from the browser straight into models/loras."""

import asyncio
import json
import os
import re
import time

import folder_paths
from aiohttp import web
from server import PromptServer

MAX_SIZE = 8 * 1024**3
MAX_CHUNK = 32 * 1024**2
PART_PREFIX = ".odezva-"
PART_MAX_AGE = 24 * 3600


def _lora_dir():
    path = folder_paths.get_folder_paths("loras")[0]
    os.makedirs(path, exist_ok=True)
    return path


def _clean_name(raw):
    name = os.path.basename((raw or "").replace("\\", "/")).strip()
    name = re.sub(r"[^\w.\-() ]", "_", name).lstrip(".")
    if not name.lower().endswith(".safetensors") or len(name) <= len(".safetensors") or len(name) > 200:
        return None
    return name


def _remove_old_parts(folder):
    for entry in os.scandir(folder):
        if entry.name.startswith(PART_PREFIX) and entry.name.endswith(".part"):
            if time.time() - entry.stat().st_mtime > PART_MAX_AGE:
                os.remove(entry.path)


def _write_chunk(part, offset, data):
    """Write one chunk. A repeated chunk overwrites itself, a skipped one is refused."""
    size = os.path.getsize(part) if os.path.exists(part) else 0
    if offset > size:
        return False
    with open(part, "r+b" if os.path.exists(part) else "wb") as f:
        f.seek(offset)
        f.write(data)
        f.truncate()
    return True


def _is_safetensors(path):
    size = os.path.getsize(path)
    try:
        with open(path, "rb") as f:
            length = int.from_bytes(f.read(8), "little")
            if not 2 <= length <= min(size - 8, 100 * 1024**2):
                return False
            header = json.loads(f.read(length))
    except (ValueError, OSError):
        return False
    if not isinstance(header, dict):
        return False
    ends = [v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"]
    return bool(ends) and max(ends) == size - 8 - length


def _error(text, status=400):
    return web.json_response({"error": text}, status=status)


@PromptServer.instance.routes.post("/odezva/lora")
async def upload_lora(request):
    q = request.query
    name = _clean_name(q.get("name"))
    if name is None:
        return _error("Tohle není LoRA. Soubor musí končit na .safetensors.")
    if not re.fullmatch(r"[0-9a-f]{32}", q.get("id", "")):
        return _error("Neplatné nahrávání. Zkus to znovu.")
    try:
        offset, total = int(q["offset"]), int(q["total"])
    except (KeyError, ValueError):
        return _error("Neplatné nahrávání. Zkus to znovu.")
    if not 0 <= offset < total <= MAX_SIZE:
        return _error("Soubor je prázdný nebo moc velký.")

    data = bytearray()
    async for piece in request.content.iter_chunked(1024**2):
        data += piece
        if len(data) > MAX_CHUNK or offset + len(data) > total:
            return _error("Neplatné nahrávání. Zkus to znovu.")
    if not data:
        return _error("Neplatné nahrávání. Zkus to znovu.")

    folder = _lora_dir()
    part = os.path.join(folder, f"{PART_PREFIX}{q['id']}.part")
    try:
        if offset == 0:
            await asyncio.to_thread(_remove_old_parts, folder)
        if not await asyncio.to_thread(_write_chunk, part, offset, data):
            return _error("Nahrávání se přerušilo. Zkus to znovu.", 409)
        if offset + len(data) < total:
            return web.json_response({"done": False})
        if not await asyncio.to_thread(_is_safetensors, part):
            os.remove(part)
            return _error("Soubor je poškozený nebo to není LoRA. Stáhni ho znovu a zkus to ještě jednou.")
        os.replace(part, os.path.join(folder, name))
    except OSError as e:
        return _error(f"Soubor se nepodařilo uložit: {e.strerror}", 500)
    return web.json_response({"done": True, "name": name})
