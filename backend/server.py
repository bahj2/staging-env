from fastapi import FastAPI, APIRouter, HTTPException, Header, UploadFile, File, Response, Query, Form, Request
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import StreamingResponse
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field
from typing import List, Optional, TYPE_CHECKING
if TYPE_CHECKING:
    from pydub import AudioSegment
import uuid
from datetime import datetime, timezone, timedelta
import httpx
import requests
import subprocess
import tempfile
import json
import asyncio
import io
import shutil
import hashlib
import re
import time

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# Optional Google Cloud Storage backend (S3-compatible HMAC). Imported AFTER
# load_dotenv so it can read GCS_* env vars. No-ops if GCS_ENABLED is not set.
import gcs_storage


# Auto-install ffmpeg if missing (survives container restarts)
if not shutil.which("ffmpeg"):
    subprocess.run(["apt-get", "update", "-qq"], capture_output=True)
    subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], capture_output=True)

mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Disable pyannote.audio telemetry (avoids a network phone-home + a torchcodec
# get_duration call we don't need; we feed pyannote in-memory waveforms).
os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")

EMERGENT_LLM_KEY = os.environ.get('EMERGENT_LLM_KEY')
GOOGLE_CLOUD_TTS_API_KEY = os.environ.get('GOOGLE_CLOUD_TTS_API_KEY')
GEMINI_TTS_API_KEY = os.environ.get('GEMINI_TTS_API_KEY')
KIRI_TTS_API_KEY = None  # Kiri disabled — paid integration removed
VOXCPM_SERVER_URL = os.environ.get('VOXCPM_SERVER_URL', '')  # Self-hosted VoxCPM2 GPU server
HF_TOKEN = os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_HUB_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')

GOOGLE_TTS_SYNTHESIZE_URL = "https://texttospeech.googleapis.com/v1/text:synthesize"
GOOGLE_TTS_VOICES_URL = "https://texttospeech.googleapis.com/v1/voices"

APP_NAME = "voxidub"
LOCAL_STORAGE_DIR = Path("/app/uploads")
LOCAL_STORAGE_DIR.mkdir(parents=True, exist_ok=True)

# Optional Colab GPU helper for Demucs vocal-separation. When COLAB_GPU_URL is
# set in backend/.env, extract_background_audio() POSTs the video to Colab and
# gets back a no-vocals WAV in ~6s instead of running Demucs on the CPU pod
# (which takes ~25s per 30s chunk). Set up via /app/colab/voxidub_gpu.ipynb.
COLAB_GPU_URL = os.environ.get("COLAB_GPU_URL", "").rstrip("/") or None
COLAB_GPU_SECRET = os.environ.get("COLAB_GPU_SECRET", "") or None

# Per-user "Bring Your Own GPU": each logged-in user can save their OWN Colab GPU
# URL + secret. We stash the active request's user config in a contextvar (set in
# get_current_user) so the deep GPU helpers (Demucs/diarize) transparently use the
# requesting user's Colab, falling back to the server-default COLAB_GPU_URL above
# when the user hasn't configured one. NOTE: run_in_executor does NOT copy the
# context to worker threads, so GPU-bound executor calls capture & .run() a copied
# context (see _ctx_run helper) to carry this value across the thread boundary.
import contextvars as _ctxvars
_user_colab_ctx = _ctxvars.ContextVar("user_colab", default=None)
# Per-request diarization options (e.g. {"num_speakers": 3}). 0/None = auto-detect.
_diar_opts_ctx = _ctxvars.ContextVar("diar_opts", default=None)


def _diar_num_speakers():
    """Fixed speaker count for this request's diarization, or None for auto."""
    opts = _diar_opts_ctx.get() or {}
    try:
        n = int(opts.get("num_speakers") or 0)
    except Exception:
        n = 0
    return n if 1 <= n <= 20 else None

def _set_user_colab(url: str, secret: str):
    """Store the requesting user's Colab config for the current async context."""
    _user_colab_ctx.set({"url": (url or "").rstrip("/") or None, "secret": (secret or None)})

def _resolve_colab():
    """Return (url, secret) for the active user's Colab, else the server default."""
    cfg = _user_colab_ctx.get()
    if cfg and cfg.get("url"):
        return cfg["url"], cfg.get("secret")
    return COLAB_GPU_URL, COLAB_GPU_SECRET


class GpuOfflineError(RuntimeError):
    """Raised when a per-user ('bring your own GPU') Colab is required for a heavy
    step but is offline. In this mode we deliberately DO NOT fall back to the
    server CPU — the user is told to reopen their Colab instead."""
    pass


def _gpu_required():
    """True when heavy GPU steps (Demucs vocal-removal / background-extraction /
    diarization) must NOT run on the server CPU — they raise GpuOfflineError if the
    user's Colab is unreachable instead of loading >1GB PyTorch models into RAM.

    True when EITHER:
      - GPU_OFFLOAD_ONLY=true (global, default true) — keeps the server memory-light
        so it never OOM-crashes on small (1Gi) production pods, or
      - the active request's user has configured their OWN Colab GPU (per-user mode).
    Set GPU_OFFLOAD_ONLY=false only on a big-RAM host where server-side CPU ML is wanted."""
    if os.environ.get("GPU_OFFLOAD_ONLY", "true").strip().lower() in ("1", "true", "yes", "on"):
        return True
    cfg = _user_colab_ctx.get()
    return bool(cfg and cfg.get("url"))

def _ctx_run(fn):
    """Wrap a 0-arg callable so it runs inside a COPY of the current context.
    Use as: loop.run_in_executor(None, _ctx_run(lambda: heavy(...)))  — this lets
    the per-user Colab contextvar survive the executor's thread hop."""
    ctx = _ctxvars.copy_context()
    return lambda: ctx.run(fn)

# Colab Free parks idle kernels, so the FIRST GPU request after a few idle
# minutes pays a ~100s cold-start (verified: cold=104s vs warm=3s, GPU itself
# is only ~0.8s). A lightweight /health ping every 60s keeps the Colab kernel
# + ngrok tunnel active so real Demucs/diarize requests stay ~3-8s.
COLAB_KEEPALIVE_SECONDS = int(os.environ.get("COLAB_KEEPALIVE_SECONDS", "60"))
_colab_keepalive = {
    "enabled": False,
    "last_ping_at": None,
    "last_ok": None,
    "consecutive_failures": 0,
    "interval_s": COLAB_KEEPALIVE_SECONDS,
}

# Background task queue
processing_queue = asyncio.Queue()
queue_status = {}  # project_id -> {"position": int, "status": str, "step": str, "progress": int, "total": int, "started_at": float}

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def make_llm_chat(api_key=None, session_id=None, system_message=""):
    """Factory used at every LLM call site — Emergent universal key via
    emergentintegrations LlmChat."""
    from emergentintegrations.llm.chat import LlmChat as _EmergentLlmChat
    return _EmergentLlmChat(api_key=api_key or EMERGENT_LLM_KEY, session_id=session_id, system_message=system_message)

if HF_TOKEN:
    # Make sure all huggingface_hub-based libraries (transformers, speechbrain,
    # demucs, gradio_client) see the token. Setting env vars covers every code path.
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
    os.environ["HUGGINGFACE_HUB_TOKEN"] = HF_TOKEN
    logger.info(f"HuggingFace token loaded (***{HF_TOKEN[-6:]})")
else:
    logger.info("HuggingFace token NOT set — falling back to anonymous access")

def put_object(path: str, data: bytes, content_type: str) -> dict:
    file_path = LOCAL_STORAGE_DIR / path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "wb") as f:
        f.write(data)
    # Mirror to cloud (GCS) for durable, unlimited storage when configured.
    try:
        gcs_storage.upload_bytes(data, path, content_type)
    except Exception:
        pass
    return {"path": path, "size": len(data)}


def _free_disk_gb() -> float:
    """Free disk space (GB) on the storage volume. Fail-open (large number) if it
    can't be measured, so we never block uploads due to a stat error."""
    import shutil
    try:
        return shutil.disk_usage(str(LOCAL_STORAGE_DIR)).free / (1024 ** 3)
    except Exception:
        return 999.0


def _assert_disk_space(min_free_gb: float = None):
    """Reject with 503 if free disk is below the threshold, so a BURST of
    simultaneous uploads can't fill the disk and crash the server. Threshold is
    tunable via env MIN_FREE_DISK_GB (default 1.5 GB)."""
    if min_free_gb is None:
        min_free_gb = float(os.environ.get("MIN_FREE_DISK_GB", "1.5"))
    if _free_disk_gb() < min_free_gb:
        raise HTTPException(status_code=503, detail={
            "code": "STORAGE_FULL",
            "message": "Server storage is temporarily full. Please try again in a few minutes.",
        })


async def stream_upload_to_object(file, path: str, max_bytes: int = None, chunk_size: int = 1024 * 1024) -> dict:
    """Stream an UploadFile to disk in chunks so a single request never holds the
    whole file (up to 500MB) in RAM — this is what lets many people upload at the
    same time without OOM-crashing the server. Enforces max_bytes while writing and
    removes the partial file if exceeded. Returns {"path", "size"}."""
    file_path = LOCAL_STORAGE_DIR / path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    try:
        with open(file_path, "wb") as f:
            since_check = 0
            hard_floor = float(os.environ.get("DISK_HARD_FLOOR_GB", "0.4"))
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if max_bytes and total > max_bytes:
                    raise HTTPException(status_code=400, detail="File too large. Max 500MB")
                f.write(chunk)
                # Re-check disk every ~50MB so concurrent uploads can't silently
                # fill the volume mid-write. Aborting unlinks the partial (below).
                since_check += len(chunk)
                if since_check >= 50 * 1024 * 1024:
                    since_check = 0
                    if _free_disk_gb() < hard_floor:
                        raise HTTPException(status_code=507, detail={
                            "code": "STORAGE_FULL",
                            "message": "Server storage filled up during upload. Please try again shortly.",
                        })
    except HTTPException:
        try:
            file_path.unlink()
        except Exception:
            pass
        raise
    except Exception:
        try:
            file_path.unlink()
        except Exception:
            pass
        raise
    return {"path": path, "size": total}

def get_object(path: str) -> tuple:
    file_path = LOCAL_STORAGE_DIR / path
    if not file_path.exists():
        # Pull from cloud (GCS) into the local working cache if available,
        # so the whole processing pipeline works even after local eviction.
        if not gcs_storage.download_to(path, str(file_path)):
            raise FileNotFoundError(f"File not found: {path}")
    with open(file_path, "rb") as f:
        data = f.read()
    ext = path.split(".")[-1].lower() if "." in path else ""
    content_types = {
        "mp4": "video/mp4", "mov": "video/quicktime", "avi": "video/x-msvideo",
        "mp3": "audio/mpeg", "wav": "audio/wav", "m4a": "audio/mp4",
        "webm": "video/webm", "mkv": "video/x-matroska", "flac": "audio/flac"
    }
    return data, content_types.get(ext, "application/octet-stream")


def delete_object(path: str, local_only: bool = False):
    """Delete a file from local storage (and the cloud copy unless local_only)."""
    file_path = LOCAL_STORAGE_DIR / path
    if file_path.exists():
        file_path.unlink()
    if not local_only:
        try:
            gcs_storage.delete(path)
        except Exception:
            pass


# Keep references to background offload tasks so they aren't garbage-collected.
_bg_offload_tasks = set()


async def _gcs_offload_original(local_path: str, key: str):
    """Upload the original media to cloud storage in the background so the HTTP
    upload response stays fast. The local working copy serves preview/processing
    until the cleanup sweep evicts it; the cloud copy then takes over."""
    try:
        ok = await asyncio.get_event_loop().run_in_executor(
            None, gcs_storage.upload_file, local_path, key)
        if ok:
            logger.info(f"Offloaded original to cloud storage: {key}")
        else:
            logger.warning(f"Cloud offload returned False for {key}")
    except Exception as e:
        logger.warning(f"Cloud offload error for {key}: {e}")

def get_file_type(filename: str) -> str:
    ext = filename.lower().split('.')[-1] if '.' in filename else ''
    if ext in ['mp4', 'mov', 'avi', 'mkv', 'webm', 'flv', 'wmv']:
        return 'video'
    elif ext in ['mp3', 'wav', 'ogg', 'flac', 'm4a', 'aac']:
        return 'audio'
    return 'unknown'

def get_media_duration(file_path: str) -> float:
    """Get media duration in seconds using ffprobe"""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", file_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except (ValueError, AttributeError):
        return 0.0

def merge_audio_with_video(video_path: str, audio_path: str, output_path: str):
    cmd = [
        "ffmpeg", "-y", "-i", video_path, "-i", audio_path,
        "-c:v", "copy", "-map", "0:v:0", "-map", "1:a:0",
        "-shortest", output_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise Exception(f"FFmpeg error: {result.stderr}")

def burn_subtitles_into_video(video_path: str, srt_path: str, audio_path: str, output_path: str):
    """Burn subtitles and replace audio in one FFmpeg pass"""
    cmd = [
        "ffmpeg", "-y", "-i", video_path, "-i", audio_path,
        "-vf", f"subtitles={srt_path}:force_style='FontName=Noto Sans Khmer,FontSize=22,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2,Shadow=1,MarginV=30'",
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", output_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning(f"Subtitle burn failed, falling back to audio-only merge: {result.stderr}")
        merge_audio_with_video(video_path, audio_path, output_path)

# ─────────────────────────────────────────────────────────────────────────────
# Khmer honorifics / address-term helpers
# ─────────────────────────────────────────────────────────────────────────────
# Khmer needs the right term-of-address (ម៉ាក់, ប៉ា, ពូ, មីង, លោកគ្រូពេទ្យ,
# អែង, កូន, បង, ប្អូន …). A literal "you / he / she" sounds robotic. We map
# the English relationship blurbs from the Claude character analysis to Khmer
# honorifics, then inject the glossary into the Gemini translation prompt so
# every "you / mother / doctor" in the source is rendered with the correct
# Khmer term.
KHMER_HONORIFICS_RULES = [
    # (substring to look for in relationships, khmer term)
    ("mother", "ម៉ាក់"),
    ("mom", "ម៉ាក់"),
    ("mum", "ម៉ាក់"),
    ("father", "ប៉ា"),
    ("dad", "ប៉ា"),
    ("grandmother", "យាយ"),
    ("grandma", "យាយ"),
    ("grandfather", "តា"),
    ("grandpa", "តា"),
    ("uncle", "ពូ"),
    ("aunt", "មីង"),
    ("auntie", "មីង"),
    ("doctor", "លោកគ្រូពេទ្យ"),
    ("teacher", "លោកគ្រូ"),
    ("elder brother", "បង"),
    ("older brother", "បង"),
    ("elder sister", "បង"),
    ("older sister", "បង"),
    ("younger brother", "ប្អូន"),
    ("younger sister", "ប្អូន"),
    ("son", "កូន"),
    ("daughter", "កូន"),
    ("child of", "កូន"),
    ("husband", "ប្ដី"),
    ("wife", "ប្រពន្ធ"),
    ("king", "ព្រះមហាក្សត្រ"),
    ("queen", "ព្រះមហាក្សត្រី"),
    ("emperor", "ព្រះចៅអធិរាជ"),
    ("prince", "ព្រះអង្គម្ចាស់"),
    ("princess", "ព្រះនាង"),
    ("master", "លោកម្ចាស់"),
    ("servant", "អ្នកបម្រើ"),
    ("friend", "មិត្ត"),
]


def infer_khmer_address(relationships, character_name, gender, age):
    """Best-guess Khmer term-of-address for an actor based on the relationship
    blurb from the Claude analysis. Returns None if nothing matched."""
    blob = " ".join([str(relationships or ""), str(character_name or "")]).lower()
    if not blob.strip():
        return None
    for needle, khmer in KHMER_HONORIFICS_RULES:
        if needle in blob:
            if khmer == "លោកគ្រូពេទ្យ" and gender == "female":
                return "លោកស្រីគ្រូពេទ្យ"
            if khmer == "លោកគ្រូ" and gender == "female":
                return "លោកស្រី"
            return khmer
    if age == "elder":
        return "លោក" if gender == "male" else "លោកស្រី"
    return None


def build_translation_glossary(actors):
    """Build a Khmer honorifics glossary string from the project's actors.
    Returns empty string if no actor has a khmer_address."""
    if not actors:
        return ""
    lines = []
    for a in actors:
        kh = (a.get("khmer_address") or "").strip()
        if not kh:
            continue
        name = a.get("character_name") or a.get("khmer_character_name") or a.get("id") or "Speaker"
        lines.append(f'- When other characters address or refer to "{name}", use the Khmer term "{kh}".')
    if not lines:
        return ""
    return (
        "\n\nKHMER HONORIFICS GLOSSARY (apply consistently):\n"
        + "\n".join(lines)
        + '\nAlso prefer natural Khmer kinship/respect terms (ម៉ាក់, ប៉ា, ពូ, មីង, បង, ប្អូន, កូន, លោក, លោកស្រី, អែង) over literal "you / he / she" wherever the relationship is clear.'
    )



def generate_srt(segments: list) -> str:
    """Generate SRT subtitle file content from segments"""
    srt_lines = []
    for i, seg in enumerate(segments):
        if not seg.get("translated"):
            continue
        start = seg.get("start", 0)
        end = seg.get("end", start + 3)
        start_ts = f"{int(start//3600):02d}:{int((start%3600)//60):02d}:{int(start%60):02d},{int((start%1)*1000):03d}"
        end_ts = f"{int(end//3600):02d}:{int((end%3600)//60):02d}:{int(end%60):02d},{int((end%1)*1000):03d}"
        srt_lines.append(f"{i+1}")
        srt_lines.append(f"{start_ts} --> {end_ts}")
        srt_lines.append(seg["translated"])
        srt_lines.append("")
    return "\n".join(srt_lines)

def adjust_pitch(input_path: str, output_path: str, pitch_semitones: int):
    """Adjust audio pitch using FFmpeg without changing speed.
    pitch_semitones: negative = deeper/older, positive = higher/younger
    Range: -12 to +12 semitones
    """
    if pitch_semitones == 0:
        import shutil
        shutil.copy2(input_path, output_path)
        return
    ratio = 2 ** (pitch_semitones / 12.0)
    atempo = 1.0 / ratio
    atempo_filters = []
    t = atempo
    while t > 2.0:
        atempo_filters.append("atempo=2.0")
        t /= 2.0
    while t < 0.5:
        atempo_filters.append("atempo=0.5")
        t *= 2.0
    atempo_filters.append(f"atempo={t:.4f}")
    filter_chain = f"asetrate=44100*{ratio:.4f},aresample=44100," + ",".join(atempo_filters)
    cmd = ["ffmpeg", "-y", "-i", input_path, "-af", filter_chain, output_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning(f"Pitch adjustment failed: {result.stderr}")
        import shutil
        shutil.copy2(input_path, output_path)


# --- Extracted helpers for transcribe_segments ---

def is_whisper_hallucination(text: str) -> bool:
    """Detect Whisper's classic hallucination patterns:
    1. Same character/syllable repeated 3+ times ("孔子孔子孔子孔子", "啊啊啊啊")
    2. Same word/phrase repeated 3+ times ("ខ្ញុំហ្នឹង ខ្ញុំហ្នឹង ខ្ញុំហ្នឹង")
    3. Common Whisper "filler" phrases ("Thanks for watching", "字幕by")
    4. Single character repeated heavily (>50% of text is one char)
    """
    if not text or len(text.strip()) < 2:
        return True
    t = text.strip()
    import re as _re

    # Check 1: same 2-3 char unit repeated >=3 times consecutively (no spaces)
    for unit_len in (2, 3, 4):
        if len(t) >= unit_len * 3:
            unit = t[:unit_len]
            if t.startswith(unit * 3):
                return True

    # Check 2: same WORD repeated 3+ times (e.g. "ខ្ញុំហ្នឹង ខ្ញុំហ្នឹង ខ្ញុំហ្នឹង")
    words_lower = [w.lower() for w in t.split()]
    if len(words_lower) >= 3:
        # Look for any 1-3 word phrase that repeats 3+ times consecutively
        for phrase_len in (1, 2, 3):
            if len(words_lower) >= phrase_len * 3:
                phrase = words_lower[:phrase_len]
                consecutive_repeats = 1
                for i in range(phrase_len, len(words_lower) - phrase_len + 1, phrase_len):
                    if words_lower[i:i + phrase_len] == phrase:
                        consecutive_repeats += 1
                        if consecutive_repeats >= 3:
                            return True
                    else:
                        break

    # Check 3: common Whisper hallucination phrases (multilingual)
    hallucination_phrases = [
        "thanks for watching", "thank you for watching", "subscribe", "字幕",
        "字幕志愿者", "由Amara.org社区提供", "MBC", "請不吝點贊", "translated by",
        "字幕製作", "Subtitles", "Subscribe to my channel", "感謝觀看",
    ]
    t_lower = t.lower()
    for phrase in hallucination_phrases:
        if phrase.lower() in t_lower and len(t) < len(phrase) + 30:
            return True

    # Check 4: single character dominance (any length text)
    stripped = t.replace(" ", "")
    if len(stripped) >= 4:
        from collections import Counter
        c = Counter(stripped)
        most = c.most_common(1)
        if most and most[0][1] / max(1, len(stripped)) > 0.7:
            return True

    return False


def merge_whisper_segments(raw_segments: list) -> list:
    """Merge short Whisper segments into natural sentences.
    Drops hallucinated segments (e.g. '孔子孔子孔子') so they never reach
    translation/TTS — these come from Whisper running on music/silent video."""
    merged = []
    current = None
    dropped = 0
    for seg in raw_segments:
        text = seg.get('text', '').strip()
        start = seg.get('start', 0)
        end = seg.get('end', 0)
        if not text:
            continue
        # Skip Whisper hallucinations — they pollute translation + TTS
        if is_whisper_hallucination(text):
            dropped += 1
            continue
        if current is None:
            current = {"start": start, "end": end, "text": text}
        else:
            gap = start - current["end"]
            current_len = current["end"] - current["start"]
            if gap < 0.5 and current_len < 5.0 and len(current["text"]) < 40:
                current["end"] = end
                current["text"] += text
            else:
                merged.append(current)
                current = {"start": start, "end": end, "text": text}
    if current:
        merged.append(current)
    if dropped > 0:
        logger.info(f"merge_whisper_segments: dropped {dropped} hallucinated segments (e.g. repeated chars)")
    return merged


def build_actors_from_segments(segments: list) -> list:
    """Build actor list from detected speaker info in segments.

    Assigns a DISTINCT Edge Khmer voice to each actor by rotating through the
    male/female voice pools. This way — the moment speakers are detected,
    every actor already sounds different (no need for the user to manually
    pick a voice per speaker just to preview).
    """
    # Edge Khmer voices (Neural2). Only 2 native km-KH, so for 3+ actors we
    # fallback to distinct tone via MMS male/female + Gemini preset names for display.
    # Edge-native Khmer pool (2 voices):
    edge_km_males = ["dara"]      # km-KH-PisethNeural
    edge_km_females = ["sophea"]  # km-KH-SreymomNeural
    # Gemini free-tier preset pool — used ONLY for display-level DIFFERENTIATION
    # so each actor looks distinct in the table. The actual audio still plays
    # as Edge Piseth/Sreymom until the user commits a Gemini voice.
    gemini_males = ["Fenrir", "Charon", "Puck", "Orus", "Algieba", "Alnilam", "Rasalgethi"]
    gemini_females = ["Kore", "Leda", "Aoede", "Sulafat", "Despina", "Erinome", "Autonoe"]

    speaker_info = {}
    speaker_roles = {}
    first_seen_order = []  # preserve order of appearance for deterministic voice assignment
    for seg in segments:
        spk = seg.get("speaker", "SPEAKER_00")
        if spk not in speaker_info:
            first_seen_order.append(spk)
            speaker_info[spk] = {
                "gender": seg.get("gender", "female"),
                "first_start": seg.get("start", 0),
                "last_end": seg.get("end", 0),
                "total_time": 0,
                "line_count": 0,
            }
        if spk not in speaker_roles and seg.get("role"):
            speaker_roles[spk] = seg["role"]
        info = speaker_info[spk]
        info["last_end"] = max(info["last_end"], seg.get("end", 0))
        info["first_start"] = min(info["first_start"], seg.get("start", 0))
        info["total_time"] += (seg.get("end", 0) - seg.get("start", 0))
        info["line_count"] += 1

    actors = []
    m_idx = 0  # index through male voice pool
    f_idx = 0  # index through female voice pool
    for spk in first_seen_order:
        info = speaker_info[spk]
        role = speaker_roles.get(spk, "")
        # Gender-only label (Male/Female). No age inference — the user clones
        # their own voice and doesn't want "Boy/Girl" (which implies young age).
        gender_tag = "Male" if info["gender"] == "male" else "Female"
        label = f"{role} ({gender_tag})" if role else gender_tag

        # Round-robin DISTINCT voice per actor so preview immediately shows variety
        if info["gender"] == "male":
            # First male actor gets Edge dara; additional male actors use Gemini preset
            if m_idx == 0:
                voice = "dara"
                tts_provider = "edge"
                gem_voice = None
            else:
                voice = "dara"  # keep fallback voice so Edge still works
                tts_provider = "gemini"
                gem_voice = gemini_males[(m_idx - 1) % len(gemini_males)]
            m_idx += 1
        else:
            if f_idx == 0:
                voice = "sophea"
                tts_provider = "edge"
                gem_voice = None
            else:
                voice = "sophea"
                tts_provider = "gemini"
                gem_voice = gemini_females[(f_idx - 1) % len(gemini_females)]
            f_idx += 1

        actor = {
            "id": spk, "label": label, "gender": info["gender"],
            "role": role, "voice": voice,
            "custom_voice": None, "total_speaking_time": round(info["total_time"], 1),
            "line_count": info["line_count"],
            "first_start": round(info["first_start"], 1),
            "last_end": round(info["last_end"], 1),
            "tts_provider": tts_provider,
        }
        if gem_voice:
            actor["gemini_voice"] = gem_voice
            actor["gemini_voice_display"] = gem_voice
        actors.append(actor)
    return actors


def apply_speaker_detections(segments: list, detections: list) -> list:
    """Apply GPT speaker detection results to segments."""
    for d in detections:
        idx = d.get("idx", -1)
        if 0 <= idx < len(segments):
            gender = d.get("gender", "female")
            speaker = d.get("speaker", "SPEAKER_00")
            role = d.get("role", "")
            segments[idx]["gender"] = gender
            segments[idx]["speaker"] = speaker
            segments[idx]["voice"] = "dara" if gender == "male" else "sophea"
            if role:
                segments[idx]["role"] = role
    return segments


def apply_fallback_speakers(segments: list) -> list:
    """Fallback speaker assignment when GPT detection fails."""
    for i in range(len(segments)):
        segments[i]["speaker"] = f"SPEAKER_{str(i % 2).zfill(2)}"
        segments[i]["gender"] = "female" if i % 2 == 0 else "male"
        segments[i]["voice"] = "sophea" if i % 2 == 0 else "dara"
    return segments


# --- SpeechBrain Audio-based Speaker Detection ---
_speaker_classifier = None

def get_speaker_classifier():
    """Lazy load SpeechBrain ECAPA-TDNN speaker embedding model."""
    global _speaker_classifier
    if _speaker_classifier is None:
        try:
            from speechbrain.inference.speaker import EncoderClassifier
            cache_dir = os.path.join(str(Path.home()), ".cache", "spkrec-ecapa")
            os.makedirs(cache_dir, exist_ok=True)
            _speaker_classifier = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=cache_dir
            )
            logger.info("SpeechBrain ECAPA-TDNN speaker model loaded")
        except Exception as e:
            logger.warning(f"SpeechBrain model unavailable (ML deps may not be installed): {e}")
            return None
    return _speaker_classifier

def detect_speakers_audio(audio_path: str, segments: list) -> list:
    """Detect speakers from audio using SpeechBrain embeddings + clustering.
    Also detects gender using pitch analysis (F0)."""
    import numpy as np
    import wave
    import struct

    classifier = get_speaker_classifier()
    if classifier is None:
        logger.warning("SpeechBrain unavailable, using fallback speaker assignment")
        return apply_fallback_speakers(segments)

    import torch
    from sklearn.cluster import AgglomerativeClustering
    
    # Read full audio
    with wave.open(audio_path, 'r') as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
        all_samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    embeddings = []
    valid_indices = []
    pitches = []

    for i, seg in enumerate(segments):
        start_sample = int(seg["start"] * sr)
        end_sample = int(seg["end"] * sr)
        chunk = all_samples[start_sample:end_sample]
        
        # Skip very short segments (< 0.3s)
        if len(chunk) < int(0.3 * sr):
            embeddings.append(None)
            pitches.append(None)
            continue
        
        # Get speaker embedding
        try:
            audio_tensor = torch.tensor(chunk).unsqueeze(0)
            emb = classifier.encode_batch(audio_tensor).squeeze().detach().numpy()
            embeddings.append(emb)
            valid_indices.append(i)
        except Exception as e:
            logger.warning(f"Embedding failed for segment {i}: {e}")
            embeddings.append(None)
        
        # Pitch analysis for gender detection (autocorrelation F0)
        try:
            # Downsample to 16kHz if needed
            chunk_16k = chunk
            frame_len = len(chunk_16k)
            if frame_len < sr * 0.1:
                pitches.append(None)
                continue
            # Autocorrelation to find fundamental frequency
            # Search between 70Hz (male) and 300Hz (female)
            min_lag = int(sr / 300)  # highest freq
            max_lag = int(sr / 70)   # lowest freq
            max_lag = min(max_lag, frame_len - 1)
            if min_lag >= max_lag:
                pitches.append(None)
                continue
            # Compute autocorrelation for lag range
            best_lag = min_lag
            best_corr = -1
            chunk_norm = chunk_16k - np.mean(chunk_16k)
            energy = np.sum(chunk_norm ** 2)
            if energy < 1e-6:
                pitches.append(None)
                continue
            for lag in range(min_lag, max_lag):
                corr = np.sum(chunk_norm[:frame_len-lag] * chunk_norm[lag:]) / energy
                if corr > best_corr:
                    best_corr = corr
                    best_lag = lag
            if best_corr > 0.3:  # voiced speech threshold
                f0 = sr / best_lag
                pitches.append(f0)
            else:
                pitches.append(None)
        except Exception:
            pitches.append(None)

    # Cluster valid embeddings
    valid_embs = [embeddings[i] for i in valid_indices]
    
    if len(valid_embs) < 2:
        # Only one segment or less, assign single speaker
        for seg in segments:
            seg["speaker"] = "SPEAKER_00"
            seg["gender"] = "male"
            seg["voice"] = "dara"
        return segments

    emb_matrix = np.array(valid_embs)
    
    # Determine number of clusters (max 6 speakers)
    # Use distance threshold for automatic cluster count
    try:
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=0.7,
            metric="cosine",
            linkage="average"
        ).fit(emb_matrix)
        labels = clustering.labels_
        n_speakers = len(set(labels))
        # Cap at 6 speakers
        if n_speakers > 6:
            clustering = AgglomerativeClustering(
                n_clusters=6, metric="cosine", linkage="average"
            ).fit(emb_matrix)
            labels = clustering.labels_
            n_speakers = 6
    except Exception:
        # Fallback: assume 2 speakers
        clustering = AgglomerativeClustering(
            n_clusters=2, metric="cosine", linkage="average"
        ).fit(emb_matrix)
        labels = clustering.labels_
        n_speakers = 2

    logger.info(f"SpeechBrain clustering: {n_speakers} speakers detected from {len(valid_embs)} segments")

    # Map cluster labels to SPEAKER_XX
    label_map = {}
    next_id = 0
    for label in labels:
        if label not in label_map:
            label_map[label] = f"SPEAKER_{str(next_id).zfill(2)}"
            next_id += 1

    # Assign speakers to valid segments
    for idx_pos, seg_idx in enumerate(valid_indices):
        speaker_label = label_map[labels[idx_pos]]
        segments[seg_idx]["speaker"] = speaker_label

    # Assign nearest speaker to invalid (short) segments
    for i, seg in enumerate(segments):
        if embeddings[i] is None and i not in valid_indices:
            # Copy from nearest valid neighbor
            for offset in [1, -1, 2, -2, 3, -3]:
                neighbor = i + offset
                if 0 <= neighbor < len(segments) and neighbor in valid_indices:
                    segments[i]["speaker"] = segments[neighbor]["speaker"]
                    break

    # Gender detection per speaker using MEDIAN pitch (robust against outlier
    # sub-harmonics and noisy frames). Threshold bumped to 165 Hz which matches
    # standard research and better captures young/high-pitch males common in
    # Khmer dramas/animation (princes, apprentices, teenagers).
    speaker_pitches = {}
    for i, seg in enumerate(segments):
        spk = seg["speaker"]
        if pitches[i] is not None:
            if spk not in speaker_pitches:
                speaker_pitches[spk] = []
            speaker_pitches[spk].append(pitches[i])

    speaker_gender = {}
    speaker_pitch_info = {}  # {speaker: (median_pitch, confidence_band)}
    for spk, plist in speaker_pitches.items():
        if not plist:
            continue
        sorted_p = sorted(plist)
        n = len(sorted_p)
        median_pitch = sorted_p[n // 2] if n % 2 == 1 else (sorted_p[n // 2 - 1] + sorted_p[n // 2]) / 2
        # Confidence band: 150–180 Hz is the overlap zone where mistakes are
        # most likely. We still pick the best guess but log it so the UI can
        # surface a "double-check" hint.
        if 150 <= median_pitch <= 180:
            band = "uncertain"
        elif median_pitch < 150:
            band = "high_confidence_male"
        else:
            band = "high_confidence_female"
        speaker_gender[spk] = "male" if median_pitch < 165 else "female"
        speaker_pitch_info[spk] = (median_pitch, band)
        logger.info(f"{spk}: median pitch={median_pitch:.0f}Hz (n={n}, {band}) → {speaker_gender[spk]}")

    # Apply gender and voice to all segments. Also stamp a pitch_band hint on
    # each segment so the frontend can mark uncertain detections.
    for seg in segments:
        gender = speaker_gender.get(seg["speaker"], "female")
        seg["gender"] = gender
        seg["voice"] = "dara" if gender == "male" else "sophea"
        info = speaker_pitch_info.get(seg["speaker"])
        if info:
            seg["pitch_hz"] = round(info[0], 1)
            seg["pitch_confidence"] = info[1]

    return segments


# --- pyannote.audio 3.1 Speaker Diarization (strong/accurate) ---
_pyannote_pipeline = None
_pyannote_failed = False  # remember a hard failure so we don't retry every run

def get_pyannote_pipeline():
    """Lazy-load pyannote.audio 4.x speaker-diarization-community-1 pipeline.
    Requires HF_TOKEN with access to the gated model
    pyannote/speaker-diarization-community-1 (self-contained: bundles
    segmentation + embedding + PLDA). Returns None if unavailable."""
    global _pyannote_pipeline, _pyannote_failed
    if _pyannote_failed:
        return None
    if _pyannote_pipeline is None:
        try:
            import torch
            from pyannote.audio import Pipeline
            _pyannote_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-community-1", token=HF_TOKEN
            )
            if _pyannote_pipeline is None:
                raise RuntimeError("Pipeline.from_pretrained returned None (gated terms not accepted?)")
            if torch.cuda.is_available():
                _pyannote_pipeline.to(torch.device("cuda"))
            logger.info("pyannote.audio speaker-diarization-community-1 pipeline loaded")
        except Exception as e:
            _pyannote_failed = True
            logger.warning(f"pyannote pipeline unavailable ({e}) — will use SpeechBrain instead")
            return None
    return _pyannote_pipeline


def assign_gender_by_pitch(audio_path: str, segments: list) -> list:
    """Detect gender per speaker using autocorrelation F0 (median pitch).
    Mutates segments in place: sets gender, voice, pitch_hz, pitch_confidence.
    Shared by both the pyannote and SpeechBrain detection paths."""
    import numpy as np
    import wave
    try:
        with wave.open(audio_path, 'r') as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
            all_samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception as e:
        logger.warning(f"gender-by-pitch: cannot read {audio_path}: {e}")
        for seg in segments:
            seg.setdefault("gender", "female")
            seg.setdefault("voice", "sophea")
        return segments

    # FRAME-WISE F0: 40ms frames / 20ms hop, normalized autocorrelation; only
    # clearly voiced frames count. A single autocorrelation over a whole multi-
    # second line is dominated by noise/silence and misreads women as men.
    frame = int(sr * 0.04)
    hop = int(sr * 0.02)
    min_lag = max(1, int(sr / 350))
    max_lag = int(sr / 70)
    nfft = 1 << (2 * frame - 1).bit_length()
    global_rms = float(np.sqrt(np.mean(all_samples ** 2))) if len(all_samples) else 0.0

    def _seg_frame_pitches(chunk):
        out = []
        if len(chunk) < frame:
            return out
        n_frames = 1 + (len(chunk) - frame) // hop
        idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
        frames = chunk[idx]
        frames = frames - frames.mean(axis=1, keepdims=True)
        rms = np.sqrt(np.mean(frames ** 2, axis=1))
        keep = rms > max(1e-4, 0.3 * global_rms)
        if not np.any(keep):
            return out
        frames = frames[keep] * np.hanning(frame)[None, :]
        spec = np.fft.rfft(frames, n=nfft, axis=1)
        ac = np.fft.irfft(np.abs(spec) ** 2, n=nfft, axis=1)[:, :max_lag + 1]
        ac0 = ac[:, :1] + 1e-12
        acn = ac / ac0
        seg_ac = acn[:, min_lag:max_lag + 1]
        best = np.argmax(seg_ac, axis=1)
        best_val = seg_ac[np.arange(len(best)), best]
        lags = best + min_lag
        voiced = best_val > 0.45
        return [float(sr / l) for l, v in zip(lags, voiced) if v]

    speaker_pitches = {}
    for seg in segments:
        chunk = all_samples[int(seg["start"] * sr):int(seg["end"] * sr)]
        fp = _seg_frame_pitches(chunk)
        if fp:
            speaker_pitches.setdefault(seg["speaker"], []).extend(fp)

    speaker_gender, speaker_pitch_info = {}, {}
    for spk, plist in speaker_pitches.items():
        if not plist:
            continue
        sorted_p = sorted(plist); n = len(sorted_p)
        median_pitch = sorted_p[n // 2] if n % 2 == 1 else (sorted_p[n // 2 - 1] + sorted_p[n // 2]) / 2
        if 150 <= median_pitch <= 180:
            band = "uncertain"
        elif median_pitch < 150:
            band = "high_confidence_male"
        else:
            band = "high_confidence_female"
        speaker_gender[spk] = "male" if median_pitch < 165 else "female"
        speaker_pitch_info[spk] = (median_pitch, band)
        logger.info(f"{spk}: median pitch={median_pitch:.0f}Hz (n={n}, {band}) -> {speaker_gender[spk]}")

    for seg in segments:
        gender = speaker_gender.get(seg["speaker"], "female")
        seg["gender"] = gender
        seg["voice"] = "dara" if gender == "male" else "sophea"
        info = speaker_pitch_info.get(seg["speaker"])
        if info:
            seg["pitch_hz"] = round(info[0], 1)
            seg["pitch_confidence"] = info[1]
    return segments


def _diarize_turns_colab(audio_path: str):
    """Run pyannote diarization on the Colab GPU helper (/diarize endpoint).
    Returns list of (start, end, raw_speaker_label), or None if unavailable so
    the caller falls back to local CPU pyannote."""
    _gpu_url, _gpu_secret = _resolve_colab()
    if not _gpu_url:
        return None
    try:
        import requests, time as _t, concurrent.futures
        t0 = _t.time()
        _n_spk = _diar_num_speakers()

        def _call():
            with open(audio_path, "rb") as fh:
                headers = {"ngrok-skip-browser-warning": "1"}
                if _gpu_secret:
                    headers["X-Voxidub-Secret"] = _gpu_secret
                params = {"exclusive": "true"}
                if _n_spk:
                    params["num_speakers"] = str(_n_spk)
                return requests.post(
                    f"{_gpu_url}/diarize",
                    params=params,
                    files={"file": (os.path.basename(audio_path), fh, "application/octet-stream")},
                    headers=headers,
                    timeout=600,
                )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            r = ex.submit(_call).result(timeout=620)
        if r.status_code == 200:
            data = r.json()
            turns = [(float(t["start"]), float(t["end"]), str(t["speaker"])) for t in data.get("turns", [])]
            if turns:
                logger.info(f"Diarization (Colab GPU, engine={data.get('engine', 'pyannote')}, mode={data.get('mode', 'regular')}, num_speakers={_n_spk or 'auto'}): {len(turns)} turns, {data.get('speakers', '?')} speakers in {_t.time()-t0:.1f}s wall, {data.get('seconds','?')}s GPU {('— ' + data['note']) if data.get('note') else ''}")
                return turns
            logger.info("Colab /diarize returned 0 turns — using local pyannote")
        else:
            logger.info(f"Colab /diarize returned {r.status_code} (likely old notebook) — using local pyannote")
    except Exception as e:
        logger.info(f"Colab /diarize unavailable ({e}) — using local pyannote")
    return None


def _diarize_turns_local(audio_path: str):
    """Run pyannote diarization locally on CPU. Returns list of
    (start, end, raw_speaker_label). Raises if pyannote is unavailable.
    Feeds an in-memory {waveform, sample_rate} dict to bypass torchcodec."""
    # In per-user "bring your own GPU" mode, never run pyannote on the server CPU.
    if _gpu_required():
        raise GpuOfflineError("Your Colab GPU is offline. Reopen your Colab notebook (Runtime → Run all) and try again.")
    pipeline = get_pyannote_pipeline()
    if pipeline is None:
        raise RuntimeError("pyannote pipeline unavailable")
    import soundfile as sf
    import torch as _torch
    wav_np, sr = sf.read(audio_path)
    wav = _torch.from_numpy(wav_np).float()
    wav = wav.unsqueeze(0) if wav.ndim == 1 else wav.T  # (channel, time)
    _n_spk = _diar_num_speakers()
    kwargs = {"num_speakers": _n_spk} if _n_spk else {}
    diar_out = pipeline({"waveform": wav, "sample_rate": sr}, **kwargs)
    # Exclusive diarization = one speaker at a time -> cleaner line-to-speaker mapping
    annotation = getattr(diar_out, "exclusive_speaker_diarization", None) or getattr(diar_out, "speaker_diarization", diar_out)
    return [(t.start, t.end, spk) for t, _, spk in annotation.itertracks(yield_label=True)]



def detect_speakers_pyannote(audio_path: str, segments: list) -> list:
    """Strong speaker diarization via pyannote.audio (community-1).
    Assigns SPEAKER_XX to each segment by max temporal overlap with diarization
    turns, then detects gender by pitch. Raises on failure so the caller falls
    back to SpeechBrain."""
    # Get diarization turns — Colab GPU first (fast), then local CPU pyannote.
    turns = _diarize_turns_colab(audio_path)
    if not turns:
        turns = _diarize_turns_local(audio_path)
    if not turns:
        raise RuntimeError("pyannote returned no speaker turns")

    # Map raw pyannote labels -> SPEAKER_00, SPEAKER_01 ... by first appearance
    label_map = {}
    next_id = 0
    for st, en, spk in sorted(turns, key=lambda t: t[0]):
        if spk not in label_map:
            label_map[spk] = f"SPEAKER_{str(next_id).zfill(2)}"
            next_id += 1

    # Assign each Whisper segment to the speaker with the most overlap
    for seg in segments:
        s, e = seg.get("start", 0), seg.get("end", 0)
        best_spk, best_overlap = None, 0.0
        for st, en, spk in turns:
            ov = max(0.0, min(e, en) - max(s, st))
            if ov > best_overlap:
                best_overlap = ov; best_spk = spk
        seg["speaker"] = label_map.get(best_spk, "SPEAKER_00") if best_spk else "SPEAKER_00"

    n_speakers = len(set(s["speaker"] for s in segments))
    logger.info(f"pyannote: {len(label_map)} speakers diarized -> {n_speakers} mapped onto {len(segments)} segments")

    assign_gender_by_pitch(audio_path, segments)
    return segments


def detect_speakers(audio_path: str, segments: list) -> list:
    """Primary speaker detection: pyannote.audio 3.1 (strong) with automatic
    fallback to SpeechBrain ECAPA + clustering if pyannote is unavailable."""
    try:
        return detect_speakers_pyannote(audio_path, segments)
    except GpuOfflineError:
        # Per-user GPU mode: don't run SpeechBrain on the server CPU either —
        # let the caller assign cheap fallback labels instead.
        raise
    except Exception as e:
        logger.warning(f"pyannote diarization failed ({e}) — falling back to SpeechBrain ECAPA")
        return detect_speakers_audio(audio_path, segments)


def _significant_speakers(turns, min_secs: float = 1.5) -> int:
    """Number of speakers with at least `min_secs` of total talk time."""
    tot = {}
    for st, en, spk in turns or []:
        tot[spk] = tot.get(spk, 0.0) + max(0.0, en - st)
    return sum(1 for v in tot.values() if v >= min_secs)


def _diarize_once(audio_path: str):
    turns = _diarize_turns_colab(audio_path)
    if not turns:
        turns = _diarize_turns_local(audio_path)
    return turns or []


def get_diarization_turns(audio_path: str, alt_audio_path: str = None):
    """Return pyannote diarization turns [(start, end, raw_label)] — Colab GPU
    first (fast), then local CPU pyannote. Returns [] if unavailable.
    alt_audio_path: the ORIGINAL mixed audio. In auto speaker-count mode, Demucs
    vocals can make similar voices collapse into ONE speaker — if that happens we
    also diarize the original audio and keep whichever finds more speakers."""
    try:
        turns = _diarize_once(audio_path)
        if (alt_audio_path and alt_audio_path != audio_path and os.path.exists(alt_audio_path)
                and not _diar_num_speakers() and _significant_speakers(turns) < 2):
            try:
                alt = _diarize_once(alt_audio_path)
                if _significant_speakers(alt) > _significant_speakers(turns):
                    logger.info(f"Diarization: cleaned vocals found {_significant_speakers(turns)} speaker(s), "
                                f"original audio found {_significant_speakers(alt)} — using original audio")
                    turns = alt
            except Exception as e:
                logger.info(f"Diarization on original audio skipped: {e}")
        return turns or []
    except Exception as e:
        logger.warning(f"Diarization turns unavailable: {e}")
        return []


def _dominant_speaker(s, e, turns):
    """Raw speaker label with the most temporal overlap with [s, e]."""
    best_spk, best_ov = None, 0.0
    for st, en, spk in turns:
        ov = max(0.0, min(e, en) - max(s, st))
        if ov > best_ov:
            best_ov, best_spk = ov, spk
    return best_spk


def _as_dict(o):
    if isinstance(o, dict):
        return o
    if hasattr(o, "model_dump"):
        return o.model_dump()
    return {k: getattr(o, k, None) for k in ("start", "end", "text", "word")}


def _speaker_at(ws, we, turns, max_gap: float = 0.6):
    """Speaker whose diarization turns overlap the word [ws, we] the most
    (zero-length / tiny turns can't win on a mere midpoint touch). If nothing
    overlaps, the nearest turn within max_gap seconds, else None."""
    ov = {}
    for st, en, spk in turns:
        o = min(we, en) - max(ws, st)
        if o > 0:
            ov[spk] = ov.get(spk, 0.0) + o
    if ov:
        return max(ov, key=ov.get)
    t = (ws + we) / 2
    best, best_d = None, max_gap
    for st, en, spk in turns:
        d = st - t if t < st else t - en
        if d < best_d:
            best, best_d = spk, d
    return best


def split_segments_by_word_speakers(raw_segments: list, words: list, turns: list) -> list:
    """WORD-LEVEL speaker assignment. Whisper's segment timestamps can drift by
    several seconds in fast dialogue, so we (1) give every word the diarized
    speaker at its midpoint, (2) smooth out 1-word blips, (3) split a segment
    wherever the speaker changes and tighten its start/end to its real words.
    Returns [{start, end, text, spk}]."""
    words = [_as_dict(w) for w in (words or [])]
    words = [w for w in words if w.get("start") is not None and w.get("end") is not None and (w.get("word") or "").strip()]
    out = []
    wi = 0
    segs = [_as_dict(x) for x in raw_segments]
    segs = [x for x in segs if (x.get("text") or "").strip()]
    for si, seg in enumerate(segs):
        text = (seg.get("text") or "").strip()
        s, e = float(seg.get("start") or 0), float(seg.get("end") or 0)
        # never take words that belong to the NEXT Whisper line
        upper = e + 0.3
        if si + 1 < len(segs):
            upper = min(upper, float(segs[si + 1].get("start") or upper))
        # words belonging to this segment (by midpoint), consumed in order
        while wi < len(words) and (words[wi]["start"] + words[wi]["end"]) / 2 < s - 0.3:
            wi += 1
        ws = []
        j = wi
        while j < len(words) and (words[j]["start"] + words[j]["end"]) / 2 <= upper:
            ws.append(words[j])
            j += 1
        wi = j
        if not ws:
            out.append({"start": s, "end": e, "text": text, "spk": _dominant_speaker(s, e, turns)})
            continue
        spks = [_speaker_at(w["start"], w["end"], turns) for w in ws]
        # fill unknowns from neighbours
        for k in range(len(spks)):
            if spks[k] is None:
                spks[k] = next((x for x in spks[k:] if x is not None), None) or (spks[k - 1] if k else None)
        # group into runs
        runs = []
        for w, sp in zip(ws, spks):
            if runs and runs[-1]["spk"] == sp:
                runs[-1]["words"].append(w)
            else:
                runs.append({"spk": sp, "words": [w]})
        handed_back = False
        # A short leading run that matches the PREVIOUS line's speaker is a word
        # Whisper put in the wrong segment (e.g. a trailing particle like "吗") —
        # hand it back to the previous line instead of starting a new one.
        if len(runs) > 1 and out and out[-1]["spk"] == runs[0]["spk"]:
            r0 = runs[0]
            if ((len(r0["words"]) < 2 or (r0["words"][-1]["end"] - r0["words"][0]["start"]) < 0.5)
                    and r0["words"][0]["start"] - out[-1]["end"] < 0.25):
                sp_prev = " " in out[-1]["text"]
                out[-1]["text"] = (out[-1]["text"] + (" " if sp_prev else "") +
                                   (" " if sp_prev else "").join((w["word"] or "").strip() for w in r0["words"])).strip()
                out[-1]["end"] = max(out[-1]["end"], r0["words"][-1]["end"])
                runs.pop(0)
                handed_back = True
        # smooth blips: a run of <3 words or <1.0s joins its longer neighbour
        # (only a substantial change of voice splits a Whisper line in two)
        changed = True
        while changed and len(runs) > 1:
            changed = False
            # handle the SMALLEST offending run first so the line keeps its main voice
            order = sorted(range(len(runs)), key=lambda q: (len(runs[q]["words"]), runs[q]["words"][-1]["end"] - runs[q]["words"][0]["start"]))
            for k in order:
                r = runs[k]
                dur = r["words"][-1]["end"] - r["words"][0]["start"]
                if len(r["words"]) < 3 or dur < 1.0:
                    if k == 0:
                        nb = 1
                    elif k == len(runs) - 1:
                        nb = k - 1
                    else:
                        nb = k - 1 if len(runs[k - 1]["words"]) >= len(runs[k + 1]["words"]) else k + 1
                    if nb < k:
                        runs[nb]["words"].extend(r["words"])
                    else:
                        runs[nb]["words"] = r["words"] + runs[nb]["words"]
                    runs.pop(k)
                    # merge now-adjacent same-speaker runs
                    m = []
                    for rr in runs:
                        if m and m[-1]["spk"] == rr["spk"]:
                            m[-1]["words"].extend(rr["words"])
                        else:
                            m.append(rr)
                    runs = m
                    changed = True
                    break
        spaced = " " in text.strip()
        if len(runs) == 1 and not handed_back:
            r = runs[0]
            out.append({"start": r["words"][0]["start"], "end": r["words"][-1]["end"], "text": text, "spk": r["spk"]})
        else:
            for r in runs:
                piece = (" " if spaced else "").join((w["word"] or "").strip() for w in r["words"]).strip()
                if piece:
                    out.append({"start": r["words"][0]["start"], "end": r["words"][-1]["end"], "text": piece, "spk": r["spk"]})
    return out


def merge_whisper_segments_speaker_aware(raw_segments: list, turns: list, words: list = None) -> list:
    """Like merge_whisper_segments, but SPEAKER-AWARE: assigns each raw Whisper
    line its dominant diarized speaker first, then only merges neighbouring lines
    that share the SAME speaker. This stops a quick 2-person exchange from being
    glued into one segment (which would then be voiced by a single actor)."""
    cleaned = []
    dropped = 0
    if words:
        pieces = split_segments_by_word_speakers(raw_segments, words, turns)
        logger.info(f"merge(speaker-aware): word-level speaker split {len(raw_segments)} raw -> {len(pieces)} pieces")
    else:
        pieces = []
        for seg in raw_segments:
            seg = _as_dict(seg)
            text = (seg.get('text') or '').strip()
            s, e = seg.get('start', 0), seg.get('end', 0)
            pieces.append({"start": s, "end": e, "text": text, "spk": _dominant_speaker(s, e, turns)})
    for seg in pieces:
        text = (seg.get('text') or '').strip()
        if not text:
            continue
        if is_whisper_hallucination(text):
            dropped += 1
            logger.info(f"merge(speaker-aware): dropped as hallucination [{seg.get('start', 0):.1f}-{seg.get('end', 0):.1f}]: {text[:60]}")
            continue
        cleaned.append(seg)
    if dropped:
        logger.info(f"merge(speaker-aware): dropped {dropped} hallucinated segments")

    merged = []
    current = None
    for seg in cleaned:
        if current is None:
            current = dict(seg)
            continue
        gap = seg["start"] - current["end"]
        cur_len = current["end"] - current["start"]
        same_spk = (seg["spk"] == current["spk"])
        if same_spk and gap < 0.5 and cur_len < 5.0 and len(current["text"]) < 40:
            current["end"] = seg["end"]
            current["text"] += seg["text"]
        else:
            merged.append(current)
            current = dict(seg)
    if current:
        merged.append(current)
    # No overlaps between consecutive lines (word times can overlap slightly)
    for a, b in zip(merged, merged[1:]):
        if b["start"] < a["end"] and b["start"] > a["start"]:
            a["end"] = b["start"]

    # Map raw pyannote labels -> SPEAKER_00, SPEAKER_01 ... by first appearance
    label_map = {}
    nid = 0
    for m in merged:
        spk = m["spk"]
        if spk is not None and spk not in label_map:
            label_map[spk] = f"SPEAKER_{str(nid).zfill(2)}"
            nid += 1
    for m in merged:
        m["speaker"] = label_map.get(m["spk"], "SPEAKER_00")
    logger.info(f"merge(speaker-aware): {len(raw_segments)} raw -> {len(merged)} segments across {len(label_map)} speakers")
    return merged


def build_segments_speaker_aware(audio_path: str, raw_segments: list, alt_audio_path: str = None, words: list = None):
    """Diarize FIRST, then merge only same-speaker neighbours so 2-person
    exchanges keep 2 voices. Returns a ready segments list (speaker + gender
    assigned) or None if diarization is unavailable (caller falls back)."""
    turns = get_diarization_turns(audio_path, alt_audio_path=alt_audio_path)
    if not turns:
        return None
    merged = merge_whisper_segments_speaker_aware(raw_segments, turns, words=words)
    if not merged:
        return None
    segments = []
    for i, seg in enumerate(merged):
        segments.append({
            "id": i,
            "start": round(seg["start"], 1),
            "end": round(seg["end"], 1),
            "original": seg["text"],
            "translated": "",
            "speaker": seg.get("speaker", "SPEAKER_00"),
            "gender": "female",
            "voice": "sophea",
        })
    try:
        assign_gender_by_pitch(audio_path, segments)
    except Exception as e:
        logger.warning(f"gender-by-pitch failed (keeping defaults): {e}")
    return segments




# --- Extracted helpers for generate_audio_segments ---

def get_media_duration_safe(project: dict) -> int:
    """Get media duration in ms, returns 0 on failure."""
    try:
        file_data, _ = get_object(project["original_file_path"])
        ext = project['original_filename'].split('.')[-1] if '.' in project['original_filename'] else 'mp4'
        with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp:
            tmp.write(file_data)
            tmp_path = tmp.name
        duration_ms = int(get_media_duration(tmp_path) * 1000)
        os.unlink(tmp_path)
        return duration_ms
    except Exception as e:
        logger.warning(f"Could not get media duration: {e}")
        return 0


def separate_custom_and_tts_segments(segments: list, actor_voice_map: dict) -> tuple:
    """Separate segments into custom audio pairs and TTS-needed segments.
    Custom audio is auto-sped-up to fit segment duration."""
    import io
    from pydub import AudioSegment
    custom_pairs = []
    tts_segments = []
    for seg in segments:
        if not seg.get("translated") and not seg.get("custom_audio") and not seg.get("audio_path"):
            continue
        # 1) Explicit custom_audio (user-uploaded or recorded)
        custom_audio_path = seg.get("custom_audio") or actor_voice_map.get(seg.get("speaker", ""))
        if custom_audio_path:
            try:
                audio_data, _ = get_object(custom_audio_path)
                ext = custom_audio_path.split(".")[-1].lower() if "." in custom_audio_path else "wav"
                audio_seg = AudioSegment.from_file(io.BytesIO(audio_data), format=ext)
                # Auto-fit uploaded voice to segment duration
                seg_duration_ms = int((seg.get("end", 0) - seg.get("start", 0)) * 1000)
                if seg_duration_ms > 0:
                    audio_seg = fit_audio_to_duration(audio_seg, seg_duration_ms)
                custom_pairs.append((seg, audio_seg))
                continue
            except Exception as e:
                logger.warning(f"Custom audio load failed: {e}, falling back to TTS")

        # 2) Reuse cached per-segment audio from user's "Regenerate" click.
        # This is critical: if user picked Gemini and regenerated a segment successfully
        # (even if Gemini quota is now exhausted), we must keep using that Gemini audio
        # in the final video instead of falling back to Edge.
        cached = seg.get("audio_path")
        if cached:
            try:
                import os as _os
                cache_path = _os.path.join(str(LOCAL_STORAGE_DIR), cached) if not _os.path.isabs(cached) else cached
                if _os.path.exists(cache_path):
                    # Detect format
                    ext = cached.split(".")[-1].lower() if "." in cached else "mp3"
                    audio_seg = AudioSegment.from_file(cache_path, format=ext)
                    seg_duration_ms = int((seg.get("end", 0) - seg.get("start", 0)) * 1000)
                    if seg_duration_ms > 0:
                        audio_seg = fit_audio_to_duration(audio_seg, seg_duration_ms)
                    logger.info(f"Reusing cached Regenerate audio for seg {seg.get('id') or seg.get('start')}: {cached}")
                    custom_pairs.append((seg, audio_seg))
                    continue
            except Exception as e:
                logger.warning(f"Cached audio_path {cached} load failed: {e}, falling back to fresh TTS")

        if not seg.get("translated"):
            continue
        tts_segments.append(seg)
    return custom_pairs, tts_segments


def mix_audio_timeline(segment_audio_pairs: list, segments: list, total_duration_ms: int, has_timestamps: bool):
    """Mix audio segments into a timeline-aligned or concatenated output."""
    from pydub import AudioSegment
    if has_timestamps and total_duration_ms > 0:
        # Make sure the canvas is at least long enough to hold any clone-extended
        # tail. Otherwise overlay() at start_ms close to total_duration_ms would
        # cut the trailing Khmer audio.
        max_end_ms = total_duration_ms
        for seg, audio in segment_audio_pairs:
            start_ms = int(seg.get("start", 0) * 1000)
            max_end_ms = max(max_end_ms, start_ms + len(audio))
        combined = AudioSegment.silent(duration=max_end_ms)
        for seg, audio in segment_audio_pairs:
            start_ms = int(seg.get("start", 0) * 1000)
            # Don't trim — the segment end has already been auto-extended for
            # clone voices in the TTS path, so `audio` length is authoritative.
            combined = combined.overlay(audio, position=start_ms)
    else:
        combined = segment_audio_pairs[0][1]
        for _, audio in segment_audio_pairs[1:]:
            combined += audio
    return combined


def extract_vocals_for_transcription(audio_path: str) -> str:
    """Use Demucs AI to extract ONLY vocals from audio (remove music/sfx/noise).
    Returns path to cleaned vocals WAV file (16kHz mono for Whisper).
    Tries the Colab GPU helper first (much faster); falls back to local CPU Demucs.
    If Demucs fails, returns the original audio_path unchanged."""
    vocals_path = audio_path.replace(".wav", "_vocals.wav")

    # ── Fast path: offload to Colab GPU (same /separate helper as background) ──
    # Needs an updated Colab notebook that honours stem=vocals and stamps the
    # X-Voxidub-Stem response header. If the running Colab is the OLD version it
    # won't send that header, so we ignore its (background) output and fall back
    # to local CPU — guaranteeing no transcription-quality regression.
    _gpu_url, _gpu_secret = _resolve_colab()
    if _gpu_url:
        try:
            import requests, time as _t, concurrent.futures
            t0 = _t.time()
            logger.info(f"Demucs vocals: offloading to Colab GPU at {_gpu_url[:50]}…")

            def _call_colab_vocals():
                with open(audio_path, "rb") as fh:
                    headers = {"ngrok-skip-browser-warning": "1"}
                    if _gpu_secret:
                        headers["X-Voxidub-Secret"] = _gpu_secret
                    return requests.post(
                        f"{_gpu_url}/separate",
                        params={"stem": "vocals", "sr": "16000"},
                        files={"file": (os.path.basename(audio_path), fh, "application/octet-stream")},
                        headers=headers,
                        timeout=600,
                    )

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                r = ex.submit(_call_colab_vocals).result(timeout=620)
            if r.status_code == 200 and r.content and r.headers.get("X-Voxidub-Stem") == "vocals":
                with open(vocals_path, "wb") as f:
                    f.write(r.content)
                if os.path.exists(vocals_path) and os.path.getsize(vocals_path) > 1000:
                    gpu_secs = r.headers.get("X-Voxidub-Seconds", "?")
                    logger.info(f"Demucs vocals (Colab GPU): {len(r.content)/1024:.0f} KB in {_t.time()-t0:.1f}s wall, {gpu_secs}s GPU")
                    return vocals_path
            logger.warning("Colab GPU vocals unavailable (old notebook or bad response) — falling back to local CPU Demucs")
        except Exception as e:
            logger.warning(f"Colab GPU vocals unreachable ({e}) — falling back to local CPU Demucs")

    # Per-user GPU mode: don't run Demucs on the server CPU. The caller catches
    # this and transcribes the raw audio instead — no server CPU is used.
    if _gpu_required():
        raise GpuOfflineError("Your Colab GPU is offline (vocal cleanup). Reopen your Colab notebook and try again.")

    # ── Fallback: local CPU Demucs ──
    try:
        import torch
        import soundfile as sf
        import numpy as np
        from demucs.pretrained import get_model
        from demucs.apply import apply_model

        logger.info("Demucs: extracting clean vocals for transcription...")

        wav_np, sr = sf.read(audio_path)
        if wav_np.ndim == 1:
            wav = torch.from_numpy(wav_np).float().unsqueeze(0)
        else:
            wav = torch.from_numpy(wav_np.T).float()

        model = get_model('htdemucs')
        model.eval()
        model.cpu()

        # Resample to model's sample rate if needed
        if sr != model.samplerate:
            from scipy.signal import resample
            num_samples = int(wav.shape[-1] * model.samplerate / sr)
            wav_np2 = wav.numpy()
            resampled = np.array([resample(ch, num_samples) for ch in wav_np2])
            wav = torch.from_numpy(resampled).float()
            sr = model.samplerate

        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)

        # Process in 30s chunks to save memory
        CHUNK_SEC = 30
        chunk_samples = CHUNK_SEC * sr
        total_samples = wav.shape[-1]
        num_chunks = max(1, (total_samples + chunk_samples - 1) // chunk_samples)
        logger.info(f"Demucs vocals: {total_samples/sr:.0f}s audio, {num_chunks} chunks")

        all_vocals = []
        for ci in range(num_chunks):
            start = ci * chunk_samples
            end = min(start + chunk_samples, total_samples)
            chunk = wav[:, start:end]

            ref = chunk.mean(0)
            mean_val = ref.mean()
            std_val = ref.std()
            chunk_norm = (chunk - mean_val) / (std_val + 1e-8)

            with torch.no_grad():
                sources = apply_model(model, chunk_norm.unsqueeze(0), device='cpu')

            vocals_idx = model.sources.index('vocals')
            vocals = sources[0, vocals_idx]
            vocals = vocals * (std_val + 1e-8) + mean_val
            all_vocals.append(vocals)

            del sources, chunk, chunk_norm, vocals
            logger.info(f"Demucs vocals chunk {ci+1}/{num_chunks} done")

        final_vocals = torch.cat(all_vocals, dim=-1)

        # Save as 16kHz mono WAV (Whisper format)
        vocals_path = audio_path.replace(".wav", "_vocals.wav")
        temp_stereo = audio_path.replace(".wav", "_voc_stereo.wav")
        sf.write(temp_stereo, final_vocals.numpy().T, sr)

        cmd = ["ffmpeg", "-y", "-i", temp_stereo, "-ar", "16000", "-ac", "1", vocals_path]
        subprocess.run(cmd, capture_output=True, text=True, timeout=60)

        # Cleanup
        try:
            os.unlink(temp_stereo)
        except Exception:
            pass
        del model, wav, final_vocals, all_vocals
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        import gc; gc.collect()

        if os.path.exists(vocals_path) and os.path.getsize(vocals_path) > 1000:
            logger.info(f"Demucs vocals extraction successful: {vocals_path}")
            return vocals_path

    except Exception as e:
        logger.warning(f"Demucs vocal extraction failed, using raw audio: {e}")

    return audio_path



def extract_background_audio(video_path: str, project_id: str = None) -> bytes:
    """Extract audio from video, use Demucs AI (Python API) to remove human voice, keep only background music/sfx.
    Processes in 30-second chunks for progress tracking and lower memory usage."""

    # Fast path: offload to Colab GPU if configured (8× faster). Falls back to
    # local CPU Demucs on any error. Runs in a thread so the sync `requests`
    # call does not block the FastAPI event loop (which would prevent /queue-
    # status polling and cause the backend to look hung).
    _gpu_url, _gpu_secret = _resolve_colab()
    if _gpu_url:
        try:
            import requests, time as _t, concurrent.futures
            t0 = _t.time()
            logger.info(f"Demucs: offloading to Colab GPU at {_gpu_url[:50]}…")
            if project_id and project_id in queue_status:
                queue_status[project_id].update({"step": "removing_vocals", "progress": 0, "total": 1, "demucs_device": "colab_gpu"})

            def _call_colab():
                with open(video_path, "rb") as fh:
                    headers = {"X-Voxidub-Secret": _gpu_secret, "ngrok-skip-browser-warning": "1"} if _gpu_secret else {"ngrok-skip-browser-warning": "1"}
                    return requests.post(
                        f"{_gpu_url}/separate",
                        files={"file": (os.path.basename(video_path), fh, "application/octet-stream")},
                        headers=headers,
                        timeout=600,
                    )

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                r = ex.submit(_call_colab).result(timeout=620)
            if r.status_code == 200 and r.content:
                if project_id and project_id in queue_status:
                    queue_status[project_id].update({"progress": 1, "total": 1})
                gpu_secs = r.headers.get("X-Voxidub-Seconds", "?")
                logger.info(f"Demucs (Colab GPU): {len(r.content)/1024:.0f} KB in {_t.time()-t0:.1f}s wall, {gpu_secs}s GPU")
                return r.content
            logger.warning(f"Colab GPU /separate returned {r.status_code} — falling back to local CPU")
        except Exception as e:
            logger.warning(f"Colab GPU unreachable ({e}) — falling back to local CPU Demucs")

    # Per-user GPU mode: never run background-separation Demucs on the server CPU.
    if _gpu_required():
        raise GpuOfflineError("Your Colab GPU is offline (background music separation). Reopen your Colab notebook and try again.")

    CHUNK_SECONDS = 30  # Process 30 seconds at a time
    
    # Step 1: Extract audio from video as WAV (44100Hz stereo for Demucs)
    full_audio = video_path + ".full_audio.wav"
    cmd1 = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
        full_audio
    ]
    r1 = subprocess.run(cmd1, capture_output=True, text=True)
    if r1.returncode != 0:
        logger.warning(f"Failed to extract audio: {r1.stderr[:200]}")
        return None

    # Step 2: Use Demucs AI Python API for vocal separation (chunked)
    try:
        import torch
        import soundfile as sf
        import numpy as np
        from demucs.pretrained import get_model
        from demucs.apply import apply_model

        logger.info("Running Demucs AI vocal separation (chunked)...")
        
        # Load audio
        wav_np, sr = sf.read(full_audio)
        if wav_np.ndim == 1:
            wav = torch.from_numpy(wav_np).float().unsqueeze(0)
        else:
            wav = torch.from_numpy(wav_np.T).float()
        
        # Load model
        model = get_model('htdemucs')
        model.eval()
        model.cpu()
        
        # Resample if needed
        if sr != model.samplerate:
            from scipy.signal import resample
            num_samples = int(wav.shape[-1] * model.samplerate / sr)
            wav_np2 = wav.numpy()
            resampled = np.array([resample(ch, num_samples) for ch in wav_np2])
            wav = torch.from_numpy(resampled).float()
            sr = model.samplerate
        
        # Ensure stereo
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        
        # Split into chunks
        chunk_samples = CHUNK_SECONDS * sr
        total_samples = wav.shape[-1]
        num_chunks = max(1, (total_samples + chunk_samples - 1) // chunk_samples)
        total_duration = total_samples / sr
        
        logger.info(f"Demucs: {total_duration:.0f}s audio → {num_chunks} chunks of {CHUNK_SECONDS}s")
        
        # Update progress
        if project_id and project_id in queue_status:
            queue_status[project_id].update({
                "step": "removing_vocals",
                "progress": 0,
                "total": num_chunks,
                "demucs_chunks": num_chunks,
                "demucs_duration": round(total_duration, 1)
            })
        
        all_no_vocals = []
        
        for chunk_idx in range(num_chunks):
            start = chunk_idx * chunk_samples
            end = min(start + chunk_samples, total_samples)
            chunk = wav[:, start:end]
            
            # Normalize chunk
            ref = chunk.mean(0)
            mean_val = ref.mean()
            std_val = ref.std()
            chunk_norm = (chunk - mean_val) / (std_val + 1e-8)
            
            # Run separation on chunk
            with torch.no_grad():
                sources = apply_model(model, chunk_norm.unsqueeze(0), device='cpu')
            
            # Sum all non-vocal sources
            vocals_idx = model.sources.index('vocals')
            no_vocals = torch.zeros_like(sources[0, 0])
            for i, name in enumerate(model.sources):
                if name != 'vocals':
                    no_vocals += sources[0, i]
            
            # Denormalize
            no_vocals = no_vocals * (std_val + 1e-8) + mean_val
            all_no_vocals.append(no_vocals)
            
            # Update progress
            if project_id and project_id in queue_status:
                queue_status[project_id].update({
                    "progress": chunk_idx + 1,
                    "total": num_chunks,
                })
            
            logger.info(f"Demucs chunk {chunk_idx + 1}/{num_chunks} done")
            
            # Free chunk memory
            del sources, chunk, chunk_norm, no_vocals
        
        # Concatenate all chunks
        final_no_vocals = torch.cat(all_no_vocals, dim=-1)
        
        # Save to temp file as stereo
        temp_stereo = video_path + ".bg_stereo.wav"
        sf.write(temp_stereo, final_no_vocals.numpy().T, sr)
        
        # Update progress - mixing step
        if project_id and project_id in queue_status:
            queue_status[project_id].update({"step": "mixing_audio"})
        
        # Convert to mono 24000Hz for mixing with TTS
        bg_audio = video_path + ".bg_audio.wav"
        cmd3 = ["ffmpeg", "-y", "-i", temp_stereo, "-ar", "24000", "-ac", "1", bg_audio]
        subprocess.run(cmd3, capture_output=True, text=True)
        
        with open(bg_audio, "rb") as f:
            data = f.read()
        
        # Cleanup
        for p in [full_audio, temp_stereo, bg_audio]:
            try: os.unlink(p)
            except Exception: pass
        
        # Free memory
        del model, wav, final_no_vocals, all_no_vocals
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        import gc; gc.collect()
        
        logger.info("Demucs vocal separation successful!")
        return data
        
    except Exception as e:
        logger.warning(f"Demucs AI failed: {e}")
        try: os.unlink(full_audio)
        except Exception: pass
    
    # Fallback: return full audio (with voice) if Demucs fails
    logger.warning("Demucs failed, falling back to full audio")
    fallback = video_path + ".bg_fallback.wav"
    cmd_fb = ["ffmpeg", "-y", "-i", video_path, "-vn", "-ar", "24000", "-ac", "1", fallback]
    subprocess.run(cmd_fb, capture_output=True, text=True)
    try:
        with open(fallback, "rb") as f:
            data = f.read()
        os.unlink(fallback)
        return data
    except Exception:
        return None


def extract_effort_sounds(video_path: str, bg_bytes: bytes, segments: list, total_ms: int):
    """Keep the ORIGINAL actors' non-verbal sounds (grunts, gasps, breaths, short
    shouts during fights) that fall BETWEEN dubbed lines. vocals ≈ original −
    Demucs background; inside every dubbed line the track is muted, and in the
    gaps only SHORT bursts (≤ 1.2 s) survive so untranslated speech never leaks."""
    from pydub import AudioSegment as _AS
    from pydub.silence import detect_nonsilent
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-vn", "-ac", "1", "-ar", "24000", tmp],
                           capture_output=True, timeout=300)
        if r.returncode != 0:
            return None
        orig = _AS.from_file(tmp).set_channels(1).set_frame_rate(24000)
        bg = _AS.from_file(io.BytesIO(bg_bytes)).set_channels(1).set_frame_rate(24000)
        n = min(len(orig), len(bg))
        if n < 1000:
            return None
        vocals = orig[:n].overlay(bg[:n].invert_phase())
        out = _AS.silent(duration=max(total_ms, n), frame_rate=24000)
        # speech windows of the dubbed lines (+ padding) stay silent
        wins = sorted((max(0, int((float(sg.get("start", 0) or 0) - 0.25) * 1000)),
                       int((float(sg.get("end", 0) or 0) + 0.25) * 1000)) for sg in segments
                      if (sg.get("end", 0) or 0) > (sg.get("start", 0) or 0))
        gaps, cur = [], 0
        for a, b in wins:
            if a > cur:
                gaps.append((cur, a))
            cur = max(cur, b)
        if cur < n:
            gaps.append((cur, n))
        thresh = max(-50.0, (vocals.dBFS if vocals.dBFS != float("-inf") else -60) - 6)
        kept = 0
        for a, b in gaps:
            if b - a < 150:
                continue
            chunk = vocals[a:b]
            for s_ms, e_ms in detect_nonsilent(chunk, min_silence_len=120, silence_thresh=thresh, seek_step=10):
                if 60 <= e_ms - s_ms <= 1200:
                    piece = chunk[max(0, s_ms - 40):e_ms + 60].fade_in(30).fade_out(60)
                    out = out.overlay(piece - 3, position=a + max(0, s_ms - 40))
                    kept += 1
        logger.info(f"Effort sounds: kept {kept} short original vocal bursts between lines")
        return out if kept else None
    except Exception as e:
        logger.warning(f"Effort sounds skipped: {e}")
        return None
    finally:
        try:
            os.unlink(tmp)
        except Exception:
            pass


def mix_with_background(dubbed_audio: 'AudioSegment', bg_audio_bytes: bytes, bg_volume: int = -12,
                        duck_segments=None, duck_db: int = -12, duck_fade_ms: int = 120) -> 'AudioSegment':
    """Mix dubbed TTS audio with background audio (original music/sfx).

    bg_volume: how much to reduce background volume in dB (negative = quieter).
    duck_segments: optional list of (start_sec, end_sec) tuples where voice is speaking.
        When provided, bg music is lowered by an additional `duck_db` during those windows
        with a small fade in/out so voice "pops" over the music (cinema-style ducking).
    """
    import io
    from pydub import AudioSegment as AS
    try:
        bg = AS.from_file(io.BytesIO(bg_audio_bytes), format="wav")
        # Lower background volume globally so it never overpowers TTS voices
        bg = bg + bg_volume
        # Match length
        if len(bg) > len(dubbed_audio):
            bg = bg[:len(dubbed_audio)]
        elif len(bg) < len(dubbed_audio):
            bg = bg + AS.silent(duration=len(dubbed_audio) - len(bg))

        # Apply voice-ducking: lower bg music further during speech windows
        if duck_segments:
            total_ms = len(bg)
            for start_sec, end_sec in duck_segments:
                s_ms = max(0, int(start_sec * 1000) - duck_fade_ms)
                e_ms = min(total_ms, int(end_sec * 1000) + duck_fade_ms)
                if e_ms <= s_ms:
                    continue
                # Segment of bg that overlaps the speech
                pre = bg[:s_ms]
                window = bg[s_ms:e_ms] + duck_db
                post = bg[e_ms:]
                # Small crossfade at boundaries so ducking isn't a hard click
                fade = min(duck_fade_ms, len(window) // 4) if len(window) > 50 else 0
                if fade > 0:
                    window = window.fade_in(fade).fade_out(fade)
                bg = pre + window + post

        # Mix
        return dubbed_audio.overlay(bg)
    except Exception as e:
        logger.warning(f"Failed to mix background audio: {e}")
        return dubbed_audio


# ======================================================================
# Voice filters / characters — ffmpeg-afilter chains applied per segment.
# Applied AFTER TTS synthesis, BEFORE fit_audio_to_duration.
# ======================================================================
#
# Keep ids in sync with SegmentPropertiesPanel.jsx EFFECTS array.
#
# Each entry: id → ffmpeg -af "…" chain.
#   - "asetrate" trick is used for pitch-shift characters (baby/teen/elder/giant).
#   - Character effects also need to restore sample rate after asetrate so duration
#     stays (mostly) preserved: chain asetrate=SR*X,aresample=SR,atempo=1/X.
_VOICE_EFFECTS = {
    # Filters (change tone without pitch change)
    "telephone": "highpass=f=300,lowpass=f=3400,acompressor=threshold=-20dB:ratio=4",
    "radio":     "highpass=f=200,lowpass=f=4000,acompressor=threshold=-18dB:ratio=6,vibrato=f=3:d=0.3",
    "underwater":"lowpass=f=800,volume=1.4",
    "mic_echo":  "aecho=0.7:0.7:60|120:0.4|0.25",
    "reverb":    "aecho=0.8:0.9:400|800|1600:0.6|0.3|0.15",
    "robot":     "asetrate=24000*1.02,aresample=24000,atempo=0.98,tremolo=f=8:d=0.9,vibrato=f=5:d=0.3",
    "ghost":     "aecho=0.5:0.7:500|1000:0.5|0.3,chorus=0.5:0.9:50|60|65:0.4|0.32|0.3:0.25|0.4|0.3:2|2.3|1.3",
    # Studio mastering chain — professional voice polish (EQ + compression + presence)
    # Uses: rumble cutoff, hiss cutoff, mud cut, presence boost, gentle compression, safety limiter
    "studio":    "highpass=f=80,lowpass=f=12000,equalizer=f=200:t=q:w=1:g=-2,equalizer=f=3500:t=q:w=1:g=3,acompressor=threshold=-18dB:ratio=3:attack=5:release=100,alimiter=limit=0.95",

    # Characters (pitch-shift while preserving rough duration via atempo)
    "baby":      "asetrate=24000*1.35,aresample=24000,atempo=1/1.35",
    "teenager":  "asetrate=24000*1.12,aresample=24000,atempo=1/1.12",
    "elder":     "asetrate=24000*0.9,aresample=24000,atempo=1/0.9,vibrato=f=4:d=0.2",
    "giant":     "asetrate=24000*0.75,aresample=24000,atempo=1/0.75,acompressor=threshold=-15dB:ratio=5",
}


# Target loudness (dBFS) used when normalizing Gemini output so it matches Edge TTS.
# Edge TTS typically outputs around -22 to -20 dBFS. Gemini tends to be +4 to +8 dB louder.
TTS_TARGET_DBFS = -20.0


def normalize_tts_loudness(audio_seg: 'AudioSegment', target_dbfs: float = TTS_TARGET_DBFS) -> 'AudioSegment':
    """Bring TTS clip to a consistent loudness level.

    Prevents Gemini voices from blasting the viewer while Edge voices sound normal.
    Only adjusts if the clip differs from target by more than 0.5 dB, and caps the
    amount of change to ±12 dB so we never over-amplify near-silent clips.
    """
    try:
        if not audio_seg or len(audio_seg) < 100:
            return audio_seg
        cur = audio_seg.dBFS
        if cur == float("-inf"):
            return audio_seg
        delta = target_dbfs - cur
        if abs(delta) < 0.5:
            return audio_seg
        if delta > 12:
            delta = 12
        if delta < -12:
            delta = -12
        return audio_seg + delta
    except Exception:
        return audio_seg


def apply_voice_effect(audio_seg: 'AudioSegment', effect_id: str) -> 'AudioSegment':
    from pydub import AudioSegment as AS
    if not effect_id or effect_id == "original":
        return audio_seg
    chain = _VOICE_EFFECTS.get(effect_id)
    if not chain:
        return audio_seg
    # Normalize the asetrate base sample rate to match input
    sr = audio_seg.frame_rate or 24000
    chain = chain.replace("24000", str(sr))
    try:
        import tempfile as _t
        in_f = _t.NamedTemporaryFile(suffix=".wav", delete=False)
        out_f = _t.NamedTemporaryFile(suffix=".wav", delete=False)
        in_f.close(); out_f.close()
        audio_seg.export(in_f.name, format="wav")
        cmd = ["ffmpeg", "-y", "-i", in_f.name, "-af", chain, "-ar", str(sr), "-ac", "1", out_f.name]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            logger.warning(f"voice-effect {effect_id} ffmpeg failed: {proc.stderr[:200]}")
            os.unlink(in_f.name); os.unlink(out_f.name)
            return audio_seg
        out = AS.from_file(out_f.name, format="wav")
        os.unlink(in_f.name); os.unlink(out_f.name)
        return out
    except Exception as e:
        logger.warning(f"apply_voice_effect({effect_id}) failed: {e}")
        return audio_seg


def fit_audio_to_duration(audio, target_duration_ms: int):
    """DEPRECATED behavior — kept as alias of trim_to_duration after the user
    requested that the app stop auto-compressing speech to fit the slot.
    Canvas speed is now the single source of truth (see apply_canvas_speed)."""
    return trim_to_duration(audio, target_duration_ms)


def trim_to_duration(audio, target_duration_ms: int):
    """Hard-trim audio if it overflows its timeline slot.
    We never auto-compress — the user's canvas speed slider is authoritative."""
    if target_duration_ms <= 0 or len(audio) <= target_duration_ms:
        return audio
    return audio[:target_duration_ms]


def smart_fit_audio(audio, target_duration_ms: int, max_speedup: float = 1.8):
    """Intelligently speed up audio to fit within segment duration.
    
    Used for clone voices (KiriTTS) where natural speech is often slower
    than the original speaker. Instead of hard-trimming (which cuts words),
    this speeds up the audio using ffmpeg atempo to fit within the time slot.
    
    - If audio fits: return as-is
    - If audio is up to max_speedup too long: speed it up to fit
    - If audio is way too long: speed up to max then trim remainder
    """
    if target_duration_ms <= 0 or len(audio) <= target_duration_ms:
        return audio
    
    audio_ms = len(audio)
    ratio = audio_ms / target_duration_ms
    
    if ratio <= 1.0:
        return audio
    
    speed = min(ratio, max_speedup)
    
    try:
        from pydub import AudioSegment as _AS
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_in:
            audio.export(tmp_in.name, format="wav")
            in_path = tmp_in.name
        out_path = in_path.replace(".wav", "_sfit.wav")
        
        atempo_filters = []
        remaining = speed
        while remaining > 2.0:
            atempo_filters.append("atempo=2.0")
            remaining /= 2.0
        atempo_filters.append(f"atempo={remaining:.4f}")
        af = ",".join(atempo_filters)
        
        cmd = ["ffmpeg", "-y", "-i", in_path, "-af", af, "-ac", "1", "-ar", "24000", out_path]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode == 0 and os.path.exists(out_path):
            out = _AS.from_file(out_path)
            os.unlink(out_path)
            os.unlink(in_path)
            if len(out) > target_duration_ms:
                out = out[:target_duration_ms]
            logger.info(f"smart_fit_audio: {audio_ms}ms -> {len(out)}ms (speed {speed:.2f}x, target {target_duration_ms}ms)")
            return out
        for p in (in_path, out_path):
            if os.path.exists(p):
                os.unlink(p)
    except Exception as e:
        logger.warning(f"smart_fit_audio failed, falling back to trim: {e}")
    
    return audio[:target_duration_ms]


def apply_canvas_speed(audio, user_speed):
    """Apply the user's per-segment canvas speed slider via ffmpeg atempo.
    Called AFTER TTS synthesis for providers that don't accept a rate param
    natively (Kiri clone, Kiri standard voices). Range 0.5 – 2.0 is safe."""
    try:
        sp = float(user_speed)
    except (TypeError, ValueError):
        return audio
    if abs(sp - 1.0) < 0.01:
        return audio
    sp = max(0.5, min(2.0, sp))
    try:
        from pydub import AudioSegment
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_in:
            audio.export(tmp_in.name, format="wav")
            in_path = tmp_in.name
        out_path = in_path.replace(".wav", "_cs.wav")
        cmd = ["ffmpeg", "-y", "-i", in_path, "-af", f"atempo={sp:.4f}", "-ac", "1", "-ar", "24000", out_path]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode == 0 and os.path.exists(out_path):
            out = AudioSegment.from_file(out_path)
            os.unlink(out_path)
            os.unlink(in_path)
            return out
        if os.path.exists(in_path):
            os.unlink(in_path)
        if os.path.exists(out_path):
            os.unlink(out_path)
    except Exception as e:
        logger.warning(f"apply_canvas_speed failed, returning original: {e}")
    return audio


# --- Constants ---
TTS_BATCH_SIZE = 5
TRANSLATE_CHUNK_SIZE = 50
POLL_INTERVAL_S = 1.5
REQUEST_TIMEOUT_MS = 300000
AUTO_PROCESS_TIMEOUT_MS = 600000


# FastAPI app
app = FastAPI()
api_router = APIRouter(prefix="/api")


@app.get("/health")
async def health_check():
    """Health check endpoint for deployment."""
    return {"status": "ok"}


def strip_oid(doc):
    """Remove MongoDB _id from document before returning as JSON."""
    if doc and isinstance(doc, dict):
        doc.pop("_id", None)
    return doc

# Models
class User(BaseModel):
    model_config = ConfigDict(extra="ignore")
    user_id: str
    email: str
    name: str
    picture: Optional[str] = None
    password_hash: Optional[str] = None
    auth_provider: Optional[str] = None
    created_at: str

class ProjectCreate(BaseModel):
    title: str

class ProjectUpdate(BaseModel):
    title: Optional[str] = None
    original_text: Optional[str] = None
    voice: Optional[str] = None
    female_voice: Optional[str] = None
    male_voice: Optional[str] = None
    segments: Optional[List[dict]] = None
    actors: Optional[List[dict]] = None
    num_speakers: Optional[int] = Field(default=None, ge=0, le=20)  # 0 = auto-detect
    keep_efforts: Optional[bool] = None  # keep original grunts/breaths between lines (default on)

class TranslateRequest(BaseModel):
    chinese_text: str
    target_language: str = "km"

LANGUAGE_NAMES = {
    "zh": "Chinese", "th": "Thai", "vi": "Vietnamese", "ko": "Korean",
    "ja": "Japanese", "en": "English", "km": "Khmer", "lo": "Lao",
    "my": "Burmese", "id": "Indonesian", "ms": "Malay", "fr": "French",
    "de": "German", "es": "Spanish", "pt": "Portuguese", "ru": "Russian",
    "ar": "Arabic", "hi": "Hindi", "tl": "Tagalog", "it": "Italian",
}

# Edge TTS voices per output language: {lang_code: {male: [voices], female: [voices]}}
EDGE_TTS_VOICES = {
    "km": {"male": [{"id": "dara", "name": "Piseth (Male)", "voice": "km-KH-PisethNeural"},
                     {"id": "mms_khmer", "name": "Meta AI (Male)", "voice": "mms-tts-khm", "provider": "mms"}],
            "female": [{"id": "sophea", "name": "Sreymom (Female)", "voice": "km-KH-SreymomNeural"},
                       {"id": "mms_khmer_f", "name": "Meta AI (Female)", "voice": "mms-tts-khm-f", "provider": "mms"}]},
    "th": {"male": [{"id": "th_m1", "name": "Niwat (Male)", "voice": "th-TH-NiwatNeural"}],
            "female": [{"id": "th_f1", "name": "Premwadee (Female)", "voice": "th-TH-PremwadeeNeural"}]},
    "vi": {"male": [{"id": "vi_m1", "name": "NamMinh (Male)", "voice": "vi-VN-NamMinhNeural"}],
            "female": [{"id": "vi_f1", "name": "HoaiMy (Female)", "voice": "vi-VN-HoaiMyNeural"}]},
    "ko": {"male": [{"id": "ko_m1", "name": "InJoon (Male)", "voice": "ko-KR-InJoonNeural"}],
            "female": [{"id": "ko_f1", "name": "SunHi (Female)", "voice": "ko-KR-SunHiNeural"}]},
    "ja": {"male": [{"id": "ja_m1", "name": "Keita (Male)", "voice": "ja-JP-KeitaNeural"}],
            "female": [{"id": "ja_f1", "name": "Nanami (Female)", "voice": "ja-JP-NanamiNeural"}]},
    "en": {"male": [{"id": "en_m1", "name": "Guy (Male)", "voice": "en-US-GuyNeural"}],
            "female": [{"id": "en_f1", "name": "Jenny (Female)", "voice": "en-US-JennyNeural"}]},
    "zh": {"male": [{"id": "zh_m1", "name": "YunXi (Male)", "voice": "zh-CN-YunxiNeural"}],
            "female": [{"id": "zh_f1", "name": "XiaoXiao (Female)", "voice": "zh-CN-XiaoxiaoNeural"}]},
    "id": {"male": [{"id": "id_m1", "name": "Ardi (Male)", "voice": "id-ID-ArdiNeural"}],
            "female": [{"id": "id_f1", "name": "Gadis (Female)", "voice": "id-ID-GadisNeural"}]},
    "hi": {"male": [{"id": "hi_m1", "name": "Madhur (Male)", "voice": "hi-IN-MadhurNeural"}],
            "female": [{"id": "hi_f1", "name": "Swara (Female)", "voice": "hi-IN-SwaraNeural"}]},
    "es": {"male": [{"id": "es_m1", "name": "Alvaro (Male)", "voice": "es-ES-AlvaroNeural"}],
            "female": [{"id": "es_f1", "name": "Elvira (Female)", "voice": "es-ES-ElviraNeural"}]},
    "fr": {"male": [{"id": "fr_m1", "name": "Henri (Male)", "voice": "fr-FR-HenriNeural"}],
            "female": [{"id": "fr_f1", "name": "Denise (Female)", "voice": "fr-FR-DeniseNeural"}]},
    "tl": {"male": [{"id": "tl_m1", "name": "Angelo (Male)", "voice": "fil-PH-AngeloNeural"}],
            "female": [{"id": "tl_f1", "name": "Blessica (Female)", "voice": "fil-PH-BlessicaNeural"}]},
    "de": {"male": [{"id": "de_m1", "name": "Conrad (Male)", "voice": "de-DE-ConradNeural"}],
            "female": [{"id": "de_f1", "name": "Katja (Female)", "voice": "de-DE-KatjaNeural"}]},
    "pt": {"male": [{"id": "pt_m1", "name": "Duarte (Male)", "voice": "pt-BR-AntonioNeural"}],
            "female": [{"id": "pt_f1", "name": "Francisca (Female)", "voice": "pt-BR-FranciscaNeural"}]},
    "ru": {"male": [{"id": "ru_m1", "name": "Dmitry (Male)", "voice": "ru-RU-DmitryNeural"}],
            "female": [{"id": "ru_f1", "name": "Svetlana (Female)", "voice": "ru-RU-SvetlanaNeural"}]},
    "ar": {"male": [{"id": "ar_m1", "name": "Hamed (Male)", "voice": "ar-SA-HamedNeural"}],
            "female": [{"id": "ar_f1", "name": "Zariyah (Female)", "voice": "ar-SA-ZariyahNeural"}]},
    "it": {"male": [{"id": "it_m1", "name": "Diego (Male)", "voice": "it-IT-DiegoNeural"}],
            "female": [{"id": "it_f1", "name": "Elsa (Female)", "voice": "it-IT-ElsaNeural"}]},
    "ms": {"male": [{"id": "ms_m1", "name": "Osman (Male)", "voice": "ms-MY-OsmanNeural"}],
            "female": [{"id": "ms_f1", "name": "Yasmin (Female)", "voice": "ms-MY-YasminNeural"}]},
    "lo": {"male": [{"id": "lo_m1", "name": "Chanthavong (Male)", "voice": "lo-LA-ChanthavongNeural"}],
            "female": [{"id": "lo_f1", "name": "Keomany (Female)", "voice": "lo-LA-KeomanyNeural"}]},
    "my": {"male": [{"id": "my_m1", "name": "Thiha (Male)", "voice": "my-MM-ThihaNeural"}],
            "female": [{"id": "my_f1", "name": "Nilar (Female)", "voice": "my-MM-NilarNeural"}]},
}

def get_edge_voice(lang_code, gender, voice_id=None):
    """Get the Edge TTS voice name for a language and gender."""
    # If voice_id looks like a full Edge TTS voice name (e.g. en-US-GuyNeural), return it directly
    if voice_id and "-" in voice_id and "Neural" in voice_id:
        return voice_id
    lang_voices = EDGE_TTS_VOICES.get(lang_code, EDGE_TTS_VOICES["km"])
    voices = lang_voices.get(gender, lang_voices.get("female", []))
    if voice_id and not voice_id.startswith("mms_"):
        for v in voices:
            if v["id"] == voice_id:
                return v["voice"]
    # Return first non-MMS/KLEA voice as default
    for v in voices:
        if not v.get("provider"):
            return v["voice"]
    return "km-KH-SreymomNeural"

# Build a flat lookup from voice id → Edge TTS voice name (for all hardcoded voices)
_VOICE_ID_TO_EDGE = {}
for _lc, _lv in EDGE_TTS_VOICES.items():
    for _g in ("male", "female"):
        for _v in _lv.get(_g, []):
            if not _v.get("provider"):
                _VOICE_ID_TO_EDGE[_v["id"]] = _v["voice"]

def resolve_edge_voice_name(voice_id: str) -> str:
    """Resolve any voice ID to its full Edge TTS voice name.
    Supports: short IDs (dara, sophea), full names (en-US-GuyNeural), or fallback."""
    if not voice_id:
        return "km-KH-SreymomNeural"
    # Already a full Edge TTS voice name
    if "-" in voice_id and "Neural" in voice_id:
        return voice_id
    # Lookup in hardcoded map
    if voice_id in _VOICE_ID_TO_EDGE:
        return _VOICE_ID_TO_EDGE[voice_id]
    return "km-KH-SreymomNeural"

# Cache for all Edge TTS voices
_all_edge_voices_cache = {"data": None, "expires": 0}

def is_mms_voice(voice_id):
    """Check if a voice_id is a Meta MMS voice."""
    return voice_id and (voice_id.startswith("mms_"))

def is_mms_female(voice_id):
    """Check if a voice_id is the MMS female variant."""
    return voice_id == "mms_khmer_f"

def is_klea_voice(voice_id):
    """Stub: KLEA voice support has been removed."""
    return False

# Meta MMS TTS model (lazy loaded)
_mms_model = None
_mms_tokenizer = None

def get_mms_model():
    """Lazy load the Meta MMS Khmer TTS model."""
    global _mms_model, _mms_tokenizer
    if _mms_model is None:
        from transformers import VitsModel, AutoTokenizer
        logger.info("Loading Meta MMS Khmer TTS model...")
        cache_dir = os.path.join(str(Path.home()), ".cache", "mms-tts-khm")
        try:
            _mms_model = VitsModel.from_pretrained(cache_dir)
            _mms_tokenizer = AutoTokenizer.from_pretrained(cache_dir)
        except Exception:
            _mms_model = VitsModel.from_pretrained("facebook/mms-tts-khm", cache_dir=cache_dir)
            _mms_tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-khm", cache_dir=cache_dir)
            _mms_model.save_pretrained(cache_dir)
            _mms_tokenizer.save_pretrained(cache_dir)
        _mms_model.eval()
        logger.info("Meta MMS Khmer model loaded!")
    return _mms_model, _mms_tokenizer

def generate_mms_tts(text: str, output_path: str, speed: float = 1.0, female: bool = False):
    """Generate Khmer speech using Meta MMS TTS. Speed: 0.5=slow, 1.0=normal, 2.0=fast. female=True raises pitch. Returns True on success."""
    import torch
    import numpy as np
    import scipy.io.wavfile as wavfile
    
    model, tokenizer = get_mms_model()
    inputs = tokenizer(text, return_tensors="pt")
    
    with torch.no_grad():
        output = model(**inputs).waveform
    
    audio = output.squeeze().cpu().numpy()
    sr = model.config.sampling_rate
    
    # Build ffmpeg filter chain
    filters = []
    
    # Female pitch shift: raise pitch 30%
    if female:
        filters.append(f"asetrate={sr}*1.3")
        filters.append("atempo=0.769")  # 1/1.3 to keep same duration
    
    # Speed adjustment
    if speed != 1.0 and speed > 0:
        sp = max(0.5, min(3.0, speed))
        filters.append(f"atempo={sp}")
    
    # Always resample to original sr at the end
    filters.append(f"aresample={sr}")
    
    if filters:
        temp_path = output_path + ".tmp.wav"
        wavfile.write(temp_path, rate=sr, data=audio)
        filter_str = ",".join(filters)
        cmd = ["ffmpeg", "-y", "-i", temp_path, "-af", filter_str, output_path]
        subprocess.run(cmd, capture_output=True, text=True)
        try: os.unlink(temp_path)
        except Exception: pass
    else:
        wavfile.write(output_path, rate=sr, data=audio)
    return True

# KLEA Khmer TTS has been removed.

# Auth
async def get_current_user(authorization: str = Header(None)) -> User:
    token = None
    if authorization:
        token = authorization.replace("Bearer ", "") if authorization.startswith("Bearer ") else authorization
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    session = await db.user_sessions.find_one({"session_token": token}, {"_id": 0})
    if not session:
        raise HTTPException(status_code=401, detail="Invalid session")
    expires_at = session.get("expires_at")
    if isinstance(expires_at, str):
        expires_at = datetime.fromisoformat(expires_at)
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at < datetime.now(timezone.utc):
        raise HTTPException(status_code=401, detail="Session expired")
    user = await db.users.find_one({"user_id": session["user_id"]}, {"_id": 0})
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    # Make this user's saved Colab GPU config available to deep GPU helpers
    # (Demucs/diarize) for the duration of this request's context.
    _set_user_colab(user.get("colab_gpu_url"), user.get("colab_gpu_secret"))
    return User(**user)

@api_router.get("/")
async def root():
    return {"message": "VoxiDub API"}

# Auth endpoints
@api_router.post("/auth/session")
async def create_session(session_id: str = Header(..., alias="X-Session-ID")):
    async with httpx.AsyncClient() as http:
        resp = await http.get(
            "https://demobackend.emergentagent.com/auth/v1/env/oauth/session-data",
            headers={"X-Session-ID": session_id}
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=401, detail="Invalid session ID")
        data = resp.json()
    existing = await db.users.find_one({"email": data["email"]}, {"_id": 0})
    if existing:
        user_id = existing["user_id"]
        await db.users.update_one({"user_id": user_id}, {"$set": {"name": data["name"], "picture": data.get("picture")}})
    else:
        user_id = f"user_{uuid.uuid4().hex[:12]}"
        await db.users.insert_one({
            "user_id": user_id, "email": data["email"], "name": data["name"],
            "picture": data.get("picture"), "created_at": datetime.now(timezone.utc).isoformat()
        })
    session_token = data.get("session_token") or f"sess_{uuid.uuid4().hex}"
    await db.user_sessions.insert_one({
        "user_id": user_id, "session_token": session_token,
        "expires_at": (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(),
        "created_at": datetime.now(timezone.utc).isoformat()
    })
    user = await db.users.find_one({"user_id": user_id}, {"_id": 0})
    return {"user": user, "session_token": session_token}

@api_router.get("/auth/me")
async def get_me(authorization: str = Header(None)):
    user = await get_current_user(authorization)
    data = user.model_dump()
    data.pop("password_hash", None)
    return data

@api_router.post("/auth/logout")
async def logout(authorization: str = Header(None)):
    token = None
    if authorization:
        token = authorization.replace("Bearer ", "") if authorization.startswith("Bearer ") else authorization
    if token:
        await db.user_sessions.delete_one({"session_token": token})
    return {"success": True}


# --- Email/Password Auth ---
import bcrypt

@api_router.post("/auth/register")
async def register_email(request: Request):
    body = await request.json()
    email = body.get("email", "").strip().lower()
    password = body.get("password", "")
    name = body.get("name", "").strip()
    if not email or not password or not name:
        raise HTTPException(status_code=400, detail="Name, email and password required")
    if len(password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
    existing = await db.users.find_one({"email": email}, {"_id": 0})
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")
    hashed = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    user_id = f"user_{uuid.uuid4().hex[:12]}"
    await db.users.insert_one({
        "user_id": user_id, "email": email, "name": name,
        "picture": "", "password_hash": hashed,
        "auth_provider": "email",
        "created_at": datetime.now(timezone.utc).isoformat()
    })
    session_token = f"sess_{uuid.uuid4().hex}"
    await db.user_sessions.insert_one({
        "user_id": user_id, "session_token": session_token,
        "expires_at": (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(),
        "created_at": datetime.now(timezone.utc).isoformat()
    })
    user = await db.users.find_one({"user_id": user_id}, {"_id": 0, "password_hash": 0})
    return {"user": user, "session_token": session_token}


@api_router.post("/auth/login")
async def login_email(request: Request):
    body = await request.json()
    email = body.get("email", "").strip().lower()
    password = body.get("password", "")
    if not email or not password:
        raise HTTPException(status_code=400, detail="Email and password required")
    user_doc = await db.users.find_one({"email": email}, {"_id": 0})
    if not user_doc or not user_doc.get("password_hash"):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    if not bcrypt.checkpw(password.encode("utf-8"), user_doc["password_hash"].encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    session_token = f"sess_{uuid.uuid4().hex}"
    await db.user_sessions.insert_one({
        "user_id": user_doc["user_id"], "session_token": session_token,
        "expires_at": (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(),
        "created_at": datetime.now(timezone.utc).isoformat()
    })
    user = {k: v for k, v in user_doc.items() if k != "password_hash"}
    return {"user": user, "session_token": session_token}


# ── Per-user "Bring Your Own GPU" (Colab) settings ──────────────────────────
class ColabSettings(BaseModel):
    colab_gpu_url: str = ""
    colab_gpu_secret: str = ""

def _ping_colab(url: str, secret: str):
    """Ping a Colab GPU helper's /health. Returns a status dict (never raises)."""
    url = (url or "").rstrip("/")
    if not url:
        return {"connected": False, "error": "No URL provided"}
    try:
        import requests
        headers = {"ngrok-skip-browser-warning": "1"}
        if secret:
            headers["X-Voxidub-Secret"] = secret
        r = requests.get(f"{url}/health", headers=headers, timeout=10)
        if r.status_code == 200:
            data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            return {"connected": True, "device": data.get("device"), "gpu": data.get("gpu")}
        if r.status_code in (401, 403):
            return {"connected": False, "error": "Wrong secret key (unauthorized)"}
        return {"connected": False, "error": f"Helper returned HTTP {r.status_code}"}
    except Exception as e:
        return {"connected": False, "error": f"Could not reach URL ({type(e).__name__})"}

@api_router.get("/user/colab-settings")
async def get_colab_settings(authorization: str = Header(None)):
    user = await get_current_user(authorization)
    doc = await db.users.find_one({"user_id": user.user_id}, {"_id": 0, "colab_gpu_url": 1, "colab_gpu_secret": 1})
    secret = (doc or {}).get("colab_gpu_secret") or ""
    return {
        "colab_gpu_url": (doc or {}).get("colab_gpu_url") or "",
        "has_secret": bool(secret),
        "server_default_configured": bool(COLAB_GPU_URL),
    }

@api_router.post("/user/colab-settings")
async def save_colab_settings(settings: ColabSettings, authorization: str = Header(None)):
    user = await get_current_user(authorization)
    url = (settings.colab_gpu_url or "").strip().rstrip("/")
    secret = (settings.colab_gpu_secret or "").strip()
    update = {"colab_gpu_url": url, "updated_at": datetime.now(timezone.utc).isoformat()}
    # Only overwrite the stored secret when a non-empty one is sent, so the user
    # can re-save just the URL without re-typing the secret each time.
    if secret:
        update["colab_gpu_secret"] = secret
    await db.users.update_one({"user_id": user.user_id}, {"$set": update})
    return {"status": "ok", "colab_gpu_url": url, "has_secret": bool(secret) or bool(
        (await db.users.find_one({"user_id": user.user_id}, {"colab_gpu_secret": 1}) or {}).get("colab_gpu_secret"))}

@api_router.post("/user/colab-settings/test")
async def test_colab_settings(settings: ColabSettings, authorization: str = Header(None)):
    """Test a Colab connection. If url/secret are omitted, tests the saved ones."""
    user = await get_current_user(authorization)
    url = (settings.colab_gpu_url or "").strip()
    secret = (settings.colab_gpu_secret or "").strip()
    if not url:
        doc = await db.users.find_one({"user_id": user.user_id}, {"_id": 0, "colab_gpu_url": 1, "colab_gpu_secret": 1}) or {}
        url = doc.get("colab_gpu_url") or ""
        secret = secret or doc.get("colab_gpu_secret") or ""
    result = await asyncio.get_event_loop().run_in_executor(None, lambda: _ping_colab(url, secret))
    return result


async def _user_colab_creds(user: "User"):
    """Return (url, secret) saved on the user doc (stripped)."""
    doc = await db.users.find_one(
        {"user_id": user.user_id}, {"_id": 0, "colab_gpu_url": 1, "colab_gpu_secret": 1}
    ) or {}
    return (doc.get("colab_gpu_url") or "").strip(), (doc.get("colab_gpu_secret") or "").strip()


@api_router.get("/user/gpu-status")
async def get_gpu_status(authorization: str = Header(None)):
    """Live readiness check used to GATE the whole app: returns whether the
    user has their OWN Colab GPU configured AND whether it is reachable right now.
    The frontend blocks the dashboard until {connected: true}."""
    user = await get_current_user(authorization)
    url, secret = await _user_colab_creds(user)
    if not url:
        return {"url_set": False, "has_secret": bool(secret), "connected": False, "error": "No GPU connected"}
    status = await asyncio.get_event_loop().run_in_executor(None, lambda: _ping_colab(url, secret))
    status["url_set"] = True
    status["has_secret"] = bool(secret)
    return status


async def _ensure_live_gpu(user: "User"):
    """Gate: a user may only create projects / upload / process when their OWN
    Colab GPU is connected AND live. Raises 403 otherwise so heavy work never
    runs on the owner's server. Returns the live status dict on success."""
    url, secret = await _user_colab_creds(user)
    if not url:
        raise HTTPException(status_code=403, detail={
            "code": "GPU_NOT_CONNECTED",
            "message": "Connect your own Colab GPU to use VoxiDub. Open 'My GPU', paste your Colab URL + secret, then Test connection.",
        })
    status = await asyncio.get_event_loop().run_in_executor(None, lambda: _ping_colab(url, secret))
    if not status.get("connected"):
        raise HTTPException(status_code=403, detail={
            "code": "GPU_OFFLINE",
            "message": status.get("error") or "Your Colab GPU is offline. Open your Colab notebook (Runtime → Run all) and try again.",
        })
    return status


@api_router.post("/admin/cleanup-now")
async def cleanup_now(authorization: str = Header(None), retention_hours: float = 6.0):
    """Trigger one disk-cleanup sweep immediately (frees media for idle projects;
    keeps segments/translations). Pass retention_hours=0 to force-clean now (testing)."""
    user = await get_current_user(authorization)
    freed = await _media_cleanup_sweep(max(0.0, retention_hours), user_id=user.user_id)
    return {"freed": freed, "retention_hours": retention_hours}


# Project CRUD
@api_router.post("/projects")
async def create_project(project: ProjectCreate, authorization: str = Header(None)):
    user = await get_current_user(authorization)
    await _ensure_live_gpu(user)  # gate: require the user's own live Colab GPU
    project_id = f"proj_{uuid.uuid4().hex[:12]}"
    now = datetime.now(timezone.utc).isoformat()
    doc = {
        "project_id": project_id, "user_id": user.user_id, "title": project.title,
        "file_type": "text", "original_file_path": None, "original_filename": None,
        "extracted_audio_path": None, "original_text": None, "translated_text": None,
        "dubbed_audio_path": None, "dubbed_video_path": None, "segments": [], "actors": [],
        "status": "created", "voice": "sophea", "female_voice": "sophea", "male_voice": "dara",
        "detected_language": None, "share_token": None,
        "created_at": now, "updated_at": now
    }
    await db.projects.insert_one(doc)
    return await db.projects.find_one({"project_id": project_id}, {"_id": 0})

@api_router.get("/projects")
async def list_projects(authorization: str = Header(None)):
    user = await get_current_user(authorization)
    return await db.projects.find({"user_id": user.user_id}, {"_id": 0}).sort("created_at", -1).to_list(100)

@api_router.get("/projects/{project_id}")
async def get_project(project_id: str, authorization: str = Header(None)):
    user = await get_current_user(authorization)
    project = await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}, {"_id": 0})
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    # 🛡️ Self-heal: if dubbed_*_path point to deleted files (disk cleanup, etc.),
    # null them out so the frontend doesn't try to stream a missing file (would
    # show a blank video player). Mark mix_dirty so user can regenerate.
    repair = {}
    for field in ("dubbed_video_path", "dubbed_audio_path", "bg_audio_path"):
        p = project.get(field)
        if p and not os.path.exists(os.path.join(str(LOCAL_STORAGE_DIR), p)):
            repair[field] = None
            project[field] = None
    if repair:
        repair["audio_mix_dirty"] = True
        project["audio_mix_dirty"] = True
        if project.get("status") == "completed":
            repair["status"] = "audio_ready"
            project["status"] = "audio_ready"
        await db.projects.update_one({"project_id": project_id}, {"$set": repair})
        logger.info(f"Self-healed stale file paths for {project_id}: {list(repair.keys())}")
    return project

@api_router.patch("/projects/{project_id}")
async def update_project(project_id: str, update: ProjectUpdate, authorization: str = Header(None)):
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    update_data = {k: v for k, v in update.model_dump().items() if v is not None}
    update_data["updated_at"] = datetime.now(timezone.utc).isoformat()
    # Only mark dirty if segments/actors ACTUALLY changed (not on every PATCH).
    # Frontend often re-PATCHes the same segments array on routine saves; we
    # don't want to invalidate a fresh audio mix unnecessarily.
    def _audio_relevant_diff(old_list, new_list):
        if old_list is None or new_list is None:
            return old_list != new_list
        if len(old_list) != len(new_list):
            return True
        # Compare only the fields that affect TTS output / mix
        relevant_keys = ("translated", "original", "speaker", "audio_path",
                          "voice_override", "style", "speed", "volume",
                          "custom_audio", "effect", "start", "end")
        for a, b in zip(old_list, new_list):
            if not isinstance(a, dict) or not isinstance(b, dict):
                if a != b: return True
                continue
            for k in relevant_keys:
                if a.get(k) != b.get(k):
                    return True
        return False
    audio_dirty_change = False
    if "segments" in update_data:
        if _audio_relevant_diff(project.get("segments"), update_data["segments"]):
            audio_dirty_change = True
    if "actors" in update_data:
        # Compare actor voice/provider fields that affect TTS routing
        old_actors = project.get("actors") or []
        new_actors = update_data["actors"] or []
        actor_keys = ("tts_provider", "voice", "kiri_voice", "kiri_clone_id",
                      "kiri_clone_jwt", "gemini_voice", "gender")
        if len(old_actors) != len(new_actors):
            audio_dirty_change = True
        else:
            for a, b in zip(old_actors, new_actors):
                if not isinstance(a, dict) or not isinstance(b, dict):
                    if a != b: audio_dirty_change = True; break
                    continue
                if any(a.get(k) != b.get(k) for k in actor_keys):
                    audio_dirty_change = True; break
    if audio_dirty_change:
        update_data["audio_mix_dirty"] = True
    await db.projects.update_one({"project_id": project_id}, {"$set": update_data})
    return await db.projects.find_one({"project_id": project_id}, {"_id": 0})

@api_router.delete("/projects/{project_id}")
async def delete_project(project_id: str, authorization: str = Header(None)):
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    # Delete stored files (original, dubbed audio/video, background, extracted)
    for key in ["original_file_path", "dubbed_audio_path", "dubbed_video_path", "bg_audio_path", "extracted_audio_path"]:
        file_path = project.get(key)
        if file_path:
            try:
                delete_object(file_path)
            except Exception:
                pass
    # Delete actor custom voices
    for actor in project.get("actors", []):
        if actor.get("custom_voice"):
            try:
                delete_object(actor["custom_voice"])
            except Exception:
                pass
    # Delete segment audio cache + custom audio
    for seg in project.get("segments", []):
        for seg_key in ("audio_path", "custom_audio"):
            seg_file = seg.get(seg_key)
            if seg_file:
                try:
                    # seg_audio files are stored directly in LOCAL_STORAGE_DIR
                    full_path = os.path.join(str(LOCAL_STORAGE_DIR), seg_file)
                    if os.path.exists(full_path):
                        os.unlink(full_path)
                    else:
                        delete_object(seg_file)
                except Exception:
                    pass
    # Delete project folder (voxidub/{project_id})
    project_dir = LOCAL_STORAGE_DIR / APP_NAME / project_id
    if project_dir.exists():
        import shutil
        try:
            shutil.rmtree(project_dir)
        except Exception:
            pass
    # Delete upload/video/audio folders under user path
    user_id = project.get("user_id", "")
    for subdir in ("uploads", "video", "audio", "downloads", "filmstrips"):
        user_proj_dir = LOCAL_STORAGE_DIR / APP_NAME / subdir / user_id / project_id
        if user_proj_dir.exists():
            import shutil
            try:
                shutil.rmtree(user_proj_dir)
            except Exception:
                pass
    # Glob-delete any remaining seg_audio files for this project
    import glob
    for f in glob.glob(str(LOCAL_STORAGE_DIR / f"seg_audio_{project_id}_*")):
        try:
            os.unlink(f)
        except Exception:
            pass
    await db.projects.delete_one({"project_id": project_id})
    logger.info(f"Project {project_id} deleted with full disk cleanup")
    return {"success": True}

@api_router.delete("/projects")
async def delete_all_projects(authorization: str = Header(None)):
    user = await get_current_user(authorization)
    projects = await db.projects.find({"user_id": user.user_id}).to_list(1000)
    deleted = 0
    for project in projects:
        pid = project.get("project_id", "")
        for key in ["original_file_path", "dubbed_audio_path", "dubbed_video_path", "bg_audio_path", "extracted_audio_path"]:
            file_path = project.get(key)
            if file_path:
                try:
                    delete_object(file_path)
                except Exception:
                    pass
        # Delete segment audio cache
        for seg in project.get("segments", []):
            for seg_key in ("audio_path", "custom_audio"):
                seg_file = seg.get(seg_key)
                if seg_file:
                    try:
                        full_path = os.path.join(str(LOCAL_STORAGE_DIR), seg_file)
                        if os.path.exists(full_path):
                            os.unlink(full_path)
                    except Exception:
                        pass
        project_dir = LOCAL_STORAGE_DIR / APP_NAME / pid
        if project_dir.exists():
            import shutil
            try:
                shutil.rmtree(project_dir)
            except Exception:
                pass
        for subdir in ("uploads", "video", "audio", "downloads", "filmstrips"):
            user_proj_dir = LOCAL_STORAGE_DIR / APP_NAME / subdir / user.user_id / pid
            if user_proj_dir.exists():
                import shutil
                try:
                    shutil.rmtree(user_proj_dir)
                except Exception:
                    pass
        import glob
        for f in glob.glob(str(LOCAL_STORAGE_DIR / f"seg_audio_{pid}_*")):
            try:
                os.unlink(f)
            except Exception:
                pass
        deleted += 1
    await db.projects.delete_many({"user_id": user.user_id})
    logger.info(f"Deleted all {deleted} projects for user {user.user_id} with full disk cleanup")
    return {"success": True, "deleted": deleted}

# Duplicate project
@api_router.post("/projects/{project_id}/duplicate")
async def duplicate_project(project_id: str, authorization: str = Header(None)):
    user = await get_current_user(authorization)
    project = await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}, {"_id": 0})
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    new_id = f"proj_{uuid.uuid4().hex[:12]}"
    now = datetime.now(timezone.utc).isoformat()
    new_doc = {**project}
    new_doc["project_id"] = new_id
    new_doc["title"] = f"{project['title']} (Copy)"
    new_doc["share_token"] = None
    new_doc["dubbed_audio_path"] = None
    new_doc["dubbed_video_path"] = None
    new_doc["status"] = "translated" if project.get("segments") and any(s.get("translated") for s in project.get("segments", [])) else "transcribed" if project.get("segments") else "created"
    new_doc["created_at"] = now
    new_doc["updated_at"] = now
    await db.projects.insert_one(new_doc)
    return await db.projects.find_one({"project_id": new_id}, {"_id": 0})

# Merge segments
class MergeRequest(BaseModel):
    segment_ids: List[int]

@api_router.post("/projects/{project_id}/merge-segments")
async def merge_segments(project_id: str, req: MergeRequest, authorization: str = Header(None)):
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    segments = project.get("segments", [])
    ids = sorted(req.segment_ids)
    if len(ids) < 2 or any(i < 0 or i >= len(segments) for i in ids):
        raise HTTPException(status_code=400, detail="Invalid segment IDs")
    # Merge: take first start, last end, concat text
    merged_seg = {
        "id": ids[0],
        "start": segments[ids[0]].get("start", 0),
        "end": segments[ids[-1]].get("end", 0),
        "original": " ".join(segments[i].get("original", "") for i in ids).strip(),
        "translated": " ".join(segments[i].get("translated", "") for i in ids).strip(),
        "speaker": segments[ids[0]].get("speaker", "SPEAKER_00"),
        "gender": segments[ids[0]].get("gender", "female"),
        "voice": segments[ids[0]].get("voice", "sophea"),
    }
    new_segments = []
    skip = set(ids)
    for i, seg in enumerate(segments):
        if i == ids[0]:
            new_segments.append(merged_seg)
        elif i not in skip:
            new_segments.append(seg)
    # Re-index
    for i, seg in enumerate(new_segments):
        seg["id"] = i
    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {"segments": new_segments, "updated_at": datetime.now(timezone.utc).isoformat()}}
    )
    return await db.projects.find_one({"project_id": project_id}, {"_id": 0})

# Split segment
class SplitRequest(BaseModel):
    segment_id: int
    split_time: Optional[float] = None  # in seconds. If None, splits at midpoint.

# ---------------- Voice Activity Detection (VAD) via ffmpeg silencedetect ----------------

def _run_silencedetect(audio_path: str, noise_db: float = -30.0, min_silence_sec: float = 0.15):
    """Run ffmpeg silencedetect and return list of (silence_start, silence_end) tuples in seconds."""
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-i", audio_path,
        "-af", f"silencedetect=noise={noise_db}dB:d={min_silence_sec}",
        "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return []
    output = proc.stderr or ""
    silences = []
    import re as _re
    # silence_start: 3.456
    starts = [float(m.group(1)) for m in _re.finditer(r"silence_start:\s*([\d.\-]+)", output)]
    ends = [float(m.group(1)) for m in _re.finditer(r"silence_end:\s*([\d.\-]+)", output)]
    # Pair up starts and ends (silence_end includes a duration on same line)
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else None
        if e is not None:
            silences.append((max(0.0, s), max(s, e)))
    return silences


def _silences_to_voice_regions(silences, total_duration):
    """Convert silence intervals to voice-active intervals (inverse)."""
    if not silences:
        return [(0.0, total_duration)] if total_duration > 0 else []
    voice = []
    prev_end = 0.0
    for s_start, s_end in sorted(silences):
        if s_start > prev_end:
            voice.append((prev_end, s_start))
        prev_end = max(prev_end, s_end)
    if prev_end < total_duration:
        voice.append((prev_end, total_duration))
    # Filter out super-short voice regions (< 80ms = likely noise)
    return [(a, b) for a, b in voice if (b - a) >= 0.08]


def _get_audio_duration(audio_path: str) -> float:
    """Get audio duration in seconds via ffprobe."""
    try:
        cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=noprint_wrappers=1:nokey=1", audio_path]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return float((proc.stdout or "0").strip())
    except Exception:
        return 0.0


# Map per-segment "style" id (drama, movie, horror, etc.) → Gemini audio tag text.
# Keep in sync with SegmentPropertiesPanel.jsx STYLES array.
_SEGMENT_STYLE_TAGS = {
    "drama":     "dramatic, intense",
    "movie":     "cinematic, narrator",
    "narrator":  "calm, storytelling",
    "news":      "professional, clear",
    "excited":   "excited, energetic",
    "sad":       "sad, somber",
    "angry":     "angry, intense",
    "whisper":   "whispering, quiet",
    "romantic":  "romantic, warm",
    "horror":    "scared, tense",
    "comedy":    "playful, laughing",
    # New Khmer-drama styles
    "sweet":     "sweet, affectionate, tender",          # ផ្អែម
    "gentle":    "soft, gentle, calm",                   # ស្រន់
    "tender":    "sincere, heartfelt, warm",             # ស្មោះ
    "heartbroken": "heartbroken, sorrowful, trembling",  # ខូចចិត្ត
    # AI auto-emotion tags (set during translation as seg["auto_style"])
    "shouting":  "shouting loudly, furious",
    "crying":    "crying, sobbing, voice breaking",
    "happy":     "happy, joyful, bright",
    "laughing":  "laughing, amused",
    "worried":   "worried, anxious, concerned",
    "fearful":   "scared, trembling, fearful",
    "commanding": "firm, commanding, urgent",
    "surprised": "surprised, astonished",
    "sarcastic": "sarcastic, mocking",
    "pleading":  "pleading, desperate, begging",
}

# Emotions the translator may tag per line ("neutral" = no tag).
AUTO_EMOTIONS = ["neutral", "angry", "shouting", "sad", "crying", "happy", "laughing", "worried",
                 "fearful", "commanding", "whisper", "romantic", "gentle", "surprised", "sarcastic",
                 "pleading", "excited", "heartbroken"]


def _style_tag_for_segment(seg: dict) -> str:
    """Return Gemini audio-tag string for a segment's delivery style, or empty string."""
    # user's manual style wins; otherwise the AI-detected emotion of the line
    sid = (seg or {}).get("style") or (seg or {}).get("auto_style")
    if not sid:
        return ""
    return _SEGMENT_STYLE_TAGS.get(sid, "")


# Actor-level mood preset id → voice-direction phrase added to VoxCPM
# control_instruction. The user picks this once per actor on the actor card
# and it applies to ALL of that actor's lines unless a per-segment style
# overrides. The wording is what VoxCPM listens for (English direction tokens).
_ACTOR_MOOD_TAGS = {
    "soft":       "soft, gentle, calm delivery",        # ស្រទន់
    "sweet":      "sweet, warm, affectionate tone",     # ផ្អែម
    "light":      "light, airy, breezy delivery",       # ស្រាល
    "tender":     "sincere, heartfelt, intimate",       # ស្មោះ
    "warm":       "warm, friendly, conversational",
    "shy":        "shy, soft-spoken, hesitant",         # អៀន
    "playful":    "playful, cheerful, smiling",
    "serious":    "serious, composed, low-energy",
    "elder_wise": "wise elder, measured, gravelly",
    "child":      "young, bright, child-like",
}


def build_voxcpm_instruction(actor: dict, seg: dict) -> str:
    """Compose a rich VoxCPM control_instruction by merging:
        1. The actor's own override (`voxcpm_instruction`) — if set, used as base
        2. An auto-default ("A warm adult female voice, natural expressive delivery")
        3. The actor's mood preset (`actor.mood` ∈ _ACTOR_MOOD_TAGS)
        4. The per-segment style preset (seg.style ∈ _SEGMENT_STYLE_TAGS) — wins over (3)
    Result is a comma-separated direction string VoxCPM reads as performance
    notes. Keeps cloned identity from the reference audio intact."""
    parts = []
    base = (actor.get("voxcpm_instruction") or "").strip()
    if base:
        parts.append(base)
    else:
        gender = actor.get("gender", "female")
        char_name = actor.get("character_name") or actor.get("label") or ""
        age = actor.get("age_category") or "adult"
        parts.append(f"A warm {age} {'male' if gender == 'male' else 'female'} voice, natural expressive delivery")
        if char_name and "Male" not in char_name and "Female" not in char_name:
            parts.append(f"character: {char_name}")
    # Per-segment style takes priority over the actor-level mood. We attach
    # whichever exists, falling back through both.
    seg_style = _style_tag_for_segment(seg or {})
    if seg_style:
        parts.append(seg_style)
    else:
        mood = (actor.get("mood") or "").strip().lower()
        if mood and mood in _ACTOR_MOOD_TAGS:
            parts.append(_ACTOR_MOOD_TAGS[mood])
    return ", ".join(parts)


class DetectVoiceBoundariesRequest(BaseModel):
    noise_db: Optional[float] = -30.0
    min_silence_sec: Optional[float] = 0.15


@api_router.post("/projects/{project_id}/detect-voice-boundaries")
async def detect_voice_boundaries(project_id: str, req: DetectVoiceBoundariesRequest = DetectVoiceBoundariesRequest(), authorization: str = Header(None)):
    """Detect voice-active regions in the original audio using ffmpeg silencedetect.

    Returns list of [start, end] intervals (in seconds) where voice is active.
    """
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if not project.get("original_file_path"):
        raise HTTPException(status_code=400, detail="Project has no audio/video source")

    file_data, _ = get_object(project["original_file_path"])
    import tempfile as _tf
    suffix = ".mp4" if project.get("file_type") == "video" else ".wav"
    with _tf.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(file_data)
        src_path = tf.name

    try:
        # Extract mono 16kHz audio for faster detection
        wav_path = src_path + ".vad.wav"
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-nostats", "-i", src_path,
                        "-ac", "1", "-ar", "16000", "-vn", wav_path],
                       capture_output=True, timeout=300)
        duration = _get_audio_duration(wav_path)
        silences = _run_silencedetect(wav_path, req.noise_db or -30.0, req.min_silence_sec or 0.15)
        voice_regions = _silences_to_voice_regions(silences, duration)
        return {
            "duration": duration,
            "voice_regions": [{"start": round(a, 2), "end": round(b, 2)} for a, b in voice_regions],
            "silence_regions": [{"start": round(a, 2), "end": round(b, 2)} for a, b in silences],
            "noise_db": req.noise_db,
            "min_silence_sec": req.min_silence_sec,
        }
    finally:
        for p in [src_path, src_path + ".vad.wav"]:
            try: os.unlink(p)
            except Exception: pass


class SnapToVoiceRequest(BaseModel):
    voice_regions: Optional[list] = None  # list of {start, end} — if None, auto-detect
    max_snap_sec: Optional[float] = 0.6   # don't snap more than this far (safety)


@api_router.post("/projects/{project_id}/snap-to-voice")
async def snap_segments_to_voice(project_id: str, req: SnapToVoiceRequest, authorization: str = Header(None)):
    """Snap each segment's start/end to the nearest voice boundary.

    For each existing segment, find the voice-active region that best overlaps it
    and adjust start/end to align with that region's boundaries (if within max_snap_sec).
    """
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    segments = project.get("segments", [])
    if not segments:
        raise HTTPException(status_code=400, detail="No segments to snap")

    # Use provided regions or auto-detect
    voice_regions = req.voice_regions
    if not voice_regions:
        detection = await detect_voice_boundaries(project_id, DetectVoiceBoundariesRequest(), authorization)
        voice_regions = detection.get("voice_regions", [])
    if not voice_regions:
        raise HTTPException(status_code=400, detail="No voice activity detected in audio")

    regions = [(float(r.get("start", 0)), float(r.get("end", 0))) for r in voice_regions]
    max_snap = float(req.max_snap_sec or 0.6)
    snapped_count = 0
    new_segments = []
    for seg in segments:
        s = float(seg.get("start", 0))
        e = float(seg.get("end", 0))
        # Find voice region with maximum overlap
        best = None
        best_overlap = 0.0
        for rs, re_ in regions:
            ov = max(0.0, min(e, re_) - max(s, rs))
            if ov > best_overlap:
                best_overlap = ov
                best = (rs, re_)
        if best:
            rs, re_ = best
            new_s = rs if abs(rs - s) <= max_snap else s
            new_e = re_ if abs(re_ - e) <= max_snap else e
            # Ensure order
            if new_e - new_s < 0.1:
                new_s, new_e = s, e
            if new_s != s or new_e != e:
                snapped_count += 1
            new_seg = {**seg, "start": round(new_s, 2), "end": round(new_e, 2)}
        else:
            new_seg = seg
        new_segments.append(new_seg)

    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {"segments": new_segments, "updated_at": datetime.now(timezone.utc).isoformat()}}
    )
    return {"segments": new_segments, "snapped_count": snapped_count, "total": len(new_segments)}


@api_router.post("/projects/{project_id}/split-segment")
async def split_segment(project_id: str, req: SplitRequest, authorization: str = Header(None)):
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    segments = project.get("segments", [])
    idx = req.segment_id
    if idx < 0 or idx >= len(segments):
        raise HTTPException(status_code=400, detail="Invalid segment ID")
    seg = segments[idx]
    start = seg.get("start", 0)
    end = seg.get("end", 0)
    # Split time: either caller-provided playhead or midpoint fallback
    if req.split_time is not None and start < req.split_time < end:
        mid_time = float(req.split_time)
    else:
        mid_time = (start + end) / 2
    # Compute proportional position in text (0-1) based on time split
    t_ratio = 0.5 if end <= start else (mid_time - start) / (end - start)
    t_ratio = max(0.1, min(0.9, t_ratio))
    orig = seg.get("original", "")
    trans = seg.get("translated", "")
    # Split text proportionally (instead of exact midpoint)
    orig_words = orig.split() if " " in orig else list(orig)
    trans_words = trans.split() if " " in trans else list(trans)
    mid_o = max(1, int(len(orig_words) * t_ratio)) if orig_words else 0
    mid_t = max(1, int(len(trans_words) * t_ratio)) if trans_words else 0
    joiner_o = " " if " " in orig else ""
    joiner_t = " " if " " in trans else ""
    seg1 = {**seg, "end": round(mid_time, 2), "original": joiner_o.join(orig_words[:mid_o]) if orig_words else "", "translated": joiner_t.join(trans_words[:mid_t]) if trans_words else ""}
    seg2 = {**seg, "start": round(mid_time, 2), "original": joiner_o.join(orig_words[mid_o:]) if orig_words else "", "translated": joiner_t.join(trans_words[mid_t:]) if trans_words else ""}
    seg2.pop("custom_audio", None)
    seg1.pop("custom_audio", None)
    new_segments = segments[:idx] + [seg1, seg2] + segments[idx+1:]
    for i, s in enumerate(new_segments):
        s["id"] = i
    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {"segments": new_segments, "updated_at": datetime.now(timezone.utc).isoformat()}}
    )
    return await db.projects.find_one({"project_id": project_id}, {"_id": 0})

# File upload
@api_router.post("/projects/{project_id}/upload")
async def upload_file(project_id: str, file: UploadFile = File(...), authorization: str = Header(None)):
    user = await get_current_user(authorization)
    await _ensure_live_gpu(user)  # gate: require the user's own live Colab GPU
    _assert_disk_space()  # burst protection: reject early if disk is low
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    file_type = get_file_type(file.filename)
    if file_type == 'unknown':
        raise HTTPException(status_code=400, detail="Unsupported file type")
    ext = file.filename.split(".")[-1] if "." in file.filename else "bin"
    path = f"{APP_NAME}/uploads/{user.user_id}/{project_id}/{uuid.uuid4().hex}.{ext}"
    # Stream to disk in 1MB chunks (bounded memory) so many simultaneous large
    # uploads can't OOM-crash the server. Size limit is enforced while writing.
    result = await stream_upload_to_object(file, path, max_bytes=500 * 1024 * 1024)
    # Ensure video has faststart for browser streaming (moov atom at beginning).
    # This is a fast stream-copy remux (no re-encode), but on large/long clips it
    # can take a while; a too-short timeout would leave the moov atom at the END of
    # the file, which breaks progressive playback/seeking in the browser preview.
    if file_type == "video":
        local_file = os.path.join(str(LOCAL_STORAGE_DIR), result["path"])
        tmp_out = local_file + ".faststart.mp4"
        try:
            r = subprocess.run(["ffmpeg", "-y", "-i", local_file, "-c", "copy", "-movflags", "+faststart", tmp_out],
                              capture_output=True, text=True, timeout=300)
            if r.returncode == 0 and os.path.exists(tmp_out):
                os.replace(tmp_out, local_file)
                logger.info("Applied faststart to uploaded video")
            elif os.path.exists(tmp_out):
                os.unlink(tmp_out)
        except subprocess.TimeoutExpired:
            # Remove the partial remux so it doesn't waste disk; keep the original upload.
            if os.path.exists(tmp_out):
                try: os.unlink(tmp_out)
                except Exception: pass
            logger.warning("faststart timed out (>300s) — long preview seeking may be slower for this clip")
        except Exception as e:
            if os.path.exists(tmp_out):
                try: os.unlink(tmp_out)
                except Exception: pass
            logger.warning(f"faststart failed (non-critical): {e}")
    # Check video/audio duration limit (60 minutes)
    MAX_DURATION_SECONDS = 3600  # 60 minutes
    local_path = str(LOCAL_STORAGE_DIR / result["path"])
    duration = get_media_duration(local_path)
    if duration > MAX_DURATION_SECONDS:
        # Delete the uploaded file
        try:
            delete_object(local_path)
        except Exception:
            pass
        raise HTTPException(status_code=400, detail=f"Video too long ({int(duration // 60)}min {int(duration % 60)}s). Max 60 minutes.")
    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {
            "original_file_path": result["path"], "original_filename": file.filename,
            "file_type": file_type, "status": "uploaded",
            "media_expired": False, "local_evicted": False,
            "updated_at": datetime.now(timezone.utc).isoformat()
        }}
    )
    # Offload the original to cloud storage (GCS) so the small local disk never
    # becomes the storage limit. Runs in the background; the local copy serves
    # preview/processing meanwhile, and the cloud copy survives local eviction.
    if gcs_storage.gcs_enabled():
        _t = asyncio.create_task(_gcs_offload_original(
            str(LOCAL_STORAGE_DIR / result["path"]), result["path"]))
        _bg_offload_tasks.add(_t)
        _t.add_done_callback(_bg_offload_tasks.discard)
    return await db.projects.find_one({"project_id": project_id}, {"_id": 0})

# Upload actor voice
@api_router.post("/projects/{project_id}/upload-actor-voice")
async def upload_actor_voice(project_id: str, file: UploadFile = File(...), actor_id: str = Form(""), authorization: str = Header(None)):
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    data = await file.read()
    ext = file.filename.split(".")[-1] if "." in file.filename else "wav"
    path = f"{APP_NAME}/custom_audio/{user.user_id}/{project_id}/actor_{actor_id}_{uuid.uuid4().hex}.{ext}"
    result = put_object(path, data, file.content_type or "audio/wav")
    actors = project.get("actors", [])
    for actor in actors:
        if actor["id"] == actor_id:
            actor["custom_voice"] = result["path"]
            break
    segments = project.get("segments", [])
    for seg in segments:
        if seg.get("speaker") == actor_id:
            seg["custom_audio"] = result["path"]
    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {"actors": actors, "segments": segments, "updated_at": datetime.now(timezone.utc).isoformat()}}
    )
    return {"voice_path": result["path"], "actor_id": actor_id}

# Upload segment audio
@api_router.post("/projects/{project_id}/upload-segment-audio")
async def upload_segment_audio(project_id: str, file: UploadFile = File(...), segment_id: int = 0, authorization: str = Header(None)):
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    data = await file.read()
    ext = file.filename.split(".")[-1] if "." in file.filename else "wav"
    path = f"{APP_NAME}/custom_audio/{user.user_id}/{project_id}/segment_{segment_id}_{uuid.uuid4().hex}.{ext}"
    result = put_object(path, data, file.content_type or "audio/wav")
    segments = project.get("segments", [])
    if segment_id < len(segments):
        segments[segment_id]["custom_audio"] = result["path"]
        await db.projects.update_one(
            {"project_id": project_id},
            {"$set": {"segments": segments, "updated_at": datetime.now(timezone.utc).isoformat()}}
        )
    return {"audio_path": result["path"], "segment_id": segment_id}

# Transcribe with segments + speaker detection + smart actor labels
@api_router.post("/projects/{project_id}/transcribe-segments")
async def transcribe_segments(project_id: str, authorization: str = Header(None)):
    from emergentintegrations.llm.openai import OpenAISpeechToText
    from emergentintegrations.llm.chat import LlmChat, UserMessage

    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if not project.get("original_file_path"):
        raise HTTPException(status_code=400, detail="No file uploaded")

    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {"status": "transcribing", "updated_at": datetime.now(timezone.utc).isoformat()}}
    )
    _diar_opts_ctx.set({"num_speakers": project.get("num_speakers") or 0})

    try:
        file_data, _ = get_object(project["original_file_path"])
        with tempfile.TemporaryDirectory() as temp_dir:
            ext = project["original_filename"].split(".")[-1] if "." in project["original_filename"] else "mp4"
            input_path = os.path.join(temp_dir, f"input.{ext}")
            audio_path = os.path.join(temp_dir, "audio.wav")
            with open(input_path, "wb") as f:
                f.write(file_data)

            cmd = ["ffmpeg", "-y", "-i", input_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_path]
            subprocess.run(cmd, capture_output=True)

            # Demucs vocal extraction: clean up audio before Whisper
            # Removes background music/sfx/noise → Whisper gets clean vocals only
            whisper_audio_path = audio_path
            try:
                # Extract at 44100Hz stereo first (Demucs needs this)
                demucs_input = os.path.join(temp_dir, "audio_44k.wav")
                cmd_44k = ["ffmpeg", "-y", "-i", input_path, "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", demucs_input]
                subprocess.run(cmd_44k, capture_output=True, timeout=60)
                if os.path.exists(demucs_input):
                    cleaned = await asyncio.get_event_loop().run_in_executor(
                        None, _ctx_run(lambda: extract_vocals_for_transcription(demucs_input))
                    )
                    if cleaned != demucs_input and os.path.exists(cleaned):
                        whisper_audio_path = cleaned
                        logger.info("Using Demucs-cleaned vocals for Whisper transcription")
                    # Cleanup demucs input
                    try:
                        os.unlink(demucs_input)
                    except Exception:
                        pass
            except Exception as e:
                logger.warning(f"Demucs pre-processing failed, using raw audio: {e}")

            stt = OpenAISpeechToText(api_key=EMERGENT_LLM_KEY)
            with open(whisper_audio_path, "rb") as audio_file:
                # word + segment timestamps: word times are far more precise in
                # fast dialogue and drive the word-level speaker split.
                try:
                    response = await stt.transcribe(file=audio_file, model="whisper-1", response_format="verbose_json",
                                                    timestamp_granularities=["word", "segment"])
                except Exception as e:
                    logger.warning(f"Whisper word timestamps failed ({e}) — retrying segment-only")
                    audio_file.seek(0)
                    response = await stt.transcribe(file=audio_file, model="whisper-1", response_format="verbose_json")
            whisper_words = [_as_dict(w) for w in (getattr(response, 'words', None) or [])]

            # Auto-detect language from Whisper response
            detected_lang = getattr(response, 'language', None) or 'zh'
            detected_lang_name = LANGUAGE_NAMES.get(detected_lang, detected_lang)
            logger.info(f"Auto-detected language: {detected_lang} ({detected_lang_name})")

            raw_segments = response.segments if hasattr(response, 'segments') else []

            # Step 1+2: SPEAKER-AWARE assembly — diarize first, then merge only
            # same-speaker neighbours so a 2-person exchange keeps 2 voices
            # (fixes "2 people but 1 voice"). Falls back to the old speaker-blind
            # merge + SpeechBrain if diarization is unavailable.
            # Diarize on the Demucs-cleaned VOCALS (no music/sfx) when available —
            # background music otherwise confuses speaker clustering.
            diar_audio_path = whisper_audio_path if os.path.exists(whisper_audio_path) else audio_path
            if diar_audio_path != audio_path:
                logger.info("Diarizing on Demucs-cleaned vocals")
            segments = await asyncio.get_event_loop().run_in_executor(
                None, _ctx_run(lambda: build_segments_speaker_aware(diar_audio_path, raw_segments, alt_audio_path=audio_path, words=whisper_words))
            )

            if segments is None:
                merged = merge_whisper_segments(raw_segments)
                logger.info(f"Merged {len(raw_segments)} raw -> {len(merged)} segments (speaker-blind fallback)")
                segments = []
                for i, seg in enumerate(merged):
                    segments.append({
                        "id": i,
                        "start": round(seg["start"], 1),
                        "end": round(seg["end"], 1),
                        "original": seg["text"],
                        "translated": "",
                        "speaker": "SPEAKER_00",
                        "gender": "female",
                        "voice": "sophea"
                    })
                if segments:
                    try:
                        segments = await asyncio.get_event_loop().run_in_executor(
                            None, _ctx_run(lambda: detect_speakers(diar_audio_path, segments))
                        )
                    except Exception as e:
                        logger.warning(f"Speaker detection failed, using fallback: {e}")
                        segments = apply_fallback_speakers(segments)

            unique_speakers = set(s["speaker"] for s in segments)
            logger.info(f"Speaker detection found {len(unique_speakers)} unique speakers: {unique_speakers}")

            actors = build_actors_from_segments(segments)

            await db.projects.update_one(
                {"project_id": project_id},
                {"$set": {
                    "segments": segments, "actors": actors,
                    "detected_language": detected_lang,
                    "status": "transcribed", "updated_at": datetime.now(timezone.utc).isoformat()
                }}
            )

            # Step 2b: Detect ROLES in background (non-blocking, updates after save)
            async def _detect_roles_background():
                try:
                    detect_chat = make_llm_chat(
                        api_key=EMERGENT_LLM_KEY,
                        session_id=f"roles_{project_id}_{uuid.uuid4().hex[:6]}",
                        system_message="""You analyze dialogue to identify character ROLES only. Speakers and genders are already detected from audio.

ROLE DETECTION:
- Identify the character's role: Narrator, Boss, Wife, Doctor, Student, etc.
- If character has a proper name (e.g. 杜清禾), translate or romanize it to English (e.g. "Du Qinghe")
- ALL role names MUST be in English.

Return ONLY JSON array:
[{"idx": 0, "role": "Boss"}, {"idx": 1, "role": "Wife"}, ...]
Include ALL indices 0 to """ + str(len(segments)-1) + """. role MUST be in English."""
                    )
                    # Claude Sonnet 4.6 — superior drama dialogue / subtext understanding
                    detect_chat.with_model("anthropic", "claude-sonnet-4-6")
                    
                    dialogue_lines = []
                    for i, s in enumerate(segments):
                        dialogue_lines.append(f"Line {i} ({s['speaker']}, {s['gender']}): \"{s['original']}\"")
                    all_text = "\n".join(dialogue_lines)
                    
                    result_text = await detect_chat.send_message(UserMessage(text=f"Identify roles for each line:\n\n{all_text}"))
                    if "[" in result_text:
                        start_idx = result_text.index("[")
                        end_idx = result_text.rindex("]") + 1
                        roles = json.loads(result_text[start_idx:end_idx])
                        # Update segments and actors in DB
                        proj = await db.projects.find_one({"project_id": project_id}, {"_id": 0})
                        if proj:
                            segs = proj.get("segments", [])
                            for r in roles:
                                idx = r.get("idx", -1)
                                if 0 <= idx < len(segs) and r.get("role"):
                                    segs[idx]["role"] = r["role"]
                            new_actors = build_actors_from_segments(segs)
                            await db.projects.update_one(
                                {"project_id": project_id},
                                {"$set": {"segments": segs, "actors": new_actors, "updated_at": datetime.now(timezone.utc).isoformat()}}
                            )
                            logger.info(f"GPT role detection complete (background)")
                except Exception as e:
                    logger.warning(f"GPT role detection failed (non-critical): {e}")
            
            asyncio.create_task(_detect_roles_background())

            return await db.projects.find_one({"project_id": project_id}, {"_id": 0})

    except Exception as e:
        logger.error(f"Transcription error: {str(e)}")
        await db.projects.update_one(
            {"project_id": project_id},
            {"$set": {"status": "error", "updated_at": datetime.now(timezone.utc).isoformat()}}
        )
        raise HTTPException(status_code=500, detail=str(e))

# Translate segments
@api_router.post("/projects/{project_id}/clean-hallucinations")
async def clean_hallucinations(project_id: str, authorization: str = Header(None)):
    """Drop any segments whose original/translated text matches Whisper
    hallucination patterns (repeated chars/phrases, "Thanks for watching",
    etc.). Marks the audio mix dirty so next Generate Video re-builds clean."""
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    segs = project.get("segments") or []
    clean = []
    dropped = 0
    for s in segs:
        orig = s.get("original") or ""
        trans = s.get("translated") or ""
        if is_whisper_hallucination(orig) and (is_whisper_hallucination(trans) or not trans.strip()):
            dropped += 1
            continue
        clean.append(s)
    if dropped > 0:
        await db.projects.update_one(
            {"project_id": project_id},
            {"$set": {
                "segments": clean,
                "audio_mix_dirty": True,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }},
        )
    return {"dropped": dropped, "remaining": len(clean), "total_before": len(segs)}


@api_router.post("/projects/{project_id}/add-actor")
async def add_actor(project_id: str, payload: dict, authorization: str = Header(None)):
    """➕ Manually add a new character/actor to the project.
    Payload: {
      "character_name": "Emperor",       # required
      "khmer_name": "ព្រះចៅអធិរាជ",          # optional
      "gender": "male" | "female",       # required
      "age": "young" | "adult" | "elder",# optional, display only
      "tts_provider": "edge" | "kiri" | "gemini",  # optional, defaults to "edge"
      "voice": "km-KH-PisethNeural",     # optional
      "kiri_voice": "Sothea",            # optional (for Kiri standard)
      "kiri_clone_id": 123,              # optional (for Kiri clone)
      "kiri_clone_jwt": "..."            # optional
    }
    Returns the new actor object. The caller assigns segments to this actor
    afterwards by PATCHing segments[].speaker = new_id."""
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    name = (payload.get("character_name") or "").strip()
    gender = (payload.get("gender") or "").strip().lower()
    if not name:
        raise HTTPException(status_code=400, detail="character_name is required")
    if gender not in ("male", "female"):
        raise HTTPException(status_code=400, detail="gender must be 'male' or 'female'")

    actors = project.get("actors") or []
    existing_ids = {a.get("id") for a in actors}

    # Find the next free SPEAKER_XX id
    n = 0
    while True:
        cand = f"SPEAKER_{n:02d}"
        if cand not in existing_ids:
            break
        n += 1
    new_id = cand

    age = payload.get("age")
    if isinstance(age, str) and age.lower() in ("young", "adult", "elder"):
        age = age.lower()
    else:
        age = None
    gender_tag = "Male" if gender == "male" else "Female"
    label = f"{name} · {age} ({gender_tag})" if age else f"{name} ({gender_tag})"

    new_actor = {
        "id": new_id,
        "label": label,
        "character_name": name,
        "khmer_character_name": (payload.get("khmer_name") or "").strip() or None,
        "age_category": age,
        "role": name,
        "gender": gender,
        "tts_provider": (payload.get("tts_provider") or "edge").strip().lower(),
        "voice": payload.get("voice") or None,
        "kiri_voice": payload.get("kiri_voice") or None,
        "kiri_clone_id": payload.get("kiri_clone_id") or None,
        "kiri_clone_jwt": payload.get("kiri_clone_jwt") or None,
        "gemini_voice": payload.get("gemini_voice") or None,
        "is_manual": True,  # flag so UI can show "manually added"
    }
    actors.append(new_actor)

    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {"actors": actors, "updated_at": datetime.now(timezone.utc).isoformat()}},
    )
    return {"actor": new_actor, "total_actors": len(actors)}


@api_router.delete("/projects/{project_id}/actors/{actor_id}")
async def delete_actor(project_id: str, actor_id: str, authorization: str = Header(None)):
    """🗑️ Delete an actor. Any segments assigned to it are reassigned to the
    first remaining actor (or left orphaned if no actors remain)."""
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    actors = project.get("actors") or []
    actor_to_remove = next((a for a in actors if a.get("id") == actor_id), None)
    if not actor_to_remove:
        raise HTTPException(status_code=404, detail="Actor not found")

    remaining_actors = [a for a in actors if a.get("id") != actor_id]
    fallback_id = remaining_actors[0]["id"] if remaining_actors else None

    # Reassign orphaned segments
    segments = project.get("segments") or []
    reassigned = 0
    for s in segments:
        if s.get("speaker") == actor_id:
            s["speaker"] = fallback_id
            s["audio_path"] = None  # invalidate cache — voice changed
            reassigned += 1

    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {
            "actors": remaining_actors,
            "segments": segments,
            "audio_mix_dirty": reassigned > 0,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }},
    )
    return {"deleted": actor_id, "reassigned_to": fallback_id, "reassigned_count": reassigned}


@api_router.post("/projects/{project_id}/translate-segments")
async def translate_segments(project_id: str, target_language: str = Query("km"), authorization: str = Header(None)):
    from emergentintegrations.llm.chat import LlmChat, UserMessage
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    segments = project.get("segments", [])
    if not segments:
        raise HTTPException(status_code=400, detail="No segments to translate")
    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {"status": "translating", "updated_at": datetime.now(timezone.utc).isoformat()}}
    )
    try:
        detected_lang = project.get("detected_language", "zh")
        source_lang_name = LANGUAGE_NAMES.get(detected_lang, detected_lang)
        target_lang_name = LANGUAGE_NAMES.get(target_language, target_language)
        
        import time as _time
        queue_status[project_id] = {"status": "processing", "step": "translating", "progress": 0, "total": len(segments), "started_at": _time.time()}
        
        # Chunk translation for long videos
        for chunk_start in range(0, len(segments), TRANSLATE_CHUNK_SIZE):
            chunk_end = min(chunk_start + TRANSLATE_CHUNK_SIZE, len(segments))
            chunk = segments[chunk_start:chunk_end]
            
            chat = make_llm_chat(
                api_key=EMERGENT_LLM_KEY,
                session_id=f"translate_seg_{project_id}_{uuid.uuid4().hex[:6]}",
                system_message=f"""You are a {source_lang_name} to {target_lang_name} translator. Translate each numbered {source_lang_name} line to {target_lang_name}.
Return translations in exact same format: number, colon, the speaker's EMOTION for that line in square brackets, then the {target_lang_name} translation.
Example: "3: [angry] ...translation...". EMOTION must be one of: {", ".join(AUTO_EMOTIONS)}.
Judge the emotion from the line's words and the surrounding conversation (this is a TV drama). Use "neutral" when unsure.
Only output translations, nothing else.{build_translation_glossary(project.get("actors", [])) if target_language == "km" else ""}"""
            )
            # Gemini 3.1 Pro — best for Khmer/Asian languages, cheaper than GPT
            chat.with_model("gemini", "gemini-3.1-pro-preview")
            input_text = "\n".join([f"{i}: {s['original']}" for i, s in enumerate(chunk)])
            translations = await chat.send_message(UserMessage(text=input_text))
            lines = translations.strip().split("\n")
            for line in lines:
                if ":" in line:
                    try:
                        idx_str, trans = line.split(":", 1)
                        idx = int(idx_str.strip())
                        if idx < len(chunk):
                            trans = trans.strip()
                            emo = None
                            m_emo = re.match(r"^\[\s*([a-zA-Z_]+)\s*\]\s*(.*)$", trans)
                            if m_emo:
                                emo, trans = m_emo.group(1).lower(), m_emo.group(2).strip()
                            segments[chunk_start + idx]["translated"] = trans
                            if emo and emo != "neutral" and emo in _SEGMENT_STYLE_TAGS:
                                segments[chunk_start + idx]["auto_style"] = emo
                            else:
                                segments[chunk_start + idx].pop("auto_style", None)
                    except (ValueError, IndexError):
                        pass
            queue_status[project_id]["progress"] = chunk_end
            logger.info(f"Translation chunk: {chunk_end}/{len(segments)} done")
        await db.projects.update_one(
            {"project_id": project_id},
            {"$set": {
                "segments": segments,
                "status": "translated",
                "target_language": target_language,
                "updated_at": datetime.now(timezone.utc).isoformat()
            }}
        )
        return await db.projects.find_one({"project_id": project_id}, {"_id": 0})
    except Exception as e:
        logger.error(f"Translation error: {str(e)}")
        await db.projects.update_one(
            {"project_id": project_id},
            {"$set": {"status": "error", "updated_at": datetime.now(timezone.utc).isoformat()}}
        )
        raise HTTPException(status_code=500, detail=str(e))

# Preview single line TTS
class PreviewRequest(BaseModel):
    text: str
    gender: str = "female"
    speed: int = 2

@api_router.post("/projects/{project_id}/detect-character-names")
async def detect_character_names(project_id: str, authorization: str = Header(None)):
    """Enhanced full-script character detection (Strategy B+C).
    
    For long movies (45min-1.5h):
    - Analyzes the FULL script (no 200-line cap)
    - For scripts > 400 lines: multi-pass chunked analysis + cross-validation
    - Includes conversation pair context (who talks to whom)
    - Returns voice sample timestamps for each speaker (Strategy C)
    """
    from emergentintegrations.llm.chat import LlmChat, UserMessage
    import json as _json
    import re as _re

    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    segments = project.get("segments", [])
    if not segments:
        raise HTTPException(status_code=400, detail="No segments to analyze")
    if not any(s.get("translated") for s in segments):
        raise HTTPException(status_code=400, detail="Run translation first, then try again")

    actors = project.get("actors", [])  # noqa: F841
    speaker_ids = list({s.get("speaker") for s in segments if s.get("speaker")})
    target_lang = project.get("target_language", "km")

    # ── Build speaker statistics for prompt context ──
    speaker_stats = {}
    for i, s in enumerate(segments):
        spk = s.get("speaker")
        if not spk:
            continue
        if spk not in speaker_stats:
            speaker_stats[spk] = {
                "line_count": 0, "total_time": 0.0,
                "first_seg_idx": i,
                "sample_start": s.get("start", 0), "sample_end": min(s.get("start", 0) + 10, s.get("end", 0)),
                "gender": s.get("gender", "unknown"),
                "talks_to": set(), "talked_by": set(),
            }
        st = speaker_stats[spk]
        st["line_count"] += 1
        st["total_time"] += (s.get("end", 0) - s.get("start", 0))
        # Conversation pairs: who speaks right before/after this speaker
        if i > 0 and segments[i - 1].get("speaker") and segments[i - 1]["speaker"] != spk:
            st["talked_by"].add(segments[i - 1]["speaker"])
        if i < len(segments) - 1 and segments[i + 1].get("speaker") and segments[i + 1]["speaker"] != spk:
            st["talks_to"].add(segments[i + 1]["speaker"])

    # ── Build full script with conversation flow numbers ──
    script_lines = []
    for i, s in enumerate(segments):
        spk = s.get("speaker", "UNKNOWN")
        text = s.get("translated") or s.get("original") or ""
        if text.strip():
            script_lines.append(f"[{spk}] {text.strip()}")

    # ── Speaker context summary for the prompt ──
    speaker_ctx = []
    for spk in speaker_ids:
        st = speaker_stats.get(spk, {})
        gender = st.get("gender", "unknown")
        lines = st.get("line_count", 0)
        time_s = round(st.get("total_time", 0), 1)
        talks_to = ", ".join(st.get("talks_to", set())) or "none"
        talked_by = ", ".join(st.get("talked_by", set())) or "none"
        speaker_ctx.append(
            f"  {spk}: gender={gender}, {lines} lines, {time_s}s total, "
            f"converses_with=[{talks_to}], addressed_by=[{talked_by}]"
        )
    speaker_context_block = "\n".join(speaker_ctx)

    CHUNK_SIZE = 400  # lines per chunk for multi-pass

    def _build_prompt(script_text: str, is_chunk: bool = False, chunk_num: int = 0, total_chunks: int = 1) -> str:
        chunk_note = ""
        if is_chunk:
            chunk_note = f"\n\nNOTE: This is chunk {chunk_num}/{total_chunks} of a long movie script. Some characters may only appear in other chunks. Focus on what you can identify from THIS chunk's dialogue."
        return f"""You are analyzing a dubbed movie/drama script to identify character names for a dubbing tool.

There are {len(speaker_ids)} unique speakers: {speaker_ids}.

SPEAKER STATISTICS (use this context for better identification):
{speaker_context_block}

Your task: For EACH speaker_id that appears in the script below, determine their character name from dialogue clues.

ANALYSIS STRATEGY (follow this order):
1. DIRECT ADDRESS: When speaker A says "ទេ ម្ចាស់ក្រុម!" → the person A is talking TO is "ម្ចាស់ក្រុម" (Group Leader). Check who speaks right BEFORE or AFTER A.
2. SELF-INTRODUCTION: "ខ្ញុំជាអធិរាជ" → this speaker is "អធិរាជ" (Emperor)
3. TITLE/ROLE CLUES: Royal language ("ព្រះអង្គ"), humble servant language ("ខ្ញុំព្រះអង្គ"), military commands, etc.
4. CONVERSATION PAIRS: Use the "converses_with" stats above. If SPEAKER_00 always talks to SPEAKER_01, they are likely in the same scenes — analyze their dialogue as a pair to figure out roles (master/servant, emperor/minister, husband/wife, etc.)
5. SCENE CONTEXT: Characters who speak consecutively are likely in the same scene. Use scene context to narrow down identities.

Return STRICT JSON array, one object per speaker_id. NO extra text, NO markdown fences.
Schema: [{{"speaker_id": "SPEAKER_00", "character_name": "Emperor", "khmer_name": "ព្រះចៅអធិរាជ", "age": "adult", "confidence": 0.85, "reason": "addressed as 'Your Majesty' by SPEAKER_01", "relationships": "commands SPEAKER_01, father of SPEAKER_02"}}]

STRICT RULES:
- character_name: MAX 3 WORDS. Short title or name. Examples: "Emperor", "Du Qingheng", "Court Official". NEVER long descriptions.
- For Chinese dramas: Use the character's Chinese name (romanized) if mentioned, e.g. "Du Qingheng", "Lin Mochen". Otherwise use title like "Emperor", "Crown Prince".
- age: one of "young" (child/teen), "adult" (20s-40s), "elder" (50s+), or null.
- confidence: 0.0-1.0. Only >=0.7 if genuinely certain. Be HONEST about uncertainty.
- khmer_name: Khmer-script transliteration. If character_name is null, khmer_name is null.
- reason: ONE sentence with specific dialogue evidence (<120 chars). Cite the exact words that identify them.
- relationships: Brief note on how this speaker relates to others (e.g. "servant of SPEAKER_00", "lover of SPEAKER_02"). Can be null.
- EVERY speaker_id in the script MUST have an entry, even if confidence is low.
{chunk_note}

Script:
{script_text}
"""

    def _parse_llm_json(raw_text: str) -> list:
        """Parse LLM response to JSON array, handling common artifacts."""
        raw = (raw_text or "").strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.lower().startswith("json"):
                raw = raw[4:].strip()
            raw = raw.strip("`").strip()
        if "[" in raw and "]" in raw:
            raw = raw[raw.index("["): raw.rindex("]") + 1]
        result = _json.loads(raw)
        if not isinstance(result, list):
            raise ValueError("response is not a list")
        return result

    def _shorten(name: str) -> str:
        if not name:
            return ""
        s = str(name).strip()
        s = _re.sub(r"\([^)]*\)", "", s).strip()
        for sep in ("/", ","):
            if sep in s:
                s = s.split(sep)[0].strip()
        words = s.split()[:3]
        while words and words[-1].lower() in {"and", "or", "the", "a", "an", "of", "with"}:
            words.pop()
        return " ".join(words).strip()

    total_lines = len(script_lines)
    logger.info(f"detect-character-names: {total_lines} script lines, {len(speaker_ids)} speakers")

    # ── Single-pass for short scripts, multi-pass for long ones ──
    if total_lines <= CHUNK_SIZE:
        # SHORT MOVIE: single-pass analysis with full script
        script_text = "\n".join(script_lines)
        prompt = _build_prompt(script_text)
        try:
            chat = make_llm_chat(
                api_key=EMERGENT_LLM_KEY,
                session_id=f"detect_chars_{project_id}_{uuid.uuid4().hex[:6]}",
                system_message="You are a precise script analyst. Output ONLY valid JSON arrays, no prose, no markdown."
            )
            chat.with_model("anthropic", "claude-sonnet-4-6")
            response = await chat.send_message(UserMessage(text=prompt))
        except Exception as e:
            logger.error(f"detect-character-names LLM error: {e}")
            raise HTTPException(status_code=500, detail=f"Character detection failed: {str(e)[:200]}")
        try:
            detections = _parse_llm_json(response)
        except Exception as e:
            logger.error(f"detect-character-names JSON parse failed: {e}")
            raise HTTPException(status_code=500, detail="Could not parse AI response. Try again.")
    else:
        # LONG MOVIE (>400 lines): multi-pass chunked analysis
        chunks = []
        for start in range(0, total_lines, CHUNK_SIZE):
            chunks.append(script_lines[start:start + CHUNK_SIZE])
        total_chunks = len(chunks)
        logger.info(f"detect-character-names: long script → {total_chunks} chunks of ~{CHUNK_SIZE} lines")

        # Pass 1: Analyze each chunk independently
        chunk_results = []
        for ci, chunk in enumerate(chunks):
            chunk_text = "\n".join(chunk)
            prompt = _build_prompt(chunk_text, is_chunk=True, chunk_num=ci + 1, total_chunks=total_chunks)
            try:
                chat = make_llm_chat(
                    api_key=EMERGENT_LLM_KEY,
                    session_id=f"detect_chars_{project_id}_c{ci}_{uuid.uuid4().hex[:6]}",
                    system_message="You are a precise script analyst. Output ONLY valid JSON arrays, no prose, no markdown."
                )
                chat.with_model("anthropic", "claude-sonnet-4-6")
                resp = await chat.send_message(UserMessage(text=prompt))
                parsed = _parse_llm_json(resp)
                chunk_results.extend(parsed)
            except Exception as e:
                logger.warning(f"detect-character-names chunk {ci} failed: {e}")

        if not chunk_results:
            raise HTTPException(status_code=500, detail="All chunk analyses failed. Try again.")

        # Pass 2: Merge + cross-validate — pick highest-confidence name per speaker
        merged = {}  # speaker_id → best detection
        for d in chunk_results:
            if not isinstance(d, dict):
                continue
            spk = d.get("speaker_id")
            if not spk:
                continue
            try:
                conf = float(d.get("confidence", 0))
            except (TypeError, ValueError):
                conf = 0.0
            if spk not in merged or conf > merged[spk].get("_conf", 0):
                d["_conf"] = conf
                merged[spk] = d

        # Pass 3: Cross-validation — send summary of chunk results + full context for final confirmation
        summary_lines = []
        for spk_id, det in merged.items():
            name = det.get("character_name", "unknown")
            reason = det.get("reason", "")
            summary_lines.append(f"{spk_id}: suggested '{name}' (reason: {reason})")
        summary_text = "\n".join(summary_lines)

        # Only do cross-validation if we have multiple chunks
        if total_chunks > 1:
            # Take first 50 + last 50 lines as context anchors
            context_lines = script_lines[:50] + ["... (middle of script omitted) ..."] + script_lines[-50:]
            cross_prompt = f"""You are cross-validating character name assignments for a long movie ({total_lines} dialogue lines, {len(speaker_ids)} speakers).

Previous chunk-by-chunk analysis suggested these names:
{summary_text}

SPEAKER STATISTICS:
{speaker_context_block}

Script excerpt (first 50 + last 50 lines for context):
{chr(10).join(context_lines)}

Task: Review the suggested names above. For each speaker:
1. CONFIRM if the name seems correct based on the full context
2. CORRECT if you see a better name from the context
3. BOOST confidence if multiple chunks agree on the same name

Return STRICT JSON array with your final verdict per speaker_id:
[{{"speaker_id": "SPEAKER_00", "character_name": "Emperor", "khmer_name": "ព្រះចៅអធិរាជ", "age": "adult", "confidence": 0.85, "reason": "confirmed across chunks - royal commands", "relationships": "commands SPEAKER_01"}}]

Same rules: MAX 3 WORD names, honest confidence, Khmer transliteration.
"""
            try:
                chat = make_llm_chat(
                    api_key=EMERGENT_LLM_KEY,
                    session_id=f"detect_chars_{project_id}_xval_{uuid.uuid4().hex[:6]}",
                    system_message="You are a precise script analyst. Output ONLY valid JSON arrays, no prose, no markdown."
                )
                chat.with_model("anthropic", "claude-sonnet-4-6")
                xval_resp = await chat.send_message(UserMessage(text=cross_prompt))
                detections = _parse_llm_json(xval_resp)
            except Exception as e:
                logger.warning(f"Cross-validation failed, using chunk results: {e}")
                detections = list(merged.values())
        else:
            detections = list(merged.values())

    # ── Sanitize + build voice samples ──
    VALID_AGES = {"young", "adult", "elder"}
    clean = []
    for d in detections:
        if not isinstance(d, dict):
            continue
        spk = d.get("speaker_id")
        if spk not in speaker_ids:
            continue
        name = d.get("character_name")
        khmer = d.get("khmer_name")
        age = d.get("age")
        try:
            conf = float(d.get("confidence", 0))
        except (TypeError, ValueError):
            conf = 0.0
        short_name = _shorten(name) if isinstance(name, str) else None
        st = speaker_stats.get(spk, {})
        clean.append({
            "speaker_id": spk,
            "character_name": short_name if short_name else None,
            "khmer_name": (khmer.strip() if isinstance(khmer, str) and khmer.strip() else None),
            "age": age if isinstance(age, str) and age.lower() in VALID_AGES else None,
            "confidence": max(0.0, min(1.0, conf)),
            "reason": (d.get("reason") or "")[:120],
            "relationships": (d.get("relationships") or "")[:150],
            # Strategy C: voice sample info for user confirmation
            "voice_sample_start": round(st.get("sample_start", 0), 1),
            "voice_sample_end": round(st.get("sample_end", 0), 1),
            "line_count": st.get("line_count", 0),
            "total_time": round(st.get("total_time", 0), 1),
            "gender": st.get("gender", "unknown"),
        })

    # Ensure all speakers have an entry (even if AI missed them)
    detected_speakers = {d["speaker_id"] for d in clean}
    for spk in speaker_ids:
        if spk not in detected_speakers:
            st = speaker_stats.get(spk, {})
            clean.append({
                "speaker_id": spk,
                "character_name": None, "khmer_name": None, "age": None,
                "confidence": 0.0, "reason": "Not identified by AI",
                "relationships": None,
                "voice_sample_start": round(st.get("sample_start", 0), 1),
                "voice_sample_end": round(st.get("sample_end", 0), 1),
                "line_count": st.get("line_count", 0),
                "total_time": round(st.get("total_time", 0), 1),
                "gender": st.get("gender", "unknown"),
            })

    return {"detections": clean, "target_language": target_lang, "total_script_lines": total_lines, "analysis_mode": "multi_pass" if total_lines > CHUNK_SIZE else "single_pass"}


@api_router.post("/projects/{project_id}/apply-character-names")
async def apply_character_names(project_id: str, payload: dict, authorization: str = Header(None)):
    """Apply confirmed character names to the project's actor labels.
    Payload: {"assignments": [{"speaker_id": "SPEAKER_00", "character_name": "Tony Stark", "khmer_name": "ថូនី"}]}."""
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    assignments = payload.get("assignments") or []
    by_spk = {a.get("speaker_id"): a for a in assignments if isinstance(a, dict) and a.get("speaker_id")}
    if not by_spk:
        raise HTTPException(status_code=400, detail="No assignments provided")

    actors = project.get("actors", [])
    updated_count = 0
    for a in actors:
        spk = a.get("id")
        if spk not in by_spk:
            continue
        assign = by_spk[spk]
        name = (assign.get("character_name") or "").strip()
        if not name:
            continue
        gender_tag = "Male" if a.get("gender") == "male" else "Female"
        age = assign.get("age")
        if isinstance(age, str) and age.lower() in {"young", "adult", "elder"}:
            age = age.lower()
        else:
            age = None
        a["character_name"] = name
        a["khmer_character_name"] = (assign.get("khmer_name") or "").strip() or None
        a["age_category"] = age  # DISPLAY ONLY — never affects voice
        a["role"] = name  # keep role in sync for legacy UI
        # Auto-derive a Khmer term-of-address from the relationships blurb
        # (e.g. "mother of SPEAKER_02" → "ម៉ាក់"). User can override via the
        # PATCH /actors/{id}/khmer-address endpoint. Keep existing value if a
        # human already set one.
        if not (a.get("khmer_address") or "").strip():
            relationships = ""
            # The assignment payload may include relationships; otherwise look
            # at the detection that produced this assignment if it's in scope.
            relationships = (assign.get("relationships") or "")
            guessed = infer_khmer_address(relationships, name, a.get("gender"), age)
            if guessed:
                a["khmer_address"] = guessed
                a["khmer_address_source"] = "auto"
        # Label format: "Emperor · adult (Male)" or "Emperor (Male)" if no age
        a["label"] = f"{name} · {age} ({gender_tag})" if age else f"{name} ({gender_tag})"
        updated_count += 1

    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {"actors": actors, "updated_at": datetime.now(timezone.utc).isoformat()}},
    )
    return {"updated": updated_count, "actors": actors}


@api_router.patch("/projects/{project_id}/actors/{actor_id}/mood")
async def update_actor_mood(project_id: str, actor_id: str, payload: dict, authorization: str = Header(None)):
    """Set the actor-level default mood (soft / sweet / light / tender / warm /
    shy / playful / serious / elder_wise / child). Applies to ALL of that
    actor's lines as a VoxCPM control_instruction tag. Per-segment style still
    wins on any individual segment that has one set.
    Payload: {"mood": "soft"}  (empty string or null to clear)."""
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    new_val = (payload.get("mood") or "").strip().lower()
    if new_val and new_val not in _ACTOR_MOOD_TAGS:
        raise HTTPException(status_code=400, detail=f"Unknown mood. Allowed: {sorted(_ACTOR_MOOD_TAGS.keys())}")
    actors = project.get("actors", [])
    found = False
    for a in actors:
        if a.get("id") == actor_id:
            if new_val:
                a["mood"] = new_val
            else:
                a.pop("mood", None)
            # Invalidate cached audio so the next generate applies the new mood
            found = True
            break
    if not found:
        raise HTTPException(status_code=404, detail="Actor not found")
    # Clear cached audio for this actor's segments so the next Combine/Regen
    # picks up the new mood. (Mixer reads from disk; clearing the path forces
    # a fresh VoxCPM call.)
    segs = project.get("segments", [])
    cleared = 0
    for s in segs:
        if s.get("speaker") == actor_id and s.get("audio_path"):
            s["audio_path"] = None
            cleared += 1
    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {"actors": actors, "segments": segs, "audio_mix_dirty": True,
                  "updated_at": datetime.now(timezone.utc).isoformat()}},
    )
    return {"ok": True, "actor_id": actor_id, "mood": new_val or None, "audio_cleared_for_segments": cleared}


@api_router.patch("/projects/{project_id}/actors/{actor_id}/khmer-address")
async def update_actor_khmer_address(project_id: str, actor_id: str, payload: dict, authorization: str = Header(None)):
    """Set/clear the Khmer term-of-address for one actor (ម៉ាក់, ពូ, មីង,
    លោកគ្រូពេទ្យ, អែង …). The translator will use it as a glossary on the
    NEXT re-translate so all "you / mother / doctor" mentions of this actor
    render with the right Khmer honorific.
    Payload: {"khmer_address": "ម៉ាក់"}  (empty string or null to clear)."""
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    new_val = (payload.get("khmer_address") or "").strip()
    actors = project.get("actors", [])
    found = False
    for a in actors:
        if a.get("id") == actor_id:
            if new_val:
                a["khmer_address"] = new_val
                a["khmer_address_source"] = "manual"
            else:
                a.pop("khmer_address", None)
                a.pop("khmer_address_source", None)
            found = True
            break
    if not found:
        raise HTTPException(status_code=404, detail="Actor not found")
    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {"actors": actors, "updated_at": datetime.now(timezone.utc).isoformat()}},
    )
    return {"ok": True, "actor_id": actor_id, "khmer_address": new_val or None}



@api_router.post("/projects/{project_id}/split-speakers-by-script")
async def split_speakers_by_script(project_id: str, aggressive: bool = Query(False), authorization: str = Header(None)):
    """🔀 Find hidden characters within each existing speaker cluster.
    Diarization groups similar-sounding voices into one cluster (e.g. Emperor +
    Minister both male → merged). We ask Gemini to analyze each speaker's
    dialogue and detect if it actually contains multiple distinct characters
    based on content (regal language, form of address, topic, etc.).
    
    If aggressive=true, lowers confidence threshold from 0.6 to 0.4 and asks
    Gemini to more eagerly suggest splits (useful when default returns 'no
    proposals' but you suspect there really are merged characters)."""
    from emergentintegrations.llm.chat import LlmChat, UserMessage
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    segments = project.get("segments", [])
    actors = project.get("actors", [])
    if not segments:
        raise HTTPException(status_code=400, detail="No segments")
    if not any(s.get("translated") for s in segments):
        raise HTTPException(status_code=400, detail="Run translation first")

    # Build speaker-grouped script with segment indices so Gemini can cite them
    speaker_lines = {}  # speaker_id → [(idx, text)]
    for i, s in enumerate(segments):
        spk = s.get("speaker")
        if not spk:
            continue
        text = (s.get("translated") or s.get("original") or "").strip()
        if text:
            speaker_lines.setdefault(spk, []).append((i, text))

    proposals = []
    for spk, lines in speaker_lines.items():
        if len(lines) < 4:
            # Too few lines to confidently split
            continue
        actor = next((a for a in actors if a.get("id") == spk), None)
        gender = (actor or {}).get("gender", "female")

        lines_block = "\n".join([f"[{idx}] {text}" for idx, text in lines])
        gender_word = "male" if gender == "male" else "female"
        prompt = f"""You are analyzing dialogue from a single voice cluster "{spk}" in a dubbed movie.

The ORIGINAL voice gender is **{gender_word}** (audio-confirmed). All characters in this cluster MUST be {gender_word}. Do NOT identify a female character inside a male cluster or vice versa.

Audio speaker diarization grouped these lines as one speaker based on voice similarity, but often 2-3 characters of the SAME gender get merged (e.g., Emperor + Minister — both older men).

Lines (numbered [idx] is the original segment index):
{lines_block}

Task: determine if this cluster contains 1 character or multiple distinct {gender_word} characters, using ONLY dialogue content clues (form of address, royal/humble language, who is giving vs receiving orders, topic, tone).

Return STRICT JSON — no markdown, no prose:
{{"num_characters": N, "characters": [
  {{"character_name": "Emperor", "khmer_name": "ព្រះចៅអធិរាជ", "age": "elder", "segment_indices": [2, 5, 9], "confidence": 0.8, "reason": "regal 'we' + decrees"}},
  {{"character_name": "Du Qingheng", "khmer_name": "ឌូ ឈីងហេង", "age": "adult", "segment_indices": [0, 3, 7], "confidence": 0.75, "reason": "humble servant register"}}
]}}

STRICT RULES:
- character_name: MAX 3 WORDS. Short, clean title. Examples: "Emperor", "Master Shen", "Court Official". Never long descriptions with "/" or "(…)". Pick the SINGLE most likely short form.
- age: one of "young" (child/teen), "adult" (20s-40s), "elder" (50s+), or null. Display only — voice won't change.
- ALL characters must be {gender_word}. If a dialogue line sounds like a different gender, it's still {gender_word} (spoken by someone playing that role) — trust the audio gender.
- If 1 character only → return {{"num_characters": 1, "characters": []}}
- Every idx from input MUST appear in exactly one character's segment_indices
- confidence < {0.4 if aggressive else 0.6} → "not sure", return num_characters=1
- {"AGGRESSIVE MODE: Lean toward suggesting splits when you spot any difference in tone/topic/role." if aggressive else "Only split with clear, consistent dialogue patterns"}
- reason: ONE short sentence (<80 chars)
"""

        try:
            chat = make_llm_chat(
                api_key=EMERGENT_LLM_KEY,
                session_id=f"split_{project_id}_{spk}_{uuid.uuid4().hex[:6]}",
                system_message="You are a precise script analyst. Output ONLY valid JSON, no prose, no markdown fences."
            )
            # Claude Sonnet 4.6 — speaker splitting needs subtle relationship reasoning
            chat.with_model("anthropic", "claude-sonnet-4-6")
            response = await chat.send_message(UserMessage(text=prompt))
        except Exception as e:
            logger.warning(f"split-speakers: LLM failed for {spk}: {e}")
            continue

        raw = (response or "").strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.lower().startswith("json"):
                raw = raw[4:].strip()
            raw = raw.strip("`").strip()
        if "{" in raw and "}" in raw:
            raw = raw[raw.index("{"): raw.rindex("}") + 1]

        import json as _json
        try:
            parsed = _json.loads(raw)
        except Exception as e:
            logger.warning(f"split-speakers: JSON parse failed for {spk}: {e}")
            continue

        num = int(parsed.get("num_characters", 1) or 1)
        if num <= 1:
            continue
        chars = parsed.get("characters") or []
        if not isinstance(chars, list) or len(chars) < 2:
            continue

        # Validate: every input idx must appear exactly once in chars
        all_indices = [idx for idx, _ in lines]
        seen = []
        clean_chars = []
        # Local short-name helper (same rules as detect-character-names)
        import re as _re2
        def _short(n):
            if not n:
                return ""
            s = str(n).strip()
            s = _re2.sub(r"\([^)]*\)", "", s).strip()
            for sep in ("/", ","):
                if sep in s:
                    s = s.split(sep)[0].strip()
            words = s.split()[:3]
            while words and words[-1].lower() in {"and", "or", "the", "a", "an", "of", "with"}:
                words.pop()
            return " ".join(words).strip()
        VALID_AGES = {"young", "adult", "elder"}
        for c in chars:
            if not isinstance(c, dict):
                continue
            raw_name = c.get("character_name")
            name = _short(raw_name) if isinstance(raw_name, str) else ""
            if not name:
                continue
            try:
                conf = float(c.get("confidence", 0))
            except (TypeError, ValueError):
                conf = 0.0
            age = c.get("age")
            age = age.lower() if isinstance(age, str) and age.lower() in VALID_AGES else None
            indices = c.get("segment_indices") or []
            # keep only valid ones
            indices = [int(i) for i in indices if isinstance(i, (int, float)) and int(i) in all_indices]
            if not indices:
                continue
            for i in indices:
                if i in seen:
                    continue
                seen.append(i)
            clean_chars.append({
                "character_name": name,
                "khmer_name": (c.get("khmer_name") or "").strip() or None,
                "age": age,
                "segment_indices": indices,
                "confidence": max(0.0, min(1.0, conf)),
                "reason": (c.get("reason") or "")[:100],
            })
        # Assign unclaimed indices to the largest character bucket (don't drop segments)
        if clean_chars:
            unclaimed = [i for i in all_indices if i not in seen]
            if unclaimed:
                biggest = max(clean_chars, key=lambda x: len(x["segment_indices"]))
                biggest["segment_indices"] = sorted(set(biggest["segment_indices"]) | set(unclaimed))
            if len(clean_chars) >= 2:
                proposals.append({
                    "original_speaker_id": spk,
                    "original_label": (actor or {}).get("label", spk),
                    "gender": gender,
                    "line_count": len(lines),
                    "characters": clean_chars,
                })

    return {"proposals": proposals}


@api_router.post("/projects/{project_id}/apply-speaker-split")
async def apply_speaker_split(project_id: str, payload: dict, authorization: str = Header(None)):
    """Apply a user-confirmed speaker split. Payload:
    {"splits": [{"original_speaker_id": "SPEAKER_01",
                 "characters": [{"character_name":"Emperor","khmer_name":"...","segment_indices":[...]},
                                {"character_name":"Du Qingheng","khmer_name":"...","segment_indices":[...]}]}]}
    For each split: keep original_speaker_id as the FIRST character and create a new
    SPEAKER_XX id for each additional character; reassign segments accordingly.
    New actors inherit gender + voice from the original actor.
    """
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    splits = payload.get("splits") or []
    if not splits:
        raise HTTPException(status_code=400, detail="No splits provided")

    segments = project.get("segments", [])
    actors = project.get("actors", [])
    existing_ids = {a.get("id") for a in actors}

    # Generate next available SPEAKER_XX ids
    def next_speaker_id():
        n = 0
        while True:
            cand = f"SPEAKER_{n:02d}"
            if cand not in existing_ids:
                existing_ids.add(cand)
                return cand
            n += 1

    # Short-name + age helpers (idempotent — API already sanitized but safe)
    import re as _re_app
    VALID_AGES_APP = {"young", "adult", "elder"}
    def _short_name(n):
        if not n:
            return ""
        s = _re_app.sub(r"\([^)]*\)", "", str(n)).strip()
        for sep in ("/", ","):
            if sep in s:
                s = s.split(sep)[0].strip()
        words = s.split()[:3]
        while words and words[-1].lower() in {"and", "or", "the", "a", "an", "of", "with"}:
            words.pop()
        return " ".join(words).strip()
    def _age(v):
        return v.lower() if isinstance(v, str) and v.lower() in VALID_AGES_APP else None
    def _label(name, age, gender_tag):
        return (f"{name} · {age} ({gender_tag})" if age else f"{name} ({gender_tag})") if name else gender_tag

    total_new = 0
    for sp in splits:
        old_id = sp.get("original_speaker_id")
        chars = sp.get("characters") or []
        if not old_id or len(chars) < 2:
            continue
        old_actor = next((a for a in actors if a.get("id") == old_id), None)
        if not old_actor:
            continue
        gender = old_actor.get("gender", "female")
        gender_tag = "Male" if gender == "male" else "Female"

        # First character keeps the original actor id (relabel it)
        first = chars[0]
        first_name = _short_name(first.get("character_name"))
        first_age = _age(first.get("age"))
        if first_name:
            old_actor["character_name"] = first_name
            old_actor["khmer_character_name"] = (first.get("khmer_name") or "").strip() or None
            old_actor["age_category"] = first_age  # display only
            old_actor["role"] = first_name
            old_actor["label"] = _label(first_name, first_age, gender_tag)

        # Remaining characters → new actor entries with inherited voice
        for c in chars[1:]:
            new_id = next_speaker_id()
            name = _short_name(c.get("character_name"))
            age = _age(c.get("age"))
            new_actor = {
                **{k: v for k, v in old_actor.items() if k not in ("id", "label", "character_name", "khmer_character_name", "role", "age_category")},
                "id": new_id,
                "gender": gender,
                "label": _label(name, age, gender_tag) if name else f"{gender_tag} (split)",
                "character_name": name or None,
                "khmer_character_name": (c.get("khmer_name") or "").strip() or None,
                "age_category": age,
                "role": name or "",
            }
            actors.append(new_actor)
            total_new += 1
            # Reassign segments to this new actor
            indices = set(int(i) for i in (c.get("segment_indices") or []) if isinstance(i, (int, float)))
            for idx in indices:
                if 0 <= idx < len(segments) and segments[idx].get("speaker") == old_id:
                    segments[idx]["speaker"] = new_id
                    # invalidate cached audio since this segment now has a new speaker/voice
                    segments[idx]["audio_path"] = None

    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {"actors": actors, "segments": segments, "updated_at": datetime.now(timezone.utc).isoformat()}},
    )
    return {"new_actors": total_new, "actors": actors}


@api_router.post("/projects/{project_id}/preview-tts")
async def preview_tts(project_id: str, req: PreviewRequest, authorization: str = Header(None)):
    import edge_tts
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    target_lang = project.get("target_language", "km") if project else "km"
    
    voice = get_edge_voice(target_lang, req.gender)
    rate = f"+{req.speed}%" if req.speed >= 0 else f"{req.speed}%"
    
    tts_path = os.path.join(tempfile.gettempdir(), f"preview_{uuid.uuid4().hex}.mp3")
    try:
        communicate = edge_tts.Communicate(req.text, voice=voice, rate=rate)
        await communicate.save(tts_path)
        with open(tts_path, "rb") as f:
            audio_data = f.read()
        return Response(content=audio_data, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tts_path):
            os.unlink(tts_path)


class AutoSyncRequest(BaseModel):
    max_speed: float = 1.8   # never speed a line beyond this (keeps it intelligible)
    min_speed: float = 1.0   # 1.0 = never slow a short line down; set < 1 to allow slow-down
    headroom: float = 0.97   # use 97% of the slot so a line doesn't butt right up to the next
    use_gap: bool = True     # let a line use the silent gap before the next line starts


@api_router.post("/projects/{project_id}/auto-sync-timing")
async def auto_sync_timing(project_id: str, req: Optional[AutoSyncRequest] = None, authorization: str = Header(None)):
    """Opt-in timing sync. Measures each line's natural spoken length with FREE
    Edge TTS, then writes the per-segment `speed` slider so the dubbed line fits
    its time slot (the gap up to the next line). Non-destructive: it only fills
    the editable speed sliders — the user still reviews/tweaks, then regenerates."""
    import edge_tts
    from pydub import AudioSegment
    if req is None:
        req = AutoSyncRequest()
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    segments = project.get("segments", [])
    if not segments:
        raise HTTPException(status_code=400, detail="No segments to sync")
    n = len(segments)
    if n > 400:
        raise HTTPException(status_code=400, detail="Too many segments for inline auto-sync (max 400)")
    target_lang = project.get("target_language", "km")

    max_speed = max(1.0, min(3.0, float(req.max_speed or 1.8)))
    min_speed = max(0.5, min(1.0, float(req.min_speed or 1.0)))
    headroom = max(0.5, min(1.0, float(req.headroom or 0.97)))

    sem = asyncio.Semaphore(8)

    async def measure(i):
        seg = segments[i]
        text = (seg.get("translated") or "").strip()
        start = float(seg.get("start", 0) or 0)
        end = float(seg.get("end", 0) or 0)
        own_ms = max(0, int(round((end - start) * 1000)))
        if req.use_gap and i + 1 < n:
            nxt = float(segments[i + 1].get("start", 0) or 0)
            avail_ms = max(own_ms, int(round((nxt - start) * 1000)))
        else:
            avail_ms = own_ms
        out = {"index": i, "available_ms": avail_ms, "natural_ms": 0, "speed": 1.0, "skipped": False}
        if not text or avail_ms <= 0:
            out["skipped"] = True
            return out
        gender = seg.get("gender", "female")
        try:
            edge_voice = get_edge_voice(target_lang, gender)
        except Exception:
            edge_voice = get_edge_voice(target_lang, "female")
        path = os.path.join(tempfile.gettempdir(), f"sync_{uuid.uuid4().hex}.mp3")
        try:
            async with sem:
                comm = edge_tts.Communicate(text, voice=edge_voice)
                await comm.save(path)
            natural_ms = len(AudioSegment.from_file(path))
        except Exception as e:
            logger.warning(f"auto-sync: measure failed for segment {i}: {str(e)[:120]}")
            out["skipped"] = True
            return out
        finally:
            if os.path.exists(path):
                try:
                    os.unlink(path)
                except OSError:
                    pass
        target_ms = max(1, int(avail_ms * headroom))
        speed = natural_ms / target_ms
        # Snap to 0.1 steps so the value matches the editor's speed dropdown options.
        speed = round(max(min_speed, min(max_speed, speed)), 1)
        out["natural_ms"] = natural_ms
        out["speed"] = speed
        return out

    results = await asyncio.gather(*[measure(i) for i in range(n)])

    adjusted = 0
    sped_up = 0
    for r in results:
        if r["skipped"]:
            continue
        idx = r["index"]
        new_speed = r["speed"]
        try:
            old_speed = float(segments[idx].get("speed", 1.0) or 1.0)
        except (TypeError, ValueError):
            old_speed = 1.0
        segments[idx]["speed"] = new_speed
        if abs(new_speed - old_speed) >= 0.02:
            adjusted += 1
        if new_speed > 1.01:
            sped_up += 1

    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {"segments": segments, "audio_mix_dirty": True,
                  "updated_at": datetime.now(timezone.utc).isoformat()}},
    )

    return {
        "status": "ok",
        "total_segments": n,
        "adjusted": adjusted,
        "sped_up": sped_up,
        "segments": segments,
        "details": [
            {"index": r["index"], "natural_ms": r["natural_ms"],
             "available_ms": r["available_ms"], "speed": r["speed"]}
            for r in results if not r["skipped"]
        ],
    }


# Generate timestamp-aligned audio

# ── Async regenerate job store ────────────────────────────────────────────
# Long-running VoxCPM cloning (openbmb/VoxCPM-Demo on HF ZeroGPU)
# can take 60–120 s, exceeding the 60 s default Kubernetes ingress timeout.
# We expose an async variant that starts the job in a background task and
# lets the frontend poll for completion, sidestepping the proxy timeout.
# Keys: job_id (uuid). Values: dict with status, audio_bytes, provider, error, etc.
_regen_jobs: dict = {}
_REGEN_JOB_TTL_SECS = 1800  # purge finished jobs after 30 min


def _purge_old_regen_jobs():
    now = time.time()
    stale = [jid for jid, j in _regen_jobs.items()
             if (j.get("finished_at") and now - j["finished_at"] > _REGEN_JOB_TTL_SECS)]
    for jid in stale:
        _regen_jobs.pop(jid, None)


@api_router.post("/projects/{project_id}/regenerate-segment/{segment_idx}")
async def regenerate_segment_audio(project_id: str, segment_idx: int, speed: int = Query(0), raw: bool = Query(False), authorization: str = Header(None)):
    """Regenerate TTS audio for a single segment after text edit.

    - raw=False (default): speeds up the audio to fit the segment's time slot
      and saves to segment.audio_path (for final video render).
    - raw=True: returns the UNFITTED Gemini/Edge audio for preview purposes only;
      no DB write, no speed adjustment. Use this for the canvas "Preview" button.
    """
    import io
    from pydub import AudioSegment
    import edge_tts

    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    
    segments = project.get("segments", [])
    if segment_idx < 0 or segment_idx >= len(segments):
        raise HTTPException(status_code=400, detail="Invalid segment index")
    
    seg = segments[segment_idx]
    if not seg.get("translated"):
        raise HTTPException(status_code=400, detail="No translation text")

    actors = project.get("actors", [])
    target_lang = project.get("target_language", "km")
    speaker = seg.get("speaker", "")
    seg_gender = seg.get("gender", "female")
    seg_speed = float(seg.get("speed", "1.0"))
    seg_duration_ms = int((seg.get("end", 0) - seg.get("start", 0)) * 1000)

    # Find actor config
    actor = next((a for a in actors if a.get("speaker") == speaker or a.get("id") == speaker), None)
    if actor:
        seg_gender = actor.get("gender", seg_gender)

    # Per-segment voice override beats the actor's voice. Build a synthetic "virtual_actor"
    # from the override so the downstream provider branches work unchanged.
    override = seg.get("voice_override")
    if override and isinstance(override, dict):
        vp = override.get("provider", "edge")
        virtual = dict(actor) if actor else {"id": speaker}
        virtual["tts_provider"] = vp
        # clear all provider-specific fields then set just the override
        for k in ("voice", "gcloud_voice", "gcloud_language", "gemini_voice", "kiri_voice", "kiri_clone_id", "kiri_clone_jwt"):
            virtual[k] = None
        if vp == "edge":
            virtual["voice"] = override.get("voice")
        elif vp == "gcloud":
            virtual["gcloud_voice"] = override.get("gcloud_voice")
            virtual["gcloud_language"] = override.get("gcloud_language")
        elif vp == "gemini":
            virtual["gemini_voice"] = override.get("gemini_voice")
        elif vp == "kiri":
            if override.get("kiri_clone_id"):
                virtual["kiri_clone_id"] = override.get("kiri_clone_id")
                virtual["kiri_clone_jwt"] = override.get("kiri_clone_jwt")
            else:
                virtual["kiri_voice"] = override.get("kiri_voice")
        elif vp == "voxcpm":
            # Per-segment VoxCPM clone: the override carries the uploaded reference
            # audio path. Use it as-is (overriding any actor-level reference) so the
            # user's chosen clone voice actually drives the output instead of falling
            # back to the actor's auto-extracted reference (or no reference at all,
            # which would make VoxCPM use its default voice — what the user reported).
            if override.get("voxcpm_reference_audio") is not None:
                virtual["voxcpm_reference_audio"] = override.get("voxcpm_reference_audio")
            if override.get("voxcpm_instruction") is not None:
                virtual["voxcpm_instruction"] = override.get("voxcpm_instruction")
            if override.get("voxcpm_cfg") is not None:
                virtual["voxcpm_cfg"] = override.get("voxcpm_cfg")
        actor = virtual

    # Infer provider robustly: explicit tts_provider wins, else presence of fields
    if actor:
        _p = actor.get("tts_provider")
        if _p in ("gemini", "gcloud", "edge", "kiri", "voxcpm"):
            provider = _p
        elif actor.get("kiri_voice"):
            provider = "kiri"
        elif actor.get("voxcpm_instruction") is not None:
            provider = "voxcpm"
        elif actor.get("gemini_voice"):
            provider = "gemini"
        elif actor.get("gcloud_voice"):
            provider = "gcloud"
        else:
            provider = "edge"
    else:
        provider = "edge"
    audio_seg = None
    used_provider = None
    kiri_clone_error = None  # remember failure reason to surface to user

    # Try Kiri TTS (Khmer-native — best Khmer quality)
    if provider == "kiri" and actor:
        # Voice clones use OAuth JWT; standard voices use API key
        clone_id = actor.get("kiri_clone_id")
        clone_jwt = actor.get("kiri_clone_jwt")
        if clone_id and clone_jwt:
            try:
                audio_bytes = await synthesize_kiri_clone(text=seg["translated"], voice_clone_id=int(clone_id), jwt=clone_jwt)
                audio_seg = AudioSegment.from_file(io.BytesIO(audio_bytes))
                audio_seg = normalize_tts_loudness(audio_seg)
                # Enforce user's canvas speed (Kiri ignores speed param natively)
                audio_seg = apply_canvas_speed(audio_seg, seg_speed)
                used_provider = "kiri_clone"
            except Exception as e:
                kiri_clone_error = str(e)[:200]
                logger.warning(f"Kiri CLONE failed for segment {segment_idx}: {kiri_clone_error}")
                # DO NOT silently fall back — the user EXPLICITLY chose their clone voice,
                # so delivering Edge/Gemini instead would be misleading. Raise a clear
                # error so the user can fix it (re-login to Kiri, refresh JWT, etc.).
                hint = "Kiri clone failed. Your JWT may be expired — re-connect KiriTTS in the Voice picker."
                raise HTTPException(status_code=502, detail=f"{hint} ({kiri_clone_error})")
        elif KIRI_TTS_API_KEY and actor.get("kiri_voice"):
            try:
                audio_bytes = await synthesize_kiri_tts(text=seg["translated"], voice_name=actor["kiri_voice"])
                audio_seg = AudioSegment.from_file(io.BytesIO(audio_bytes))
                audio_seg = normalize_tts_loudness(audio_seg)
                # Enforce user's canvas speed (Kiri ignores speed param natively)
                audio_seg = apply_canvas_speed(audio_seg, seg_speed)
                used_provider = "kiri_standard"
            except Exception as e:
                logger.warning(f"Kiri TTS failed for segment {segment_idx}, will try Gemini/Edge: {str(e)[:150]}")

    # Try VoxCPM2 TTS
    if audio_seg is None and provider == "voxcpm" and actor:
        try:
            vox_instruction = build_voxcpm_instruction(actor, seg)
            vox_ref = actor.get("voxcpm_reference_audio")
            vox_ref_path = None
            if vox_ref:
                vox_ref_path = os.path.join(str(LOCAL_STORAGE_DIR), vox_ref) if not os.path.isabs(vox_ref) else vox_ref
                if not os.path.exists(vox_ref_path):
                    vox_ref_path = None
            # If still no reference audio → auto-extract one from the source video
            # using the actor's longest segment. This lets VoxCPM clone the
            # actor's voice without the user uploading anything manually.
            if not vox_ref_path:
                vox_ref_path = await ensure_actor_voxcpm_reference(project, actor, segments)
            line_ref, line_text = await line_emotion_reference(project, seg, vox_ref_path)
            audio_bytes = await synthesize_voxcpm(
                text=seg["translated"],
                control_instruction=vox_instruction,
                reference_audio_path=line_ref,
                cfg_value=float(actor.get("voxcpm_cfg", 2.0)),
                reference_text=line_text,
                style_tag=voxpocket_style_for(actor, seg),
            )
            audio_seg = AudioSegment.from_file(io.BytesIO(audio_bytes))
            audio_seg = normalize_tts_loudness(audio_seg)
            # Apply user's canvas speed (VoxCPM2 doesn't accept speed natively)
            audio_seg = apply_canvas_speed(audio_seg, seg_speed)
            # Auto-extend segment to match clone voice duration (no word loss)
            audio_ms = len(audio_seg)
            if audio_ms > seg_duration_ms and seg_duration_ms > 0:
                new_end = seg.get("start", 0) + (audio_ms / 1000.0)
                segments[segment_idx]["end"] = round(new_end, 2)
                logger.info(f"VoxCPM2 auto-extend segment {segment_idx} end to {new_end:.2f}s")
            used_provider = "voxcpm"
        except Exception as e:
            voxcpm_error = str(e)[:200]
            logger.warning(f"VoxCPM2 failed for segment {segment_idx}: {voxcpm_error}")
            # USER POLICY: clone voice must NOT silently fall back to Edge TTS.
            # If a reference audio was uploaded, use it directly as the segment audio
            # (so the user still hears their own voice, not a robot replacement).
            # Otherwise raise a clear error.
            if vox_ref_path and os.path.exists(vox_ref_path):
                try:
                    audio_seg = AudioSegment.from_file(vox_ref_path)
                    audio_seg = normalize_tts_loudness(audio_seg)
                    audio_seg = apply_canvas_speed(audio_seg, seg_speed)
                    used_provider = "voxcpm_reference_fallback"
                    logger.info(f"VoxCPM2 failed → using uploaded reference audio for segment {segment_idx}")
                except Exception as ref_err:
                    raise HTTPException(
                        status_code=502,
                        detail=f"VoxCPM2 clone failed and uploaded reference audio could not be loaded. VoxCPM error: {voxcpm_error} | Reference error: {str(ref_err)[:150]}",
                    )
            else:
                # Last-resort fallback: extract this segment's own audio clip from the
                # source video and play that. The user hears their original (untranslated)
                # voice for this segment, which is far better than a 502 error.
                try:
                    if project.get("original_file_path"):
                        seg_start = float(seg.get("start", 0) or 0)
                        seg_end = float(seg.get("end", 0) or 0)
                        seg_dur = max(seg_end - seg_start, 0.1)
                        # Pull source video/audio bytes from storage and run ffmpeg
                        from io import BytesIO
                        src_bytes, _ = get_object(project["original_file_path"])
                        tmp_src = os.path.join(tempfile.gettempdir(), f"src_{project_id}_{uuid.uuid4().hex[:6]}")
                        tmp_out = tmp_src + "_seg.wav"
                        with open(tmp_src, "wb") as f:
                            f.write(src_bytes)
                        ffmpeg_cmd = [
                            "ffmpeg", "-y", "-loglevel", "error",
                            "-ss", f"{seg_start:.3f}", "-i", tmp_src,
                            "-t", f"{seg_dur:.3f}",
                            "-vn", "-ac", "2", "-ar", "44100",
                            tmp_out,
                        ]
                        subprocess.run(ffmpeg_cmd, capture_output=True, timeout=30)
                        if os.path.exists(tmp_out) and os.path.getsize(tmp_out) > 0:
                            audio_seg = AudioSegment.from_file(tmp_out)
                            audio_seg = normalize_tts_loudness(audio_seg)
                            audio_seg = apply_canvas_speed(audio_seg, seg_speed)
                            used_provider = "voxcpm_source_clip_fallback"
                            logger.info(f"VoxCPM2 failed → using source-video clip [{seg_start:.2f}s–{seg_end:.2f}s] for segment {segment_idx}")
                            try:
                                os.unlink(tmp_src); os.unlink(tmp_out)
                            except Exception:
                                pass
                        else:
                            try: os.unlink(tmp_src)
                            except Exception: pass
                            raise Exception("ffmpeg produced empty clip")
                    else:
                        raise Exception("Project has no source media")
                except Exception as src_err:
                    raise HTTPException(
                        status_code=502,
                        detail=(
                            f"VoxCPM2 voice cloning failed and no fallback was available. "
                            f"Upload a reference audio for this actor (actor settings → VoxCPM clone → Upload reference) "
                            f"or wait for the daily HuggingFace ZeroGPU quota to reset. "
                            f"VoxCPM error: {voxcpm_error} | Source-clip fallback error: {str(src_err)[:120]}"
                        ),
                    )

    # Try Gemini TTS
    if audio_seg is None and provider == "gemini" and GEMINI_TTS_API_KEY and actor and actor.get("gemini_voice"):
        mods = {
            "speed": actor.get("gemini_speed", "normal"),
            "pitch": actor.get("gemini_pitch", "normal"),
            "emotion": actor.get("gemini_emotion", "neutral"),
        }
        tags = []
        # Per-segment delivery style (drama, movie, horror, whisper, etc.) — highest priority
        seg_style_tag = _style_tag_for_segment(seg)
        if seg_style_tag:
            tags.append(seg_style_tag)
        if mods["emotion"] != "neutral":
            tags.append(mods["emotion"])
        if seg_speed != 1.0:
            speed_label = "very slowly" if seg_speed <= 0.5 else "slowly" if seg_speed < 1.0 else "quickly" if seg_speed <= 1.5 else "very quickly"
            tags.append(f"speaking {speed_label}")
        elif mods["speed"] != "normal":
            tags.append(f"speaking {mods['speed']}")
        if mods["pitch"] != "normal":
            tags.append(f"{mods['pitch']} pitch")
        tagged_text = seg["translated"]
        if tags:
            tagged_text = f"[{', '.join(tags)}] {tagged_text}"
        try:
            audio_bytes = await synthesize_gemini_tts(text=tagged_text, voice_name=actor["gemini_voice"])
            audio_seg = AudioSegment.from_file(io.BytesIO(audio_bytes), format="wav")
            # Gemini outputs 4-8 dB louder than Edge — normalize so voices don't blast the viewer
            audio_seg = normalize_tts_loudness(audio_seg)
            used_provider = "gemini"
        except Exception as e:
            logger.warning(f"Gemini TTS failed for segment {segment_idx}, falling back to Edge: {str(e)[:100]}")

    # Fallback to Edge TTS or MMS TTS or KLEA TTS
    if audio_seg is None:
        voice_id = actor.get("voice") if actor else None
        tts_path = os.path.join(tempfile.gettempdir(), f"regen_{uuid.uuid4().hex}")
        edge_rate = int((seg_speed - 1.0) * 100) + speed
        
        if is_mms_voice(voice_id):
            tts_path += ".wav"
            mms_speed = (seg_speed + (speed / 100.0)) * 1.0  # MMS normal speed
            generate_mms_tts(seg["translated"], tts_path, speed=max(0.5, mms_speed), female=is_mms_female(voice_id))
            audio_seg = AudioSegment.from_file(tts_path)
            used_provider = "mms"
        else:
            tts_path += ".mp3"
            edge_voice = get_edge_voice(target_lang, seg_gender, None if is_mms_voice(voice_id) else voice_id)
            communicate = edge_tts.Communicate(seg["translated"], voice=edge_voice, rate=f"+{edge_rate}%" if edge_rate >= 0 else f"{edge_rate}%")
            await communicate.save(tts_path)
            audio_seg = AudioSegment.from_file(tts_path)
            used_provider = "edge"
        os.unlink(tts_path)

    # Clone voices (VoxCPM / Kiri clone / source-clip fallback) keep their full
    # natural duration — the segment end is auto-extended above so the timeline
    # has room. Trimming here would chop off the tail of Khmer sentences.
    is_clone_provider = used_provider in (
        "voxcpm", "voxcpm_reference_fallback", "voxcpm_source_clip_fallback", "kiri_clone"
    )
    if seg_duration_ms > 0 and not raw and not is_clone_provider:
        # Non-clone providers (Edge / MMS / Gemini / Google / Kiri standard) →
        # trim to slot to keep timing in sync with the source.
        audio_seg = trim_to_duration(audio_seg, seg_duration_ms)
    elif is_clone_provider and not raw:
        # Make sure the segment's end reflects the FINAL audio length (it may
        # have changed after canvas-speed / volume tweaks below would be a
        # no-op for length, but we recompute defensively).
        audio_ms = len(audio_seg)
        if audio_ms > seg_duration_ms and seg_duration_ms > 0:
            new_end = seg.get("start", 0) + (audio_ms / 1000.0)
            segments[segment_idx]["end"] = round(new_end, 2)

    # Apply voice filter/character effect (telephone, robot, teenager, giant, etc.)
    seg_effect = str(seg.get("effect") or "").strip()
    if seg_effect and seg_effect != "original":
        audio_seg = apply_voice_effect(audio_seg, seg_effect)

    # Apply per-segment volume override (0.3 - 1.5 typical; cap to ±12dB)
    vol = seg.get("volume")
    if vol is not None:
        try:
            v = float(vol)
            if v > 0 and abs(v - 1.0) > 0.01:
                import math as _m
                gain_db = 20.0 * _m.log10(max(0.05, min(3.0, v)))
                gain_db = max(-20.0, min(12.0, gain_db))
                audio_seg = audio_seg + gain_db
        except (ValueError, TypeError):
            pass

    # Export and return as audio file
    buf = io.BytesIO()
    audio_seg.export(buf, format="mp3")
    buf.seek(0)

    # Raw preview: stream back without DB write
    if raw:
        return StreamingResponse(
            buf,
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": "inline; filename=preview.mp3",
                "X-Voice-Provider": used_provider or "unknown",
            },
        )

    # Save to segment's audio cache
    audio_filename = f"seg_audio_{project_id}_{segment_idx}_{uuid.uuid4().hex[:6]}.mp3"
    audio_path = os.path.join(str(LOCAL_STORAGE_DIR), audio_filename)
    with open(audio_path, "wb") as f:
        f.write(buf.getvalue())
    
    # Update segment with audio path + extended end time
    segments[segment_idx]["audio_path"] = audio_filename
    update_fields = {f"segments.{segment_idx}.audio_path": audio_filename, "audio_mix_dirty": True, "updated_at": datetime.now(timezone.utc).isoformat()}
    if used_provider in ("voxcpm", "voxcpm_reference_fallback", "voxcpm_source_clip_fallback", "kiri_clone"):
        update_fields[f"segments.{segment_idx}.end"] = segments[segment_idx].get("end", 0)
    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": update_fields}
    )

    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="audio/mpeg",
        headers={
            "Content-Disposition": f"inline; filename={audio_filename}",
            "X-Voice-Provider": used_provider or "unknown",
            "Access-Control-Expose-Headers": "X-Voice-Provider",
        },
    )


# ─────────────────────────────────────────────────────────────────────────
# Async variant: kick off the same regenerate work as a background task and
# let the client poll for completion. This avoids the K8s ingress 60-s
# proxy timeout that hits long VoxCPM Khmer cloning calls (~60–120 s).
# ─────────────────────────────────────────────────────────────────────────

async def _run_regen_job_bg(job_id: str, project_id: str, segment_idx: int, speed: int, raw: bool, authorization: str):
    """Background worker that calls the existing regenerate logic and stashes
    the resulting audio bytes (and provider tag) in `_regen_jobs[job_id]`."""
    try:
        # Reuse the sync endpoint logic by calling it directly. Its return
        # value is a StreamingResponse — we drain its iterator to get bytes.
        resp = await regenerate_segment_audio(
            project_id=project_id, segment_idx=segment_idx,
            speed=speed, raw=raw, authorization=authorization,
        )
        # StreamingResponse exposes .body_iterator; fall back to .body for
        # plain Response objects.
        chunks = []
        provider = resp.headers.get("X-Voice-Provider", "unknown") if hasattr(resp, "headers") else "unknown"
        if hasattr(resp, "body_iterator"):
            async for c in resp.body_iterator:
                if isinstance(c, str):
                    c = c.encode()
                chunks.append(c)
        elif hasattr(resp, "body"):
            chunks.append(resp.body)
        audio_bytes = b"".join(chunks)
        _regen_jobs[job_id].update({
            "status": "done",
            "finished_at": time.time(),
            "audio_bytes": audio_bytes,
            "provider": provider,
        })
        logger.info(f"Async regen job {job_id} done — {len(audio_bytes)} bytes (provider={provider})")
    except HTTPException as he:
        _regen_jobs[job_id].update({
            "status": "failed",
            "finished_at": time.time(),
            "error": str(he.detail),
            "status_code": he.status_code,
        })
        logger.warning(f"Async regen job {job_id} failed: {he.status_code} {str(he.detail)[:200]}")
    except Exception as e:
        _regen_jobs[job_id].update({
            "status": "failed",
            "finished_at": time.time(),
            "error": str(e),
            "status_code": 500,
        })
        logger.exception(f"Async regen job {job_id} crashed: {e}")
    finally:
        _purge_old_regen_jobs()


@api_router.post("/projects/{project_id}/regenerate-segment-async/{segment_idx}")
async def regenerate_segment_audio_async(
    project_id: str, segment_idx: int,
    speed: int = Query(0), raw: bool = Query(False),
    authorization: str = Header(None),
):
    """Start a regenerate job in background. Returns {job_id} immediately so
    the client can poll. Use this for slow paths (VoxCPM Khmer cloning)."""
    user = await get_current_user(authorization)
    # Light pre-validation so obvious 4xx surfaces immediately
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    segments = project.get("segments", [])
    if segment_idx < 0 or segment_idx >= len(segments):
        raise HTTPException(status_code=400, detail="Invalid segment index")

    job_id = uuid.uuid4().hex
    _regen_jobs[job_id] = {
        "status": "in_progress",
        "started_at": time.time(),
        "user_id": user.user_id,
        "project_id": project_id,
        "segment_idx": segment_idx,
    }
    asyncio.create_task(_run_regen_job_bg(job_id, project_id, segment_idx, speed, raw, authorization))
    logger.info(f"Async regen job {job_id} queued for project={project_id} seg={segment_idx}")
    return {"job_id": job_id, "status": "in_progress"}


@api_router.get("/regenerate-job/{job_id}")
async def regenerate_job_status(job_id: str, authorization: str = Header(None)):
    """Poll an async regenerate job. While in progress returns JSON; when
    done streams the audio back; when failed returns an HTTPException."""
    user = await get_current_user(authorization)
    job = _regen_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found or expired")
    if job.get("user_id") != user.user_id:
        raise HTTPException(status_code=403, detail="Job does not belong to you")
    status = job.get("status", "in_progress")
    if status == "in_progress":
        return {
            "status": "in_progress",
            "elapsed_secs": round(time.time() - job.get("started_at", time.time()), 1),
        }
    if status == "failed":
        # Mark consumed and surface error
        sc = job.get("status_code", 502)
        err = job.get("error", "VoxCPM2 regenerate failed")
        raise HTTPException(status_code=sc, detail=err)
    # status == "done" → stream audio bytes
    audio_bytes = job.get("audio_bytes") or b""
    provider = job.get("provider", "unknown")
    if not audio_bytes:
        raise HTTPException(status_code=500, detail="Job marked done but no audio data found")
    return StreamingResponse(
        io.BytesIO(audio_bytes),
        media_type="audio/mpeg",
        headers={
            "Content-Disposition": "inline; filename=regenerated.mp3",
            "X-Voice-Provider": provider,
            "Access-Control-Expose-Headers": "X-Voice-Provider",
        },
    )


@api_router.post("/projects/{project_id}/actors/{actor_id}/reset-clone-reference")
async def reset_actor_clone_reference(project_id: str, actor_id: str, authorization: str = Header(None)):
    """Clear the actor's `voxcpm_reference_audio` so the next VoxCPM call
    auto-extracts a fresh reference (using the latest denoised pipeline).
    Also deletes the old reference file from disk to avoid orphans."""
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    actors = project.get("actors", [])
    target = next((a for a in actors if a.get("id") == actor_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Actor not found")
    old_ref = target.get("voxcpm_reference_audio")
    if old_ref:
        # Delete the old auto-extracted file (keep user-uploaded refs untouched on disk)
        old_abs = os.path.join(str(LOCAL_STORAGE_DIR), old_ref) if not os.path.isabs(old_ref) else old_ref
        is_auto = os.path.basename(old_ref).startswith("voxcpm_auto_ref_")
        if is_auto and os.path.exists(old_abs):
            try: os.unlink(old_abs)
            except Exception: pass
    await db.projects.update_one(
        {"project_id": project_id, "actors.id": actor_id},
        {"$unset": {"actors.$.voxcpm_reference_audio": ""}},
    )
    logger.info(f"Cleared VoxCPM clone reference for project={project_id} actor={actor_id}")
    return {"status": "ok", "message": "Clone reference cleared. Next regenerate will auto-extract a fresh denoised reference from the source video."}




@api_router.post("/projects/{project_id}/extract-background")
async def extract_background_endpoint(project_id: str, authorization: str = Header(None)):
    """Extract background audio (remove human voice, keep music/sfx) using Demucs AI. Runs in background."""
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.get("file_type") != "video" or not project.get("original_file_path"):
        raise HTTPException(status_code=400, detail="No video file found")

    # If already extracted, return the file directly
    if project.get("bg_audio_path"):
        bg_path = os.path.join(str(LOCAL_STORAGE_DIR), project["bg_audio_path"])
        if os.path.exists(bg_path):
            with open(bg_path, "rb") as f:
                data = f.read()
            return StreamingResponse(
                io.BytesIO(data),
                media_type="audio/wav",
                headers={"Content-Disposition": f"attachment; filename={project['bg_audio_path']}"}
            )

    # Start background extraction
    import time as _time
    queue_status[project_id] = {"status": "processing", "step": "removing_vocals", "progress": 0, "total": 0, "started_at": _time.time()}
    
    async def _bg_extract():
        try:
            video_data, _ = get_object(project["original_file_path"])
            ext = project.get("original_filename", "video.mp4").split(".")[-1]
            tmp_video = os.path.join(tempfile.gettempdir(), f"extract_{uuid.uuid4().hex}.{ext}")
            with open(tmp_video, "wb") as f:
                f.write(video_data)
            
            # Run in thread executor — Demucs (and the Colab GPU upload) is a
            # blocking call; running it directly in the event loop would freeze
            # all other requests including the frontend's /queue-status poll.
            bg_bytes = await asyncio.get_event_loop().run_in_executor(
                None, _ctx_run(lambda: extract_background_audio(tmp_video, project_id=project_id))
            )
            try: os.unlink(tmp_video)
            except Exception: pass
            
            if bg_bytes:
                bg_filename = f"bg_audio_{project_id}_{uuid.uuid4().hex[:6]}.wav"
                bg_path = os.path.join(str(LOCAL_STORAGE_DIR), bg_filename)
                with open(bg_path, "wb") as f:
                    f.write(bg_bytes)
                await db.projects.update_one(
                    {"project_id": project_id},
                    {"$set": {"bg_audio_path": bg_filename, "updated_at": datetime.now(timezone.utc).isoformat()}}
                )
                queue_status[project_id] = {"status": "done", "step": "done", "bg_ready": True}
                logger.info(f"Background audio extraction complete: {bg_filename}")
            else:
                queue_status[project_id] = {"status": "error", "step": "error"}
        except GpuOfflineError as e:
            logger.warning(f"Background extraction blocked — GPU offline: {e}")
            queue_status[project_id] = {"status": "error", "step": "error", "code": "GPU_OFFLINE", "error": str(e)}
        except Exception as e:
            logger.error(f"Background extraction error: {e}")
            queue_status[project_id] = {"status": "error", "step": "error", "error": str(e)}
    
    asyncio.create_task(_bg_extract())
    return {"status": "processing", "message": "Extracting background audio. Removing human voice with AI..."}

@api_router.get("/projects/{project_id}/bg-audio")
async def get_bg_audio(project_id: str, authorization: str = Header(None)):
    """Download the extracted background audio file."""
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project or not project.get("bg_audio_path"):
        raise HTTPException(status_code=404, detail="Background audio not ready")
    
    bg_path = os.path.join(str(LOCAL_STORAGE_DIR), project["bg_audio_path"])
    if not os.path.exists(bg_path):
        raise HTTPException(status_code=404, detail="Background audio file not found")
    
    with open(bg_path, "rb") as f:
        data = f.read()
    return StreamingResponse(
        io.BytesIO(data),
        media_type="audio/wav",
        headers={"Content-Disposition": f"attachment; filename={project['bg_audio_path']}"}
    )


@api_router.post("/projects/{project_id}/generate-audio-segments")
async def generate_audio_segments(project_id: str, speed: int = Query(2), bg_volume: int = Query(0), voice_volume: int = Query(100), voice_duck: bool = Query(True), studio_polish: bool = Query(False), force_regen: bool = Query(False), authorization: str = Header(None)):
    import time
    import io
    from pydub import AudioSegment

    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    segments = project.get("segments", [])
    if not segments:
        raise HTTPException(status_code=400, detail="No segments")

    # Idempotency: if a generation task is already running for this project,
    # don't start another one. This prevents parallel Demucs runs / duplicate
    # output files when a user accidentally clicks the button twice.
    if project.get("status") == "generating_audio":
        return {"status": "processing", "message": "Audio generation already running. Please wait for it to finish."}

    # ALWAYS run in background for Generate Audio — Demucs/TTS take > 1 minute
    # which exceeds the Kubernetes ingress timeout (2 min). Background mode
    # returns 200 immediately and lets the worker finish. Frontend polls
    # /projects/{id}/status for completion.
    if len(segments) > 0:
        asyncio.create_task(_generate_audio_background(project_id, project, segments, speed, user, bg_volume, voice_volume, voice_duck, studio_polish, force_regen))
        # Mark project as processing so UI shows progress
        await db.projects.update_one(
            {"project_id": project_id},
            {"$set": {"status": "generating_audio", "updated_at": datetime.now(timezone.utc).isoformat()}}
        )
        queue_status[project_id] = {"position": 0, "status": "generating_audio", "step": "tts"}
        return {"status": "processing", "message": f"Generating audio for {len(segments)} segments in background. Check progress bar."}

    return await _generate_audio_sync(project_id, project, segments, speed, user, bg_volume, voice_volume, voice_duck, studio_polish, force_regen)

async def _generate_audio_background(project_id, project, segments, speed, user, bg_volume=0, voice_volume=100, voice_duck=True, studio_polish=False, force_regen=False):
    """Background audio generation for long videos or when Demucs is needed."""
    try:
        await _generate_audio_sync(project_id, project, segments, speed, user, bg_volume, voice_volume, voice_duck, studio_polish, force_regen)
        queue_status[project_id] = {"position": 0, "status": "done", "step": "done"}
    except Exception as e:
        logger.error(f"Background audio generation failed: {e}")
        queue_status[project_id] = {"position": 0, "status": "error", "step": "error"}
        await db.projects.update_one(
            {"project_id": project_id},
            {"$set": {"status": "error", "updated_at": datetime.now(timezone.utc).isoformat()}}
        )

async def _generate_audio_sync(project_id, project, segments, speed, user, bg_volume=0, voice_volume=100, voice_duck=True, studio_polish=False, force_regen=False):
    import io
    from pydub import AudioSegment
    import edge_tts

    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {"status": "generating_audio", "updated_at": datetime.now(timezone.utc).isoformat()}}
    )

    try:
        actors = project.get("actors", [])
        actor_voice_map = {a["id"]: a["custom_voice"] for a in actors if a.get("custom_voice")}
        actor_ai_voice_map = {a["id"]: a["voice"] for a in actors if a.get("voice")}
        target_lang = project.get("target_language", "km")

        total_duration_ms = get_media_duration_safe(project)
        has_timestamps = any(seg.get("start", 0) > 0 or seg.get("end", 0) > 0 for seg in segments)
        if not total_duration_ms and has_timestamps:
            last_end = max(seg.get("end", 0) for seg in segments)
            total_duration_ms = int((last_end + 2) * 1000)

        custom_pairs, tts_segments = separate_custom_and_tts_segments(segments, actor_voice_map)

        # Build actor provider map (edge vs gcloud vs gemini vs kiri)
        actor_provider_map = {}
        actor_gcloud_voice_map = {}
        actor_gcloud_lang_map = {}
        actor_gemini_voice_map = {}
        actor_gemini_mods_map = {}
        actor_kiri_voice_map = {}
        for a in actors:
            # Infer provider robustly: explicit tts_provider wins, else use presence of
            # provider-specific fields. This fixes projects created before tts_provider
            # was always set (user picked Gemini voice but DB still had tts_provider=edge).
            explicit_provider = a.get("tts_provider")
            if explicit_provider in ("kiri", "gemini", "gcloud", "edge", "voxcpm"):
                actor_provider_map[a["id"]] = explicit_provider
            elif a.get("kiri_voice"):
                actor_provider_map[a["id"]] = "kiri"
            elif a.get("voxcpm_instruction") is not None:
                actor_provider_map[a["id"]] = "voxcpm"
            elif a.get("gemini_voice"):
                actor_provider_map[a["id"]] = "gemini"
            elif a.get("gcloud_voice"):
                actor_provider_map[a["id"]] = "gcloud"
            else:
                actor_provider_map[a["id"]] = "edge"
            if a.get("gcloud_voice"):
                actor_gcloud_voice_map[a["id"]] = a["gcloud_voice"]
            if a.get("gcloud_language"):
                actor_gcloud_lang_map[a["id"]] = a["gcloud_language"]
            if a.get("gemini_voice"):
                actor_gemini_voice_map[a["id"]] = a["gemini_voice"]
            if a.get("kiri_voice"):
                actor_kiri_voice_map[a["id"]] = a["kiri_voice"]
            actor_gemini_mods_map[a["id"]] = {
                "speed": a.get("gemini_speed", "normal"),
                "pitch": a.get("gemini_pitch", "normal"),
                "emotion": a.get("gemini_emotion", "neutral"),
            }

        # Parallel TTS generation
        import edge_tts
        gemini_quota_exhausted = False
        
        async def generate_single_tts(seg):
            nonlocal gemini_quota_exhausted
            speaker = seg.get("speaker", "")
            seg_gender = seg.get("gender", "female")
            for a in actors:
                if a["id"] == speaker:
                    seg_gender = a.get("gender", seg_gender)
                    break

            provider = actor_provider_map.get(speaker, "edge")
            seg_duration_ms = int((seg.get("end", 0) - seg.get("start", 0)) * 1000)
            seg_speed = float(seg.get("speed", "1.0"))

            # Per-segment override beats actor voice. Build locals that the branches below use.
            ov = seg.get("voice_override")
            ov_clone_id = None
            ov_clone_jwt = None
            ov_kiri_voice = None
            ov_gemini_voice = None
            ov_gcloud_voice = None
            ov_gcloud_lang = None
            ov_edge_voice = None
            ov_voxcpm_ref = None
            ov_voxcpm_instr = None
            ov_voxcpm_cfg = None
            if isinstance(ov, dict):
                provider = ov.get("provider", provider)
                if provider == "kiri":
                    if ov.get("kiri_clone_id"):
                        ov_clone_id = ov.get("kiri_clone_id")
                        ov_clone_jwt = ov.get("kiri_clone_jwt")
                    else:
                        ov_kiri_voice = ov.get("kiri_voice")
                elif provider == "gemini":
                    ov_gemini_voice = ov.get("gemini_voice")
                elif provider == "gcloud":
                    ov_gcloud_voice = ov.get("gcloud_voice")
                    ov_gcloud_lang = ov.get("gcloud_language")
                elif provider == "edge":
                    ov_edge_voice = ov.get("voice")
                elif provider == "voxcpm":
                    # Per-segment VoxCPM clone: override carries the user's uploaded
                    # reference audio path — use it as-is (instead of auto-extracting
                    # from source video) so the cloned voice actually matches the user's pick.
                    ov_voxcpm_ref = ov.get("voxcpm_reference_audio")
                    ov_voxcpm_instr = ov.get("voxcpm_instruction")
                    ov_voxcpm_cfg = ov.get("voxcpm_cfg")

            # Kiri TTS (Khmer-native provider — tried FIRST for kiri-assigned actors)
            if provider == "kiri":
                actor_obj = next((a for a in actors if a.get("id") == speaker), {})
                clone_id = ov_clone_id or actor_obj.get("kiri_clone_id")
                clone_jwt = ov_clone_jwt or actor_obj.get("kiri_clone_jwt")
                if clone_id and clone_jwt:
                    # Voice CLONE path (uses OAuth JWT)
                    for attempt in range(2):
                        try:
                            audio_bytes = await synthesize_kiri_clone(
                                text=seg["translated"],
                                voice_clone_id=int(clone_id),
                                jwt=clone_jwt,
                            )
                            audio_seg = AudioSegment.from_file(io.BytesIO(audio_bytes))
                            audio_seg = normalize_tts_loudness(audio_seg)
                            # Enforce user's canvas speed (Kiri ignores speed param natively)
                            audio_seg = apply_canvas_speed(audio_seg, seg_speed)
                            # Clone voice keeps natural pace — auto-extend segment
                            # end (no trim) so the full Khmer sentence is heard.
                            audio_ms = len(audio_seg)
                            if audio_ms > seg_duration_ms and seg_duration_ms > 0:
                                new_end = seg.get("start", 0) + (audio_ms / 1000.0)
                                seg["end"] = round(new_end, 2)
                                logger.info(f"Kiri CLONE auto-extend segment {seg.get('id','')} end to {new_end:.2f}s (audio {audio_ms}ms > seg {seg_duration_ms}ms)")
                            return (seg, audio_seg)
                        except Exception as e:
                            logger.warning(f"Kiri CLONE attempt {attempt+1}/2 failed: {str(e)[:150]}")
                            if attempt < 1:
                                await asyncio.sleep(2)
                    logger.error("Kiri CLONE failed (JWT may be expired — ask user to re-connect), falling back")
                elif KIRI_TTS_API_KEY and speaker in actor_kiri_voice_map:
                    # Standard voice path (uses API key)
                    for attempt in range(2):
                        try:
                            audio_bytes = await synthesize_kiri_tts(
                                text=seg["translated"],
                                voice_name=ov_kiri_voice or actor_kiri_voice_map.get(speaker),
                            )
                            audio_seg = AudioSegment.from_file(io.BytesIO(audio_bytes))
                            audio_seg = normalize_tts_loudness(audio_seg)
                            # Enforce user's canvas speed (Kiri ignores speed param natively)
                            audio_seg = apply_canvas_speed(audio_seg, seg_speed)
                            if seg_duration_ms > 0:
                                audio_seg = trim_to_duration(audio_seg, seg_duration_ms)
                            return (seg, audio_seg)
                        except Exception as e:
                            logger.warning(f"Kiri TTS attempt {attempt+1}/2 failed: {str(e)[:150]}")
                            if attempt < 1:
                                await asyncio.sleep(2)
                    logger.error("Kiri TTS failed, falling back to Edge TTS")

            # VoxCPM2 TTS (Free, 30 languages, voice cloning)
            if provider == "voxcpm":
                actor_obj = next((a for a in actors if a.get("id") == speaker), {})
                # Per-segment override of the raw instruction text wins as the
                # base; otherwise build a rich instruction (default-warm +
                # actor mood + segment style).
                if ov_voxcpm_instr is not None:
                    # Treat the per-segment override as a custom base, then
                    # still layer the segment style on top so users can keep
                    # their custom direction AND a per-line mood.
                    actor_for_build = dict(actor_obj)
                    actor_for_build["voxcpm_instruction"] = ov_voxcpm_instr
                    vox_instruction = build_voxcpm_instruction(actor_for_build, seg)
                else:
                    vox_instruction = build_voxcpm_instruction(actor_obj, seg)
                # Reference audio: per-segment override wins over actor's reference.
                # This is critical — without it, segments with a per-segment VoxCPM
                # clone voice were silently using either the actor's auto-extracted
                # reference (or no reference, which makes VoxCPM use a default voice).
                vox_ref = ov_voxcpm_ref if ov_voxcpm_ref else actor_obj.get("voxcpm_reference_audio")
                vox_ref_path = None
                if vox_ref:
                    vox_ref_path = os.path.join(str(LOCAL_STORAGE_DIR), vox_ref) if not os.path.isabs(vox_ref) else vox_ref
                    if not os.path.exists(vox_ref_path):
                        vox_ref_path = None
                # Auto-extract a reference clip from the source video if neither the
                # segment override nor the actor has one yet — so VoxCPM cloning works
                # without manual upload.
                if not vox_ref_path and actor_obj:
                    vox_ref_path = await ensure_actor_voxcpm_reference(project, actor_obj, segments)
                vox_cfg = float(ov_voxcpm_cfg) if ov_voxcpm_cfg is not None else float(actor_obj.get("voxcpm_cfg", 2.0))
                try:
                    line_ref, line_text = await line_emotion_reference(project, seg, vox_ref_path)
                    audio_bytes = await synthesize_voxcpm(
                        text=seg["translated"],
                        control_instruction=vox_instruction,
                        reference_audio_path=line_ref,
                        cfg_value=vox_cfg,
                        reference_text=line_text,
                        style_tag=voxpocket_style_for(actor_obj, seg),
                    )
                    audio_seg = AudioSegment.from_file(io.BytesIO(audio_bytes))
                    audio_seg = normalize_tts_loudness(audio_seg)
                    # Apply user's canvas speed (VoxCPM2 doesn't accept speed natively)
                    audio_seg = apply_canvas_speed(audio_seg, seg_speed)
                    # Auto-extend segment duration to match clone voice (no trim, no word loss)
                    audio_ms = len(audio_seg)
                    if audio_ms > seg_duration_ms and seg_duration_ms > 0:
                        new_end = seg.get("start", 0) + (audio_ms / 1000.0)
                        seg["end"] = round(new_end, 2)
                        logger.info(f"VoxCPM2 auto-extend segment {seg.get('id','')} end to {new_end:.2f}s (audio {audio_ms}ms > seg {seg_duration_ms}ms)")
                    return (seg, audio_seg)
                except Exception as e:
                    voxcpm_error = str(e)[:200]
                    # USER POLICY: clone voice must NOT silently fall back to Edge TTS.
                    # If a reference audio is available, insert it directly into the segment
                    # so the user still hears their own/uploaded voice. Otherwise raise.
                    if vox_ref_path and os.path.exists(vox_ref_path):
                        try:
                            ref_audio = AudioSegment.from_file(vox_ref_path)
                            ref_audio = normalize_tts_loudness(ref_audio)
                            ref_audio = apply_canvas_speed(ref_audio, seg_speed)
                            # Fit the reference clip to the segment slot (trim if too long)
                            if seg_duration_ms > 0:
                                ref_audio = trim_to_duration(ref_audio, seg_duration_ms)
                            logger.warning(f"VoxCPM2 failed for {speaker} ({voxcpm_error}) — inserting uploaded reference audio into segment instead of Edge fallback")
                            return (seg, ref_audio)
                        except Exception as ref_err:
                            logger.error(f"VoxCPM2 failed AND reference audio load failed for {speaker}: vox={voxcpm_error}, ref={str(ref_err)[:150]}")
                            raise HTTPException(
                                status_code=502,
                                detail=f"VoxCPM2 clone failed for {speaker} and uploaded reference audio could not be loaded. {voxcpm_error}",
                            )
                    # Last-resort fallback: extract this segment's own audio clip
                    # from the source video so the user hears their original voice
                    # (untranslated) instead of getting a 502 error.
                    try:
                        if project.get("original_file_path"):
                            seg_start = float(seg.get("start", 0) or 0)
                            seg_end = float(seg.get("end", 0) or 0)
                            seg_dur = max(seg_end - seg_start, 0.1)
                            src_bytes, _ = get_object(project["original_file_path"])
                            tmp_src = os.path.join(tempfile.gettempdir(), f"src_{project_id}_{uuid.uuid4().hex[:6]}")
                            tmp_out = tmp_src + "_seg.wav"
                            with open(tmp_src, "wb") as f:
                                f.write(src_bytes)
                            subprocess.run([
                                "ffmpeg", "-y", "-loglevel", "error",
                                "-ss", f"{seg_start:.3f}", "-i", tmp_src,
                                "-t", f"{seg_dur:.3f}",
                                "-vn", "-ac", "2", "-ar", "44100",
                                tmp_out,
                            ], capture_output=True, timeout=30)
                            if os.path.exists(tmp_out) and os.path.getsize(tmp_out) > 0:
                                fb_audio = AudioSegment.from_file(tmp_out)
                                fb_audio = normalize_tts_loudness(fb_audio)
                                fb_audio = apply_canvas_speed(fb_audio, seg_speed)
                                if seg_duration_ms > 0:
                                    fb_audio = trim_to_duration(fb_audio, seg_duration_ms)
                                logger.warning(f"VoxCPM2 failed for {speaker} ({voxcpm_error}) — using source-video clip [{seg_start:.2f}s–{seg_end:.2f}s] as fallback")
                                try: os.unlink(tmp_src); os.unlink(tmp_out)
                                except Exception: pass
                                return (seg, fb_audio)
                            try: os.unlink(tmp_src)
                            except Exception: pass
                    except Exception as src_err:
                        logger.error(f"VoxCPM2 source-clip fallback also failed for {speaker}: {str(src_err)[:150]}")
                    logger.error(f"VoxCPM2 failed for {speaker} and no fallback worked: {voxcpm_error}")
                    raise HTTPException(
                        status_code=502,
                        detail=(
                            f"VoxCPM2 voice cloning failed for actor '{speaker}' and no fallback was available. "
                            f"Upload a reference audio for this actor or wait for the HuggingFace ZeroGPU quota to reset. {voxcpm_error}"
                        ),
                    )

            # Google Cloud TTS
            if provider == "gcloud" and GOOGLE_CLOUD_TTS_API_KEY and (ov_gcloud_voice or speaker in actor_gcloud_voice_map):
                gcloud_voice = ov_gcloud_voice or actor_gcloud_voice_map[speaker]
                gcloud_lang = ov_gcloud_lang or actor_gcloud_lang_map.get(speaker, target_lang)
                for attempt in range(3):
                    try:
                        audio_bytes = await synthesize_gcloud_tts(
                            text=seg["translated"],
                            voice_name=gcloud_voice,
                            language_code=gcloud_lang,
                            speaking_rate=1.0 + (speed / 100.0),
                        )
                        audio_seg = AudioSegment.from_file(io.BytesIO(audio_bytes), format="mp3")
                        if seg_duration_ms > 0:
                            audio_seg = fit_audio_to_duration(audio_seg, seg_duration_ms)
                        return (seg, audio_seg)
                    except Exception as e:
                        logger.warning(f"Google TTS attempt {attempt+1}/3 failed: {e}")
                        if attempt < 2:
                            await asyncio.sleep(1)
                logger.error(f"Google TTS failed after 3 attempts, falling back to Edge TTS")

            # Gemini TTS
            if provider == "gemini" and GEMINI_TTS_API_KEY and (ov_gemini_voice or speaker in actor_gemini_voice_map) and not gemini_quota_exhausted:
                gemini_voice = ov_gemini_voice or actor_gemini_voice_map[speaker]
                mods = actor_gemini_mods_map.get(speaker, {})
                # Build tagged text with voice mods
                tags = []
                # Per-segment delivery style (drama, movie, horror, etc.) overrides actor defaults
                seg_style_tag = _style_tag_for_segment(seg)
                if seg_style_tag:
                    tags.append(seg_style_tag)
                if mods.get("emotion", "neutral") != "neutral":
                    tags.append(mods["emotion"])
                # Per-segment speed overrides actor speed
                if seg_speed != 1.0:
                    speed_label = "very slowly" if seg_speed <= 0.5 else "slowly" if seg_speed < 1.0 else "quickly" if seg_speed <= 1.5 else "very quickly"
                    tags.append(f"speaking {speed_label}")
                elif mods.get("speed", "normal") != "normal":
                    tags.append(f"speaking {mods['speed']}")
                if mods.get("pitch", "normal") != "normal":
                    tags.append(f"{mods['pitch']} pitch")
                tagged_text = seg["translated"]
                if tags:
                    tagged_text = f"[{', '.join(tags)}] {tagged_text}"
                for attempt in range(2):
                    try:
                        audio_bytes = await synthesize_gemini_tts(
                            text=tagged_text,
                            voice_name=gemini_voice,
                        )
                        audio_seg = AudioSegment.from_file(io.BytesIO(audio_bytes), format="wav")
                        # Normalize Gemini loudness to match Edge (Gemini is ~+6 dB louder by default)
                        audio_seg = normalize_tts_loudness(audio_seg)
                        if seg_duration_ms > 0:
                            audio_seg = fit_audio_to_duration(audio_seg, seg_duration_ms)
                        return (seg, audio_seg)
                    except Exception as e:
                        err_str = str(e)
                        logger.warning(f"Gemini TTS attempt {attempt+1}/2 failed: {err_str[:150]}")
                        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "quota" in err_str.lower():
                            if attempt == 0:
                                await asyncio.sleep(15)
                            else:
                                gemini_quota_exhausted = True
                                logger.warning("Gemini quota exhausted, switching all remaining to Edge TTS")
                        elif attempt < 1:
                            await asyncio.sleep(2)
                logger.error(f"Gemini TTS failed, falling back to Edge TTS")

            # Edge TTS or MMS TTS or KLEA TTS (default or fallback)
            voice_id = actor_ai_voice_map.get(speaker)
            
            if is_mms_voice(voice_id):
                # Meta MMS Khmer TTS
                tts_path = os.path.join(tempfile.gettempdir(), f"tts_{uuid.uuid4().hex}.wav")
                try:
                    mms_speed = (seg_speed + (speed / 100.0)) * 1.0  # MMS normal speed
                    generate_mms_tts(seg["translated"], tts_path, speed=max(0.5, mms_speed), female=is_mms_female(voice_id))
                    audio_seg = AudioSegment.from_file(tts_path)
                    os.unlink(tts_path)
                    if seg_duration_ms > 0:
                        audio_seg = fit_audio_to_duration(audio_seg, seg_duration_ms)
                    return (seg, audio_seg)
                except Exception as e:
                    logger.warning(f"MMS TTS failed: {e}, falling back to Edge TTS")
                    if os.path.exists(tts_path):
                        try: os.unlink(tts_path)
                        except Exception: pass
                    voice_id = None  # Reset so Edge TTS uses default voice
            
            # Edge TTS — segment override wins, else actor gender-based default
            edge_voice = ov_edge_voice or get_edge_voice(target_lang, seg_gender, voice_id)
            tts_path = os.path.join(tempfile.gettempdir(), f"tts_{uuid.uuid4().hex}.mp3")
            edge_rate = int((seg_speed - 1.0) * 100) + speed
            for attempt in range(3):
                try:
                    communicate = edge_tts.Communicate(seg["translated"], voice=edge_voice, rate=f"+{edge_rate}%" if edge_rate >= 0 else f"{edge_rate}%")
                    await communicate.save(tts_path)
                    audio_seg = AudioSegment.from_file(tts_path)
                    os.unlink(tts_path)
                    if seg_duration_ms > 0:
                        audio_seg = fit_audio_to_duration(audio_seg, seg_duration_ms)
                    return (seg, audio_seg)
                except Exception as e:
                    logger.warning(f"Edge TTS attempt {attempt+1}/3 failed: {e}")
                    if os.path.exists(tts_path):
                        try:
                            os.unlink(tts_path)
                        except OSError:
                            pass
                    if attempt < 2:
                        await asyncio.sleep(1)
            logger.error(f"Edge TTS failed after 3 attempts for segment {seg.get('id')}")
            return None

        tts_pairs = []
        import time as _time
        queue_status[project_id] = {"status": "processing", "step": "generating_audio", "progress": 0, "total": len(tts_segments), "started_at": _time.time()}

        # ── Incremental generation: reuse cached segment audio ──
        cached_pairs = []
        uncached_segments = []
        if force_regen:
            # Force regenerate ALL segments from zero
            uncached_segments = list(tts_segments)
            logger.info(f"Force regen: regenerating all {len(uncached_segments)} segments from zero")
        else:
            for seg in tts_segments:
                cached = seg.get("audio_path")
                if cached:
                    cached_full = os.path.join(str(LOCAL_STORAGE_DIR), cached)
                    if os.path.exists(cached_full):
                        try:
                            cached_audio = AudioSegment.from_file(cached_full)
                            cached_pairs.append((seg, cached_audio))
                            continue
                        except Exception:
                            pass
                uncached_segments.append(seg)

            if cached_pairs:
                logger.info(f"Reusing {len(cached_pairs)} cached segments, generating {len(uncached_segments)} new")
        queue_status[project_id]["total"] = len(uncached_segments)
        queue_status[project_id]["cached"] = len(cached_pairs)
        
        # Check if any uncached actor uses Gemini TTS
        has_gemini = any(actor_provider_map.get(seg.get("speaker"), "edge") == "gemini" for seg in uncached_segments)
        
        if has_gemini:
            # Process one at a time with delay to avoid Gemini rate limits (10/min)
            for idx, seg in enumerate(uncached_segments):
                result = await generate_single_tts(seg)
                if result is not None:
                    tts_pairs.append(result)
                queue_status[project_id]["progress"] = idx + 1
                logger.info(f"TTS segment {idx+1}/{len(uncached_segments)} done")
                if idx < len(uncached_segments) - 1 and actor_provider_map.get(seg.get("speaker"), "edge") == "gemini":
                    await asyncio.sleep(7)
        else:
            # Standard batch processing for Edge/Google Cloud/Kiri
            for i in range(0, len(uncached_segments), TTS_BATCH_SIZE):
                batch = uncached_segments[i:i + TTS_BATCH_SIZE]
                results = await asyncio.gather(*[generate_single_tts(seg) for seg in batch])
                tts_pairs.extend([r for r in results if r is not None])
                queue_status[project_id]["progress"] = min(i + TTS_BATCH_SIZE, len(uncached_segments))
                logger.info(f"TTS batch {i // TTS_BATCH_SIZE + 1}: {len([r for r in results if r])} generated ({queue_status[project_id]['progress']}/{len(uncached_segments)})")

        # Combine cached + new + custom, sort by segment order
        all_pairs = custom_pairs + cached_pairs + tts_pairs
        segment_audio_pairs = sorted(all_pairs, key=lambda p: p[0].get("id", 0))

        if not segment_audio_pairs:
            raise Exception("No audio generated")

        # Apply per-segment voice filter/character effects (telephone, robot, teen, giant, etc.)
        # AND per-segment volume override (0.3 - 1.5) that lets the user tame loud Gemini clips.
        effected_pairs = []
        for seg, audio_seg in segment_audio_pairs:
            eff = str(seg.get("effect") or "").strip()
            if eff and eff != "original":
                audio_seg = apply_voice_effect(audio_seg, eff)
            vol = seg.get("volume")
            if vol is not None:
                try:
                    v = float(vol)
                    if v > 0 and abs(v - 1.0) > 0.01:
                        # Convert linear multiplier → dB gain; cap to ±12 dB for safety
                        import math as _m
                        gain_db = 20.0 * _m.log10(max(0.05, min(3.0, v)))
                        gain_db = max(-20.0, min(12.0, gain_db))
                        audio_seg = audio_seg + gain_db
                except (ValueError, TypeError):
                    pass
            effected_pairs.append((seg, audio_seg))
        segment_audio_pairs = effected_pairs

        combined = mix_audio_timeline(segment_audio_pairs, segments, total_duration_ms, has_timestamps)

        # Apply user-chosen voice volume BEFORE mixing with background
        # voice_volume 100 = unchanged, 80 = -2dB softer, 50 = -6dB softer, 120 = +1.5dB louder
        if voice_volume != 100:
            try:
                import math
                # Convert percent → dB (log scale, perceptually smooth)
                v = max(20, min(200, int(voice_volume)))
                voice_db = 20 * math.log10(v / 100.0)
                # Clamp to a safe, audible range
                voice_db = max(-20.0, min(6.0, voice_db))
                logger.info(f"Adjusting voice volume: {voice_volume}% ({voice_db:+.1f}dB)")
                combined = combined + voice_db
            except Exception as e:
                logger.warning(f"Voice volume adjust failed: {e}")

        # Mix with background audio (original music/sfx) if video project and bg_volume > 0
        if bg_volume > 0 and project.get("file_type") == "video" and project.get("original_file_path"):
            try:
                logger.info(f"Extracting background audio (volume: {bg_volume}%)...")
                video_data, _ = get_object(project["original_file_path"])
                ext = project.get("original_filename", "video.mp4").split(".")[-1]
                tmp_video = os.path.join(tempfile.gettempdir(), f"bg_{uuid.uuid4().hex}.{ext}")
                with open(tmp_video, "wb") as f:
                    f.write(video_data)
                # Run in thread executor — Demucs/Colab is a blocking call;
                # running it on the event loop would freeze the entire backend
                # for the duration of the request (frozen polling, 502s, etc.).
                bg_bytes = await asyncio.get_event_loop().run_in_executor(
                    None, _ctx_run(lambda: extract_background_audio(tmp_video, project_id=project_id))
                )
                effort_track = None
                if bg_bytes and project.get("keep_efforts", True):
                    effort_track = await asyncio.get_event_loop().run_in_executor(
                        None, _ctx_run(lambda: extract_effort_sounds(tmp_video, bg_bytes, segments, len(combined))))
                os.unlink(tmp_video)
                if bg_bytes:
                    # Convert bg_volume (0-100%) to dB reduction
                    # 100% = 0dB (full), 50% = -10dB, 25% = -20dB, 10% = -30dB
                    import math
                    db_reduction = 0 if bg_volume >= 100 else int(-40 * (1 - bg_volume / 100))
                    # Voice-ducking: lower music by -12dB during each speech segment so voice pops
                    duck_ranges = None
                    if voice_duck:
                        duck_ranges = [
                            (float(s.get("start", 0) or 0), float(s.get("end", 0) or 0))
                            for s in segments
                            if (s.get("end", 0) or 0) > (s.get("start", 0) or 0)
                        ]
                    logger.info(f"Mixing background at {bg_volume}% ({db_reduction}dB), duck={'ON' if voice_duck else 'OFF'}...")
                    combined = mix_with_background(combined, bg_bytes, bg_volume=db_reduction,
                                                   duck_segments=duck_ranges, duck_db=-12)
                    logger.info("Background music mixed successfully")
                    if effort_track is not None:
                        combined = combined.overlay(effort_track.set_frame_rate(combined.frame_rate).set_channels(combined.channels))
                        logger.info("Original effort sounds (grunts/breaths) mixed in")
            except Exception as e:
                logger.warning(f"Background audio extraction/mixing failed, continuing without: {e}")

        # Studio polish — final mastering pass on the combined audio.
        # Applies gentle noise reduction, EQ (mud cut + presence boost), glue compression,
        # and a safety limiter — the same chain a professional dubbing studio would use.
        if studio_polish:
            try:
                logger.info("Applying studio polish mastering chain...")
                combined = apply_voice_effect(combined, "studio")
                logger.info("Studio polish applied")
            except Exception as e:
                logger.warning(f"Studio polish failed (continuing without): {e}")

        # Export as MP3 for long videos (WAV would be too large)
        output = io.BytesIO()
        if total_duration_ms > 300000:  # > 5 min → use MP3
            combined.export(output, format="mp3", bitrate="192k")
            audio_ext = "mp3"
            content_type = "audio/mpeg"
        else:
            combined.export(output, format="wav")
            audio_ext = "wav"
            content_type = "audio/wav"
        audio_bytes = output.getvalue()
        logger.info(f"Audio output: {len(audio_bytes) / 1024 / 1024:.1f}MB ({audio_ext})")

        path = f"{APP_NAME}/audio/{user.user_id}/{project_id}/dubbed_{uuid.uuid4().hex}.{audio_ext}"
        # Delete any previous dubbed audio files for this project to keep disk clean
        # (each regen generates a new 30+ MB file → fills disk fast otherwise).
        old_audio = project.get("dubbed_audio_path")
        if old_audio:
            try:
                from pathlib import Path
                p = Path(str(LOCAL_STORAGE_DIR)) / old_audio if not str(old_audio).startswith("/") else Path(old_audio)
                if p.exists() and p.is_file():
                    p.unlink()
            except Exception as _e:
                logger.warning(f"Could not delete old audio {old_audio}: {_e}")
        result = put_object(path, audio_bytes, content_type)
        
        await db.projects.update_one(
            {"project_id": project_id},
            {"$set": {"dubbed_audio_path": result["path"], "segments": segments, "status": "audio_ready", "audio_mix_dirty": False, "updated_at": datetime.now(timezone.utc).isoformat()}}
        )
        return await db.projects.find_one({"project_id": project_id}, {"_id": 0})

    except Exception as e:
        logger.error(f"Audio generation error: {str(e)}")
        await db.projects.update_one(
            {"project_id": project_id},
            {"$set": {"status": "error", "updated_at": datetime.now(timezone.utc).isoformat()}}
        )
        raise HTTPException(status_code=500, detail=str(e))

# Extract audio from YouTube URL
class YoutubeExtractRequest(BaseModel):
    url: str
    actor_id: str = ""

def download_youtube_audio(url: str) -> tuple:
    """Download audio from YouTube URL. Returns (mp3_path, title, duration)."""
    import yt_dlp
    output_path = os.path.join(tempfile.gettempdir(), f"yt_{uuid.uuid4().hex}")
    ydl_opts = {
        'outtmpl': f'{output_path}.%(ext)s',
        'format': 'bestaudio/best',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
        'quiet': True,
        'no_warnings': True,
        'socket_timeout': 30,
        'js_runtimes': {'node': {}},
        'remote_components': {'ejs:github': {}},
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
    mp3_path = f"{output_path}.mp3"
    if not os.path.exists(mp3_path):
        raise FileNotFoundError("Audio extraction failed")
    return mp3_path, info.get('title', 'YouTube Audio'), info.get('duration', 0), output_path

def save_youtube_voice_to_actor(project_id: str, audio_data: bytes, actors: list, actor_id: str) -> str:
    """Save YouTube audio to storage and optionally assign to an actor."""
    storage_path = f"voxidub/{project_id}/yt_voice_{uuid.uuid4().hex[:8]}.mp3"
    put_object(storage_path, audio_data, "audio/mpeg")
    return storage_path

@api_router.post("/projects/{project_id}/youtube-voice")
async def extract_youtube_voice(project_id: str, req: YoutubeExtractRequest, authorization: str = Header(None)):
    import yt_dlp
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    output_path = None
    try:
        mp3_path, title, duration, output_path = download_youtube_audio(req.url)
        with open(mp3_path, "rb") as f:
            audio_data = f.read()
        os.unlink(mp3_path)

        storage_path = save_youtube_voice_to_actor(project_id, audio_data, project.get("actors", []), req.actor_id)

        if req.actor_id:
            actors = project.get("actors", [])
            for a in actors:
                if a["id"] == req.actor_id:
                    a["custom_voice"] = storage_path
                    break
            await db.projects.update_one(
                {"project_id": project_id},
                {"$set": {"actors": actors, "updated_at": datetime.now(timezone.utc).isoformat()}}
            )

        return {
            "path": storage_path,
            "title": title,
            "duration": duration,
            "size": len(audio_data),
            "actor_id": req.actor_id,
        }
    except yt_dlp.utils.DownloadError as e:
        raise HTTPException(status_code=400, detail=f"Cannot download: {str(e)[:100]}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if output_path:
            for ext in ['.mp3', '.m4a', '.webm', '.opus', '.wav']:
                p = f"{output_path}{ext}"
                if os.path.exists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass


def assemble_dubbed_video(project: dict, burn_subs: bool) -> bytes:
    """Assemble the final dubbed video from original video + dubbed audio.
    Returns the output video bytes."""
    video_data, _ = get_object(project["original_file_path"])
    audio_data, _ = get_object(project["dubbed_audio_path"])

    with tempfile.TemporaryDirectory() as temp_dir:
        ext = project["original_filename"].split(".")[-1] if "." in project["original_filename"] else "mp4"
        video_path = os.path.join(temp_dir, f"video.{ext}")
        audio_path = os.path.join(temp_dir, "dubbed_audio.wav")
        output_path = os.path.join(temp_dir, "output.mp4")

        with open(video_path, "wb") as f:
            f.write(video_data)
        with open(audio_path, "wb") as f:
            f.write(audio_data)

        segments = project.get("segments", [])
        if burn_subs and segments:
            srt_content = generate_srt(segments)
            srt_path = os.path.join(temp_dir, "subtitles.srt")
            with open(srt_path, "w", encoding="utf-8") as f:
                f.write(srt_content)
            burn_subtitles_into_video(video_path, srt_path, audio_path, output_path)
        else:
            merge_audio_with_video(video_path, audio_path, output_path)

        with open(output_path, "rb") as f:
            return f.read()

# Generate video with optional burned-in subtitles
@api_router.post("/projects/{project_id}/generate-video")
async def generate_video(project_id: str, burn_subtitles: bool = Query(False), authorization: str = Header(None)):
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.get("file_type") != "video":
        raise HTTPException(status_code=400, detail="Original file is not a video")
    if not project.get("dubbed_audio_path"):
        raise HTTPException(status_code=400, detail="No dubbed audio. Generate audio first.")

    # Idempotency: don't kick off a duplicate task if one is already running
    if project.get("status") in ("generating_audio", "generating_video"):
        return {"status": "processing", "message": "Video generation already running. Please wait."}

    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {"status": "generating_video", "updated_at": datetime.now(timezone.utc).isoformat()}}
    )
    queue_status[project_id] = {"position": 0, "status": "generating_video", "step": "ffmpeg"}

    async def _generate_video_background():
        """Runs ffmpeg merge in background so Kubernetes ingress timeout doesn't 502 us."""
        try:
            loop = asyncio.get_event_loop()
            output_data = await loop.run_in_executor(None, lambda: assemble_dubbed_video(project, burn_subtitles))
            storage_path = f"{APP_NAME}/video/{user.user_id}/{project_id}/dubbed_{uuid.uuid4().hex}.mp4"
            # Delete any previous dubbed video for this project to keep disk clean
            # (each regen produces a 10-50MB file; we only need the latest).
            old_video = project.get("dubbed_video_path")
            if old_video:
                try:
                    from pathlib import Path
                    p = Path(str(LOCAL_STORAGE_DIR)) / old_video if not str(old_video).startswith("/") else Path(old_video)
                    if p.exists() and p.is_file():
                        p.unlink()
                except Exception as _e:
                    logger.warning(f"Could not delete old video {old_video}: {_e}")
            result = put_object(storage_path, output_data, "video/mp4")
            await db.projects.update_one(
                {"project_id": project_id},
                {"$set": {"dubbed_video_path": result["path"], "status": "completed", "updated_at": datetime.now(timezone.utc).isoformat()}}
            )
            queue_status[project_id] = {"position": 0, "status": "done", "step": "done"}
            logger.info(f"Video generation complete: {result['path']}")
        except Exception as e:
            logger.error(f"Video generation error: {str(e)}")
            await db.projects.update_one(
                {"project_id": project_id},
                {"$set": {"status": "error", "updated_at": datetime.now(timezone.utc).isoformat()}}
            )
            queue_status[project_id] = {"position": 0, "status": "error", "step": "error"}

    asyncio.create_task(_generate_video_background())
    return {"status": "processing", "message": "Generating video in background. Check progress bar."}

@api_router.get("/projects/{project_id}/filmstrip")
async def project_filmstrip(project_id: str, count: int = Query(80), auth: str = Query(None), authorization: str = Header(None)):
    """Return a horizontal JPEG sprite of `count` evenly-spaced video frames so
    the editor timeline can show the actors' faces — the user drags voice
    segments to line up with the mouth. Cached on disk per project."""
    auth_header = authorization or (f"Bearer {auth}" if auth else None)
    user = await get_current_user(auth_header)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.get("file_type") != "video" or not project.get("original_file_path"):
        raise HTTPException(status_code=400, detail="No video for filmstrip")
    count = max(10, min(200, count))
    cache_dir = LOCAL_STORAGE_DIR / APP_NAME / "filmstrips" / user.user_id / project_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"strip_{count}.jpg"
    if cache_file.exists() and cache_file.stat().st_size > 1000:
        return Response(content=cache_file.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})
    video_bytes, _ = get_object(project["original_file_path"])
    with tempfile.TemporaryDirectory() as tmp:
        ext = (project.get("original_filename") or "in.mp4").split(".")[-1]
        src = os.path.join(tmp, f"in.{ext}")
        with open(src, "wb") as f:
            f.write(video_bytes)
        dur = get_media_duration(src) or 1.0
        fps = max(0.01, count / dur)
        vf = f"fps={fps:.6f},scale=-1:64,tile={count}x1"
        proc = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-frames:v", "1", "-vf", vf, "-q:v", "4", str(cache_file)],
            capture_output=True
        )
        if not cache_file.exists() or cache_file.stat().st_size < 1000:
            raise HTTPException(status_code=500, detail="Filmstrip generation failed: " + (proc.stderr.decode()[-200:] if proc.stderr else "?"))
    return Response(content=cache_file.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})

# File download
@api_router.get("/files/{path:path}")
async def download_file(path: str, request: Request, authorization: str = Header(None), auth: str = Query(None)):
    """Stream files with HTTP Range support so the browser <video> element
    can seek and load incrementally instead of buffering the entire file
    (a 182MB clip would otherwise force a full blob download per page open)."""
    auth_header = authorization or (f"Bearer {auth}" if auth else None)
    user = await get_current_user(auth_header)
    if user.user_id not in path:
        raise HTTPException(status_code=403, detail="Access denied")

    # Resolve absolute path. We use the LOCAL_STORAGE_DIR for direct file
    # streaming so we can serve byte ranges efficiently.
    from pathlib import Path as _P
    abs_path = _P(str(LOCAL_STORAGE_DIR)) / path
    if not abs_path.exists() or not abs_path.is_file():
        # Local working copy is gone (evicted by the cleanup sweep) — serve
        # straight from cloud storage via a short-lived signed URL. The browser
        # streams from GCS with native HTTP Range support, so <video> seeking
        # and progressive preview still work without using the server's disk.
        if gcs_storage.gcs_enabled() and gcs_storage.exists(path):
            from starlette.responses import RedirectResponse
            return RedirectResponse(url=gcs_storage.signed_url(path), status_code=302)
        # Fall back to the get_object abstraction if cloud isn't configured.
        try:
            data, content_type = get_object(path)
            return Response(content=data, media_type=content_type, headers={"Accept-Ranges": "bytes"})
        except Exception:
            raise HTTPException(status_code=404, detail="File not found")

    # Detect content-type from extension
    import mimetypes as _mt
    content_type, _ = _mt.guess_type(str(abs_path))
    if not content_type:
        content_type = "application/octet-stream"

    file_size = abs_path.stat().st_size
    range_header = request.headers.get("range") or request.headers.get("Range")

    if range_header:
        # Parse "bytes=START-END" — END is optional
        try:
            units, rng = range_header.split("=", 1)
            if units.strip().lower() != "bytes":
                raise ValueError("only bytes ranges supported")
            start_str, _, end_str = rng.partition("-")
            start = int(start_str) if start_str else 0
            end = int(end_str) if end_str else file_size - 1
        except Exception:
            raise HTTPException(status_code=416, detail="Invalid Range header")

        if start >= file_size:
            raise HTTPException(status_code=416, detail="Range out of bounds")
        end = min(end, file_size - 1)
        chunk_size = end - start + 1

        def _iter():
            with open(abs_path, "rb") as fh:
                fh.seek(start)
                remaining = chunk_size
                while remaining > 0:
                    data = fh.read(min(64 * 1024, remaining))
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        return StreamingResponse(
            _iter(), status_code=206, media_type=content_type,
            headers={
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(chunk_size),
                "Cache-Control": "no-cache",
            },
        )

    # No Range — stream the whole file but still advertise Range support
    def _full_iter():
        with open(abs_path, "rb") as fh:
            while True:
                data = fh.read(64 * 1024)
                if not data:
                    break
                yield data

    return StreamingResponse(
        _full_iter(), media_type=content_type,
        headers={
            "Accept-Ranges": "bytes",
            "Content-Length": str(file_size),
            "Cache-Control": "no-cache",
        },
    )

# Quick translate
@api_router.post("/translate")
async def quick_translate(request: TranslateRequest, authorization: str = Header(None)):
    from emergentintegrations.llm.chat import LlmChat, UserMessage
    await get_current_user(authorization)
    target_name = LANGUAGE_NAMES.get(request.target_language, request.target_language)
    chat = make_llm_chat(
        api_key=EMERGENT_LLM_KEY,
        session_id=f"quick_translate_{uuid.uuid4().hex[:8]}",
        system_message=f"You are a professional translator. Translate to {target_name}. Only output the {target_name} translation."
    )
    # Gemini 3.1 Pro — best for Khmer/Asian translation
    chat.with_model("gemini", "gemini-3.1-pro-preview")
    translated = await chat.send_message(UserMessage(text=request.chinese_text))
    return {"original": request.chinese_text, "translated": translated}

# Download SRT subtitle file
@api_router.get("/projects/{project_id}/download-srt")
async def download_srt(project_id: str, authorization: str = Header(None)):
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    segments = project.get("segments", [])
    if not segments:
        raise HTTPException(status_code=400, detail="No segments available")
    srt_content = generate_srt(segments)
    filename = f"{project.get('title', 'subtitles')}_khmer.srt"
    return Response(
        content=srt_content.encode("utf-8"),
        media_type="application/x-subrip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )

# Download dubbed audio as MP3
@api_router.get("/projects/{project_id}/download-mp3")
async def download_mp3(project_id: str, authorization: str = Header(None)):
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if not project.get("dubbed_audio_path"):
        raise HTTPException(status_code=400, detail="No dubbed audio available")
    audio_data, _ = get_object(project["dubbed_audio_path"])
    # Convert WAV to MP3 using ffmpeg
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_tmp:
        wav_tmp.write(audio_data)
        wav_path = wav_tmp.name
    mp3_path = wav_path.replace(".wav", ".mp3")
    try:
        cmd = ["ffmpeg", "-y", "-i", wav_path, "-codec:a", "libmp3lame", "-b:a", "192k", mp3_path]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise Exception(f"FFmpeg error: {result.stderr}")
        with open(mp3_path, "rb") as f:
            mp3_data = f.read()
        filename = f"{project.get('title', 'dubbed')}_khmer.mp3"
        return Response(
            content=mp3_data,
            media_type="audio/mpeg",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'}
        )
    finally:
        for p in [wav_path, mp3_path]:
            if os.path.exists(p):
                os.unlink(p)

# Generate share link
@api_router.post("/projects/{project_id}/share")
async def create_share_link(project_id: str, authorization: str = Header(None)):
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    share_token = project.get("share_token")
    if not share_token:
        share_token = f"share_{uuid.uuid4().hex[:16]}"
        await db.projects.update_one(
            {"project_id": project_id},
            {"$set": {"share_token": share_token, "updated_at": datetime.now(timezone.utc).isoformat()}}
        )
    return {"share_token": share_token}

# Remove share link
@api_router.delete("/projects/{project_id}/share")
async def remove_share_link(project_id: str, authorization: str = Header(None)):
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    await db.projects.update_one(
        {"project_id": project_id},
        {"$set": {"share_token": None, "updated_at": datetime.now(timezone.utc).isoformat()}}
    )
    return {"success": True}

# Public shared project view (no auth needed)
@api_router.get("/shared/{share_token}")
async def get_shared_project(share_token: str):
    project = await db.projects.find_one({"share_token": share_token}, {"_id": 0})
    if not project:
        raise HTTPException(status_code=404, detail="Shared project not found")
    # Return only safe public info
    return {
        "title": project.get("title"),
        "status": project.get("status"),
        "detected_language": project.get("detected_language"),
        "file_type": project.get("file_type"),
        "segments": project.get("segments", []),
        "actors": project.get("actors", []),
        "has_video": bool(project.get("dubbed_video_path")),
        "has_audio": bool(project.get("dubbed_audio_path")),
        "created_at": project.get("created_at"),
    }

# Public file download (no auth, uses share token)
@api_router.get("/shared/{share_token}/video")
async def get_shared_video(share_token: str):
    project = strip_oid(await db.projects.find_one({"share_token": share_token}))
    if not project or not project.get("dubbed_video_path"):
        raise HTTPException(status_code=404, detail="Not found")
    data, content_type = get_object(project["dubbed_video_path"])
    return Response(content=data, media_type=content_type)

@api_router.get("/shared/{share_token}/audio")
async def get_shared_audio(share_token: str):
    project = strip_oid(await db.projects.find_one({"share_token": share_token}))
    if not project or not project.get("dubbed_audio_path"):
        raise HTTPException(status_code=404, detail="Not found")
    data, content_type = get_object(project["dubbed_audio_path"])
    return Response(content=data, media_type=content_type)

@api_router.get("/shared/{share_token}/srt")
async def get_shared_srt(share_token: str):
    project = strip_oid(await db.projects.find_one({"share_token": share_token}))
    if not project:
        raise HTTPException(status_code=404, detail="Not found")
    segments = project.get("segments", [])
    if not segments:
        raise HTTPException(status_code=400, detail="No subtitles")
    srt_content = generate_srt(segments)
    return Response(
        content=srt_content.encode("utf-8"),
        media_type="application/x-subrip",
        headers={"Content-Disposition": f'attachment; filename="{project.get("title", "subtitles")}_khmer.srt"'}
    )

# Queue status endpoint
@api_router.get("/projects/{project_id}/queue-status")
async def get_queue_status(project_id: str, authorization: str = Header(None)):
    user = await get_current_user(authorization)
    project = await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}, {"_id": 0})
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    qs = queue_status.get(project_id, {})
    import time
    elapsed = time.time() - qs.get("started_at", time.time()) if qs.get("started_at") else 0
    progress = qs.get("progress", 0)
    total = qs.get("total", 0)
    eta = 0
    if progress > 0 and total > 0:
        per_item = elapsed / progress
        eta = per_item * (total - progress)
    return {
        "project_id": project_id,
        "status": project.get("status", "created"),
        "queue_status": qs.get("status", "idle"),
        "step": qs.get("step", ""),
        "progress": progress,
        "total": total,
        "elapsed": round(elapsed, 1),
        "eta": round(eta, 1),
        "demucs_chunks": qs.get("demucs_chunks", 0),
        "demucs_duration": qs.get("demucs_duration", 0),
    }

# ===== Edge TTS All Voices (Open Source - All Languages) =====

@api_router.get("/colab-status")
async def colab_status():
    """Probe the optional Colab GPU helper. Used by the editor to show a green
    'GPU connected' badge so the user knows their Combine will be fast."""
    if not COLAB_GPU_URL:
        return {"configured": False, "connected": False}
    try:
        import requests
        headers = {"X-Voxidub-Secret": COLAB_GPU_SECRET} if COLAB_GPU_SECRET else {}
        r = requests.get(f"{COLAB_GPU_URL}/health", headers=headers, timeout=5)
        if r.status_code == 200:
            data = r.json()
            return {"configured": True, "connected": True, "device": data.get("device"), "gpu": data.get("gpu"), "url": COLAB_GPU_URL, "keepalive": _colab_keepalive}
        return {"configured": True, "connected": False, "error": f"HTTP {r.status_code}", "keepalive": _colab_keepalive}
    except Exception as e:
        return {"configured": True, "connected": False, "error": str(e)[:120], "keepalive": _colab_keepalive}


@api_router.get("/edge-voices")
async def list_edge_voices():
    """List ALL available Edge TTS voices (400+ voices, 80+ languages). Cached for 6 hours."""
    import time as _time
    import edge_tts
    
    now = _time.time()
    if _all_edge_voices_cache["data"] and now < _all_edge_voices_cache["expires"]:
        return _all_edge_voices_cache["data"]
    
    try:
        raw_voices = await edge_tts.list_voices()
    except Exception as e:
        logger.error(f"Failed to fetch Edge TTS voices: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch voices")
    
    # Group by language
    lang_map = {}
    for v in raw_voices:
        locale = v.get("Locale", "")
        lang_code = locale.split("-")[0] if locale else "unknown"
        friendly_name = v.get("FriendlyName", v.get("ShortName", ""))
        short_name = v.get("ShortName", "")
        gender = v.get("Gender", "Female")
        
        # Extract display name from FriendlyName (e.g. "Microsoft Server Speech Text to Speech Voice (en-US, GuyNeural)" -> "Guy")
        display = short_name.split("-")[-1].replace("Neural", "") if short_name else friendly_name
        
        if lang_code not in lang_map:
            lang_map[lang_code] = {"locale": locale, "male": [], "female": []}
        
        voice_entry = {
            "id": short_name,
            "name": display,
            "voice": short_name,
            "locale": locale,
        }
        
        if gender == "Male":
            lang_map[lang_code]["male"].append(voice_entry)
        else:
            lang_map[lang_code]["female"].append(voice_entry)
    
    # Sort languages, put popular ones first
    priority_langs = ["km", "en", "zh", "ja", "ko", "th", "vi", "es", "fr", "de", "hi", "id", "pt", "ru", "ar", "it", "ms", "lo", "my", "tl"]
    
    result = []
    seen = set()
    for lc in priority_langs:
        if lc in lang_map:
            result.append({"code": lc, **lang_map[lc]})
            seen.add(lc)
    for lc in sorted(lang_map.keys()):
        if lc not in seen:
            result.append({"code": lc, **lang_map[lc]})
    
    response = {"languages": result, "total_voices": len(raw_voices), "total_languages": len(lang_map)}
    _all_edge_voices_cache["data"] = response
    _all_edge_voices_cache["expires"] = now + 21600  # 6 hours
    return response

class EdgeTTSPreviewReq(BaseModel):
    text: str = "This is a voice preview test."
    voice: str  # Full Edge TTS voice name like "en-US-GuyNeural"

@api_router.post("/edge-tts-preview")
async def preview_edge_voice(req: EdgeTTSPreviewReq):
    """Preview any Edge TTS voice. Returns MP3 audio."""
    import edge_tts
    tts_path = os.path.join(tempfile.gettempdir(), f"edge_preview_{uuid.uuid4().hex}.mp3")
    try:
        communicate = edge_tts.Communicate(req.text, voice=req.voice)
        await communicate.save(tts_path)
        with open(tts_path, "rb") as f:
            audio_data = f.read()
        return Response(content=audio_data, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tts_path):
            os.unlink(tts_path)

# ===== Google Cloud TTS Integration =====

# Cache voices for 1 hour
_gcloud_voices_cache = {"data": None, "expires": 0}

@api_router.get("/gcloud-voices")
async def list_gcloud_voices(language_code: str = Query(None)):
    """List available Google Cloud TTS voices, optionally filtered by language."""
    import time as _time
    if not GOOGLE_CLOUD_TTS_API_KEY:
        raise HTTPException(status_code=400, detail="Google Cloud TTS not configured")

    now = _time.time()
    if _gcloud_voices_cache["data"] and now < _gcloud_voices_cache["expires"]:
        all_voices = _gcloud_voices_cache["data"]
    else:
        params = {"key": GOOGLE_CLOUD_TTS_API_KEY}
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(GOOGLE_TTS_VOICES_URL, params=params)
            if r.status_code != 200:
                raise HTTPException(status_code=r.status_code, detail="Google Cloud API error")
            all_voices = r.json().get("voices", [])
            _gcloud_voices_cache["data"] = all_voices
            _gcloud_voices_cache["expires"] = now + 3600

    if language_code:
        all_voices = [v for v in all_voices if any(lc.startswith(language_code) for lc in v.get("languageCodes", []))]

    simplified = []
    for v in all_voices:
        simplified.append({
            "name": v["name"],
            "language": v["languageCodes"][0] if v.get("languageCodes") else "",
            "gender": v.get("ssmlGender", "NEUTRAL"),
            "sample_rate": v.get("naturalSampleRateHertz", 24000),
        })
    return {"voices": simplified, "total": len(simplified)}

class GCloudTTSRequest(BaseModel):
    text: str
    voice_name: str
    language_code: str
    speaking_rate: float = 1.0
    pitch: float = 0.0

@api_router.post("/gcloud-tts-preview")
async def preview_gcloud_tts(req: GCloudTTSRequest):
    """Preview a Google Cloud TTS voice (returns MP3 audio)."""
    import base64
    if not GOOGLE_CLOUD_TTS_API_KEY:
        raise HTTPException(status_code=400, detail="Google Cloud TTS not configured")

    payload = {
        "input": {"text": req.text},
        "voice": {"languageCode": req.language_code, "name": req.voice_name},
        "audioConfig": {"audioEncoding": "MP3", "speakingRate": req.speaking_rate, "pitch": req.pitch},
    }
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(f"{GOOGLE_TTS_SYNTHESIZE_URL}?key={GOOGLE_CLOUD_TTS_API_KEY}", json=payload)
        if r.status_code != 200:
            raise HTTPException(status_code=r.status_code, detail=r.json().get("error", {}).get("message", "TTS failed"))
        audio_bytes = base64.b64decode(r.json()["audioContent"])
    return Response(content=audio_bytes, media_type="audio/mpeg")

async def synthesize_gcloud_tts(text: str, voice_name: str, language_code: str, speaking_rate: float = 1.0, pitch: float = 0.0) -> bytes:
    """Synthesize speech using Google Cloud TTS. Returns MP3 bytes."""
    import base64
    payload = {
        "input": {"text": text},
        "voice": {"languageCode": language_code, "name": voice_name},
        "audioConfig": {"audioEncoding": "MP3", "speakingRate": speaking_rate, "pitch": pitch},
    }
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(f"{GOOGLE_TTS_SYNTHESIZE_URL}?key={GOOGLE_CLOUD_TTS_API_KEY}", json=payload)
        if r.status_code != 200:
            raise Exception(f"Google TTS failed: {r.text[:200]}")
        return base64.b64decode(r.json()["audioContent"])


# ===== Gemini TTS Integration =====

# Kiri TTS (Khmer-native cloud provider — https://www.kiritts.com)
# 12 standard Khmer voices + voice cloning on Studio/Studio Max plans.
# API is OpenAI-audio-speech-compatible: POST /v1/audio/speech with {model, input, voice}
KIRI_TTS_BASE_URL = "https://api.kiritts.com/v1"
KIRI_TTS_MODEL = "kiritts-1"
KIRI_TTS_VOICES = [
    {"name": "Chanda",  "khmer_name": "ចន្ទ័",      "gender": "MALE",   "style": "Standard"},
    {"name": "Bora",    "khmer_name": "បូរ៉ា",     "gender": "MALE",   "style": "Standard"},
    {"name": "Arun",    "khmer_name": "អរុណ",      "gender": "MALE",   "style": "Standard"},
    {"name": "Maly",    "khmer_name": "ម៉ាលី",     "gender": "FEMALE", "style": "Standard"},
    {"name": "Neary",   "khmer_name": "នារី",      "gender": "FEMALE", "style": "Standard"},
    {"name": "Oudom",   "khmer_name": "ឧត្តម",     "gender": "MALE",   "style": "Standard"},
    {"name": "Phanin",  "khmer_name": "ផានីន",    "gender": "FEMALE", "style": "Standard"},
    {"name": "Rithy",   "khmer_name": "រិទ្ធី",    "gender": "MALE",   "style": "Standard"},
    {"name": "Setha",   "khmer_name": "សេដ្ឋា",   "gender": "MALE",   "style": "Standard"},
    {"name": "Theary",  "khmer_name": "ធារី",     "gender": "FEMALE", "style": "Standard"},
    {"name": "Bosba",   "khmer_name": "បុស្បា",   "gender": "FEMALE", "style": "Standard"},
    {"name": "Borey",   "khmer_name": "បូរី",     "gender": "MALE",   "style": "Standard"},
]


async def synthesize_kiri_tts(text: str, voice_name: str = "Kiri") -> bytes:
    """Synthesize speech via Kiri TTS. Returns MP3 bytes (content-type=audio/mpeg).

    Raises HTTPException on failure so callers can cleanly fall back.
    """
    if not KIRI_TTS_API_KEY:
        raise HTTPException(status_code=400, detail="KIRI_TTS_API_KEY not configured")
    import httpx
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            r = await client.post(
                f"{KIRI_TTS_BASE_URL}/audio/speech",
                headers={
                    "Authorization": f"Bearer {KIRI_TTS_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": KIRI_TTS_MODEL,
                    "input": text,
                    "voice": voice_name,
                },
            )
            if r.status_code != 200:
                detail = r.text[:300]
                raise HTTPException(status_code=r.status_code, detail=f"Kiri TTS {r.status_code}: {detail}")
            return r.content
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Kiri TTS request failed: {str(e)[:200]}")


GEMINI_TTS_VOICES = [
    # Official 30 prebuilt voices from Gemini 3.1 Flash TTS (April 2026 release)
    # khmer_name: friendly Khmer display name. `name` must stay English for the API.
    # Source: https://ai.google.dev/gemini-api/docs/speech-generation
    {"name": "Achernar", "khmer_name": "សុធារ៉ា",   "gender": "FEMALE", "style": "Soft"},
    {"name": "Achird", "khmer_name": "ឈាន",         "gender": "MALE",   "style": "Friendly"},
    {"name": "Algenib", "khmer_name": "គីរី",        "gender": "MALE",   "style": "Gravelly"},
    {"name": "Algieba", "khmer_name": "សុវណ្ណ",      "gender": "MALE",   "style": "Smooth"},
    {"name": "Alnilam", "khmer_name": "វីរៈ",        "gender": "MALE",   "style": "Firm"},
    {"name": "Aoede", "khmer_name": "បុប្ផា",         "gender": "FEMALE", "style": "Breezy"},
    {"name": "Autonoe", "khmer_name": "ចាន់ណារ៉ុង", "gender": "FEMALE", "style": "Bright"},
    {"name": "Callirrhoe", "khmer_name": "ឆេនដា",   "gender": "FEMALE", "style": "Easy-going"},
    {"name": "Charon", "khmer_name": "ពិសិទ្ធ",       "gender": "MALE",   "style": "Informative"},
    {"name": "Despina", "khmer_name": "ម៉ាលី",        "gender": "FEMALE", "style": "Smooth"},
    {"name": "Enceladus", "khmer_name": "សំណាង",    "gender": "MALE",   "style": "Breathy"},
    {"name": "Erinome", "khmer_name": "ឌីវី",          "gender": "FEMALE", "style": "Clear"},
    {"name": "Fenrir", "khmer_name": "ដារ៉ា",         "gender": "MALE",   "style": "Excitable"},
    {"name": "Gacrux", "khmer_name": "រិទ្ធី",        "gender": "MALE",   "style": "Mature"},
    {"name": "Iapetus", "khmer_name": "សុធារ",       "gender": "MALE",   "style": "Clear"},
    {"name": "Kore", "khmer_name": "សុភា",            "gender": "FEMALE", "style": "Firm"},
    {"name": "Laomedeia", "khmer_name": "សុី​រីនាង",   "gender": "FEMALE", "style": "Upbeat"},
    {"name": "Leda", "khmer_name": "ស្រីនិច",         "gender": "FEMALE", "style": "Youthful"},
    {"name": "Orus", "khmer_name": "បូរ៉ា",            "gender": "MALE",   "style": "Firm"},
    {"name": "Pulcherrima", "khmer_name": "គីមសាន់","gender": "FEMALE", "style": "Forward"},
    {"name": "Puck", "khmer_name": "ពិសី",            "gender": "MALE",   "style": "Upbeat"},
    {"name": "Rasalgethi", "khmer_name": "ឈា",     "gender": "MALE",   "style": "Informative"},
    {"name": "Sadachbia", "khmer_name": "កិរី",       "gender": "MALE",   "style": "Lively"},
    {"name": "Sadaltager", "khmer_name": "សិនៃ",    "gender": "MALE",   "style": "Knowledgeable"},
    {"name": "Schedar", "khmer_name": "ភល្លី",        "gender": "FEMALE", "style": "Even"},
    {"name": "Sulafat", "khmer_name": "កញ្ញា",       "gender": "FEMALE", "style": "Warm"},
    {"name": "Umbriel", "khmer_name": "វាសនា",     "gender": "MALE",   "style": "Easy-going"},
    {"name": "Vindemiatrix", "khmer_name": "លាខេណា","gender": "FEMALE", "style": "Gentle"},
    {"name": "Zephyr", "khmer_name": "សុរិយា",        "gender": "MALE",   "style": "Bright"},
    {"name": "Zubenelgenubi", "khmer_name": "សាមី","gender": "MALE",   "style": "Casual"},
]

@api_router.get("/gemini-voices")
async def list_gemini_voices():
    """List available Gemini TTS voices."""
    if not GEMINI_TTS_API_KEY:
        raise HTTPException(status_code=400, detail="Gemini TTS not configured")
    return {"voices": GEMINI_TTS_VOICES, "total": len(GEMINI_TTS_VOICES)}


class GeminiTTSRequest(BaseModel):
    text: str
    voice_name: str = "Kore"


@api_router.post("/gemini-tts-preview")
async def preview_gemini_tts(req: GeminiTTSRequest):
    """Preview a Gemini TTS voice (returns WAV audio)."""
    if not GEMINI_TTS_API_KEY:
        raise HTTPException(status_code=400, detail="Gemini TTS not configured")
    try:
        audio_bytes = await synthesize_gemini_tts(req.text, req.voice_name)
        return Response(content=audio_bytes, media_type="audio/wav")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)[:200])


# ===== KiriTTS Voice Clones (login-based OAuth flow) =====
# The /v1/audio/speech API key path only supports the 12 standard voices.
# To use voice CLONES, we need to auth with KiriTTS using the account's
# email+password, get a short-lived JWT, then call /voice-clones/ and
# /speech/generate-speech. We only store the JWT (not password) in the
# project's actor config so cloned voices can be re-used across sessions.

KIRI_AUTH_URL = "https://api.kiritts.com/auth/login"
KIRI_CLONE_LIST_URL = "https://api.kiritts.com/voice-clones/"
KIRI_CLONE_SPEAK_URL = "https://api.kiritts.com/speech/generate-speech"


async def kiri_login(email: str, password: str) -> str:
    """Exchange KiriTTS email+password for a short-lived JWT. Returns the token string."""
    import httpx
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.post(
            KIRI_AUTH_URL,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data={"username": email, "password": password},
        )
        if r.status_code != 200:
            raise HTTPException(status_code=r.status_code, detail=f"KiriTTS login failed: {r.text[:200]}")
        data = r.json()
        tok = data.get("access_token")
        if not tok:
            raise HTTPException(status_code=500, detail="KiriTTS login returned no access_token")
        return tok


async def kiri_list_clones(jwt: str) -> list:
    """Return the list of voice clones owned by the logged-in KiriTTS account."""
    import httpx
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.get(KIRI_CLONE_LIST_URL, headers={"Authorization": f"Bearer {jwt}"})
        if r.status_code != 200:
            raise HTTPException(status_code=r.status_code, detail=f"Kiri list clones failed: {r.text[:200]}")
        return r.json() or []


async def synthesize_kiri_clone(text: str, voice_clone_id: int, jwt: str) -> bytes:
    """Generate speech using a specific Kiri voice clone. Returns WAV bytes.

    Retries on transient 502/503/504 (KiriTTS backend sometimes hiccups)."""
    import httpx
    last_err = None
    for attempt in range(3):
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                r = await client.post(
                    KIRI_CLONE_SPEAK_URL,
                    headers={
                        "Authorization": f"Bearer {jwt}",
                        "Content-Type": "application/json",
                    },
                    json={"script": text, "voice_id": int(voice_clone_id)},
                )
                if r.status_code in (502, 503, 504):
                    last_err = f"KiriTTS {r.status_code} (retry {attempt+1}/3)"
                    logger.warning(last_err)
                    await asyncio.sleep(2 + attempt * 2)  # exponential-ish backoff
                    continue
                if r.status_code != 200:
                    raise HTTPException(status_code=r.status_code, detail=f"Kiri clone speech failed: {r.text[:200]}")
                info = r.json()
                audio_url = info.get("audio_url")
                if not audio_url:
                    raise HTTPException(status_code=500, detail="Kiri clone speech returned no audio_url")
                # Download the generated WAV from S3
                ar = await client.get(audio_url)
                if ar.status_code != 200:
                    raise HTTPException(status_code=500, detail=f"Kiri S3 download failed: {ar.status_code}")
                return ar.content
        except HTTPException:
            raise
        except Exception as e:
            last_err = f"Kiri attempt {attempt+1}/3: {str(e)[:150]}"
            logger.warning(last_err)
            await asyncio.sleep(2 + attempt * 2)
    raise HTTPException(status_code=502, detail=f"KiriTTS clone failed after 3 retries: {last_err}")



# ── VoxCPM2 TTS (Free, Open Source, 30 Languages) ──

def voxpocket_style_for(actor: dict, seg: dict) -> str:
    """Short emotion tag for VoxPocket "(style)" — per-line (manual or AI) first,
    then the actor mood. Never the long voice description."""
    tag = _style_tag_for_segment(seg or {})
    if not tag:
        mood = ((actor or {}).get("mood") or "").strip().lower()
        tag = _ACTOR_MOOD_TAGS.get(mood, "") if mood else ""
    return f"{tag} tone" if tag else ""


async def line_emotion_reference(project: dict, seg: dict, vox_ref_path: str):
    """EMOTION TRANSFER for actors on 'Auto from source video': use the ORIGINAL
    actor's audio of THIS line (music removed) as the clone reference, so the
    Khmer line copies its anger / tears / laughter. Returns (ref_path, ref_text);
    falls back to (vox_ref_path, None) for library/custom voices or short lines."""
    try:
        if not vox_ref_path or not os.path.basename(vox_ref_path).startswith("voxcpm_auto_ref_"):
            return vox_ref_path, None
        st, en = float(seg.get("start") or 0), float(seg.get("end") or 0)
        text = (seg.get("original") or "").strip()
        if en - st < 2.5 or not text or not project.get("original_file_path"):
            return vox_ref_path, None
        st, en = max(0.0, st - 0.1), min(en + 0.1, st + 12.0)
        key = hashlib.sha1(f"{project.get('project_id')}:{st:.2f}:{en:.2f}:{text}".encode()).hexdigest()[:12]
        rel = f"voxcpm_line_ref_{project.get('project_id', 'x')}_{key}.wav"
        out = os.path.join(str(LOCAL_STORAGE_DIR), rel)
        if os.path.exists(out) and os.path.getsize(out) > 2000:
            return out, text
        src = os.path.join(str(LOCAL_STORAGE_DIR), project["original_file_path"])
        if not os.path.exists(src):
            return vox_ref_path, None
        tmp = tempfile.mkdtemp(prefix="lineref_")
        try:
            cut = os.path.join(tmp, "cut.wav")
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{st:.3f}", "-i", src, "-t", f"{en - st:.3f}",
                                "-vn", "-ac", "2", "-ar", "44100", cut], capture_output=True, timeout=60)
            if r.returncode != 0 or not os.path.exists(cut):
                return vox_ref_path, None
            loop = asyncio.get_event_loop()
            voc = await loop.run_in_executor(None, _ctx_run(lambda: extract_vocals_for_transcription(cut)))
            work = voc if voc and os.path.exists(voc) else cut
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", work, "-ac", "1", "-ar", "16000",
                                "-af", "highpass=f=70,lowpass=f=8000,loudnorm=I=-23:LRA=7:TP=-2", out],
                               capture_output=True, timeout=60)
            if r.returncode != 0 or not os.path.exists(out):
                return vox_ref_path, None
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        logger.info(f"Emotion transfer: per-line reference {en - st:.1f}s for: {text[:40]}")
        return out, text
    except Exception as e:
        logger.warning(f"Emotion transfer skipped ({str(e)[:120]})")
        return vox_ref_path, None


async def ensure_actor_voxcpm_reference(project: dict, actor: dict, segments: list, min_dur: float = 6.0, max_dur: float = 15.0, persist: bool = True) -> str | None:
    """Make sure the actor has a VoxCPM reference audio clip.

    If the actor already has `voxcpm_reference_audio` set and the file exists,
    that path is returned. Otherwise we automatically build a clean reference
    by:
      1) selecting the actor's longest segments (skipping the first 3s of
         the video to avoid intro music/credits),
      2) concatenating up to ~12 s of speech,
      3) running ffmpeg `afftdn` (FFT denoiser) + voice band-pass to strip
         background music/noise that confuses VoxCPM's speaker encoder,
      4) saving the cleaned clip and persisting its path on the actor in DB.

    This makes voice cloning sound like the actual speaker even when the
    source has music/noise in the background.

    Returns the absolute filesystem path of the reference audio, or None if
    extraction was impossible (e.g. no source media, no matching segments).
    """
    # 1) If already set and exists → done
    existing = actor.get("voxcpm_reference_audio")
    if existing:
        candidate = existing if os.path.isabs(existing) else os.path.join(str(LOCAL_STORAGE_DIR), existing)
        if os.path.exists(candidate):
            return candidate

    # 2) Need source media to extract from
    src_rel = project.get("original_file_path")
    if not src_rel:
        return None

    speaker = actor.get("id") or actor.get("speaker") or actor.get("speaker_name") or ""
    actor_id = actor.get("id") or speaker or "default"
    if not speaker:
        return None

    # 3) Find candidate segments belonging to this actor.
    #   - Skip segments starting in the first 3 s of the video (likely intro music).
    #   - Sort by duration desc and pick top-N to concatenate up to ~12 s of speech.
    candidate_segs = [s for s in segments
                      if (s.get("speaker") or "") == speaker
                      and float(s.get("end", 0) or 0) > float(s.get("start", 0) or 0)
                      and float(s.get("start", 0) or 0) >= 3.0]
    # Fallback: if filtering by start>=3s eliminates everything, take any segment
    if not candidate_segs:
        candidate_segs = [s for s in segments
                          if (s.get("speaker") or "") == speaker
                          and float(s.get("end", 0) or 0) > float(s.get("start", 0) or 0)]
    if not candidate_segs:
        return None
    candidate_segs.sort(key=lambda s: (float(s.get("end", 0) or 0) - float(s.get("start", 0) or 0)), reverse=True)

    chosen_clips = []  # list of (start, end) tuples
    accumulated = 0.0
    for s in candidate_segs:
        if accumulated >= max_dur:
            break
        ss = float(s.get("start", 0) or 0)
        ee = float(s.get("end", 0) or 0)
        # Cap each individual clip so a single long segment doesn't dominate
        clip_len = min(ee - ss, max(min_dur, max_dur - accumulated))
        if clip_len < 0.5:
            continue
        chosen_clips.append((ss, clip_len))
        accumulated += clip_len
        if accumulated >= min_dur and len(chosen_clips) >= 2:
            # Already have a good 6+ s reference from 2+ different segments; stop early
            break
    if not chosen_clips:
        return None

    # 4) Pull source media bytes, extract clips, denoise, and concatenate.
    try:
        src_bytes, _ = get_object(src_rel)
    except Exception:
        return None

    safe_id = "".join(c for c in str(actor_id) if c.isalnum() or c in ("-", "_"))[:32] or "actor"
    rel_path = f"voxcpm_auto_ref_{project.get('project_id','x')}_{safe_id}_{uuid.uuid4().hex[:6]}.wav"
    abs_path = os.path.join(str(LOCAL_STORAGE_DIR), rel_path)

    tmp_dir = tempfile.mkdtemp(prefix=f"vox_ref_{safe_id}_")
    tmp_src = os.path.join(tmp_dir, "src.bin")
    try:
        with open(tmp_src, "wb") as f:
            f.write(src_bytes)
        # Extract each clip individually with denoise + voice band-pass.
        # afftdn: FFT denoiser (nr=20 = 20 dB noise reduction floor; nf=-25 = noise floor)
        # highpass=80Hz: kills rumble; lowpass=8000Hz: kills sibilant hash above speech band
        # loudnorm: normalize so concatenated chunks have consistent volume
        clip_files = []
        for i, (ss, dur) in enumerate(chosen_clips):
            clip_out = os.path.join(tmp_dir, f"clip_{i}.wav")
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{ss:.3f}", "-i", tmp_src,
                "-t", f"{dur:.3f}",
                "-vn", "-ac", "1", "-ar", "16000",
                "-af", "afftdn=nr=20:nf=-25,highpass=f=80,lowpass=f=8000,loudnorm=I=-23:LRA=7:TP=-2",
                clip_out,
            ], capture_output=True, timeout=30)
            if os.path.exists(clip_out) and os.path.getsize(clip_out) > 1000:
                clip_files.append(clip_out)
        if not clip_files:
            return None
        # Concatenate clips with 200 ms silence between them (gives VoxCPM
        # cleaner phrase boundaries to learn speaker characteristics).
        if len(clip_files) == 1:
            shutil.copy(clip_files[0], abs_path)
        else:
            concat_list = os.path.join(tmp_dir, "concat.txt")
            silence = os.path.join(tmp_dir, "silence.wav")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                            "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "0.2",
                            silence], capture_output=True, timeout=10)
            lines = []
            for cf in clip_files:
                lines.append(f"file '{cf}'")
                if os.path.exists(silence):
                    lines.append(f"file '{silence}'")
            with open(concat_list, "w") as f:
                f.write("\n".join(lines))
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                            "-f", "concat", "-safe", "0", "-i", concat_list,
                            "-c", "copy", abs_path], capture_output=True, timeout=20)
    finally:
        try: shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception: pass

    if not os.path.exists(abs_path) or os.path.getsize(abs_path) < 2000:
        try: os.unlink(abs_path)
        except Exception: pass
        return None

    # 5) Persist to actor record so future calls reuse it
    if not persist:
        return abs_path
    try:
        await db.projects.update_one(
            {"project_id": project.get("project_id"), "actors.id": actor_id},
            {"$set": {"actors.$.voxcpm_reference_audio": rel_path}},
        )
        actor["voxcpm_reference_audio"] = rel_path
        total = sum(c[1] for c in chosen_clips)
        logger.info(f"Auto-extracted+denoised VoxCPM reference for actor '{speaker}': {rel_path} ({total:.1f}s from {len(chosen_clips)} segment(s))")
    except Exception as e:
        logger.warning(f"Failed to persist auto VoxCPM reference for '{speaker}': {e}")

    return abs_path


_voxcpm_hf_client = None
# The HF demo allows only ONE generation in progress per account ("You already have
# a generation in progress") — so parallel "Regen all" jobs must queue up here.
_voxcpm_hf_lock = asyncio.Lock()


def _get_voxcpm_hf_client(fresh: bool = False):
    """Cached gradio Client for openbmb/VoxCPM-Demo — reusing it skips the
    Space-config handshake on every line (faster per-segment generation)."""
    global _voxcpm_hf_client
    if fresh or _voxcpm_hf_client is None:
        from gradio_client import Client as GradioClient
        _voxcpm_hf_client = (GradioClient("openbmb/VoxCPM-Demo", verbose=False, token=HF_TOKEN)
                             if HF_TOKEN else GradioClient("openbmb/VoxCPM-Demo", verbose=False))
    return _voxcpm_hf_client


# ── VoxPocket (Khmer voice clone, runs on the user's Colab GPU) ──
# Khmer lines go to the notebook's /voxpocket endpoint FIRST; VoxCPM2 (HF demo)
# is only the fallback. VoxPocket needs the exact words spoken in the reference
# clip (prompt_text) — we Whisper each reference once and cache it in Mongo.
_voxpocket_lock = asyncio.Lock()   # one GPU generation at a time (avoids VRAM spikes)
_voxpocket_down_until = 0.0        # skip Colab briefly after a "not loaded"/offline answer



_KM_PUNCT = set(".,!?\u17d4\u17d5-\u2026\"'()")


def _is_khmer_text(text: str) -> bool:
    chars = [c for c in (text or "") if not c.isspace() and c not in _KM_PUNCT]
    if not chars:
        return False
    km = sum(1 for c in chars if "\u1780" <= c <= "\u17ff" or "\u19e0" <= c <= "\u19ff")
    return km / len(chars) >= 0.3


async def _reference_transcript(ref_path: str) -> str:
    """Exact words spoken in a reference clip (Whisper), cached per file."""
    try:
        st = os.stat(ref_path)
        key = hashlib.sha1(f"{os.path.abspath(ref_path)}:{st.st_size}:{int(st.st_mtime)}".encode()).hexdigest()
    except Exception:
        return ""
    cached = await db.ref_transcripts.find_one({"key": key}, {"_id": 0})
    if cached is not None:
        return cached.get("text", "")
    text = ""
    try:
        from emergentintegrations.llm.openai import OpenAISpeechToText
        stt = OpenAISpeechToText(api_key=EMERGENT_LLM_KEY)
        with open(ref_path, "rb") as f:
            r = await stt.transcribe(file=f, model="whisper-1", response_format="json")
        text = (getattr(r, "text", None) or (r.get("text") if isinstance(r, dict) else "") or "").strip()
        if is_whisper_hallucination(text) or "\ufffd" in text or any("\u0e00" <= c <= "\u0eff" for c in text):
            # Whisper often writes Khmer audio in Thai/Lao script — that text is wrong
            text = ""
        elif _is_khmer_text(text):
            # Whisper is weak on Khmer: a transcript far too short for the clip is wrong
            secs = max(0.0, (st.st_size - 44) / 32000.0)
            if secs > 0 and len(text.replace(" ", "")) < 3.0 * secs:
                logger.info(f"VoxPocket: Khmer transcript looks wrong ({len(text)} chars for {secs:.1f}s) — ignoring")
                text = ""
    except Exception as e:
        logger.warning(f"VoxPocket: reference transcript failed ({str(e)[:120]})")
        return ""
    await db.ref_transcripts.update_one(
        {"key": key},
        {"$set": {"key": key, "text": text, "path": ref_path, "created_at": datetime.now(timezone.utc).isoformat()}},
        upsert=True)
    logger.info(f"VoxPocket: reference transcript cached ({len(text)} chars): {text[:60]}")
    return text


async def _cache_ref_transcript(ref_path: str, text: str):
    """Store the user-typed exact words of a reference clip (best for VoxPocket)."""
    st = os.stat(ref_path)
    key = hashlib.sha1(f"{os.path.abspath(ref_path)}:{st.st_size}:{int(st.st_mtime)}".encode()).hexdigest()
    await db.ref_transcripts.update_one(
        {"key": key},
        {"$set": {"key": key, "text": text.strip(), "path": ref_path, "manual": True,
                  "created_at": datetime.now(timezone.utc).isoformat()}}, upsert=True)


async def _synthesize_voxpocket_colab(text: str, style: str = "", reference_audio_path: str = None,
                                      cfg_value: float = 2.0, reference_text: str = None):
    """Khmer TTS / voice clone on the user's Colab GPU (/voxpocket). Returns WAV
    bytes, or None when VoxPocket is unavailable (caller falls back to VoxCPM2)."""
    global _voxpocket_down_until
    import time as _time
    if _time.time() < _voxpocket_down_until:
        return None
    _gpu_url, _gpu_secret = _resolve_colab()
    if not _gpu_url:
        return None
    has_ref = bool(reference_audio_path and os.path.exists(reference_audio_path))
    prompt_text = (reference_text or "").strip() or (await _reference_transcript(reference_audio_path) if has_ref else "")
    if has_ref and not prompt_text:
        logger.info("VoxPocket skipped: no transcript for the reference clip — using VoxCPM2")
        return None
    import requests as _rq
    loop = asyncio.get_event_loop()

    def _call():
        headers = {"ngrok-skip-browser-warning": "1"}
        if _gpu_secret:
            headers["X-Voxidub-Secret"] = _gpu_secret
        data = {"text": text, "prompt_text": prompt_text, "style": style or "",
                "cfg_value": str(cfg_value or 2.0), "steps": "10"}
        fh = open(reference_audio_path, "rb") if has_ref else None
        files = {"reference": (os.path.basename(reference_audio_path), fh, "audio/wav")} if fh else None
        try:
            return _rq.post(f"{_gpu_url}/voxpocket", data=data, files=files, headers=headers, timeout=300)
        finally:
            if fh is not None:
                fh.close()

    try:
        async with _voxpocket_lock:
            r = await loop.run_in_executor(None, _call)
    except Exception as e:
        logger.info(f"VoxPocket (Colab) unreachable ({str(e)[:120]}) — using VoxCPM2")
        _voxpocket_down_until = _time.time() + 60
        return None
    if r.status_code == 200 and r.content[:4] == b"RIFF" and len(r.content) > 1000:
        try:
            from pydub import AudioSegment as _PAS; _a = _PAS.from_file(io.BytesIO(r.content))
            _expected = max(1.5, len(text.replace(" ", "")) / 8.0)   # Khmer ≈ 8–14 chars/s
            if len(_a) / 1000.0 > 3 * _expected + 3:
                logger.info(f"VoxPocket output too long ({len(_a)/1000:.1f}s for ~{_expected:.1f}s of text) — "
                            f"bad reference text? using VoxCPM2")
                return None
        except Exception:
            pass
        logger.info(f"VoxPocket (Colab GPU, {r.headers.get('X-Voxidub-Seconds', '?')}s, clone={has_ref}) "
                    f"generated {len(r.content)} bytes for: {text[:50]}...")
        return r.content
    if r.status_code in (404, 503):
        _voxpocket_down_until = _time.time() + 120   # notebook without VoxPocket / model not loaded
    logger.info(f"VoxPocket (Colab) failed HTTP {r.status_code}: {r.text[:150]} — using VoxCPM2")
    return None


async def synthesize_voxcpm(text: str, control_instruction: str = "", reference_audio_path: str = None, cfg_value: float = 2.0,
                            reference_text: str = None, style_tag: str = None) -> bytes:
    """Generate speech using VoxCPM2.
    0) KHMER text: VoxPocket on the user's Colab GPU first (see _synthesize_voxpocket_colab).
    1) PRIMARY: openbmb/VoxCPM-Demo HuggingFace Space (cached client, fast retries;
       quota / queue-full errors skip straight to the backup).
    2) BACKUP: the user's own Colab GPU /voxcpm endpoint — only if their notebook
       still serves it (the current notebook does NOT ship VoxCPM2; a 404 is skipped fast).
    Returns audio bytes (WAV/MP3)."""
    if _is_khmer_text(text):
        vp = await _synthesize_voxpocket_colab(text, control_instruction if style_tag is None else style_tag,
                                               reference_audio_path, cfg_value, reference_text=reference_text)
        if vp:
            return vp
    from gradio_client import handle_file
    loop = asyncio.get_event_loop()
    has_ref = bool(reference_audio_path and os.path.exists(reference_audio_path))
    ref_input = handle_file(reference_audio_path) if has_ref else None

    # ── 1) HF Space demo — primary (serialized: one line at a time) ──
    last_err = ""
    denoise_flag = has_ref
    async with _voxcpm_hf_lock:
        for attempt in range(6):
            try:
                def _predict(fresh=(attempt > 0 and "busy" not in last_err.lower() and "in progress" not in last_err.lower()), dn=denoise_flag):
                    client = _get_voxcpm_hf_client(fresh=fresh)
                    return client.predict(
                        text_input=text,
                        control_instruction=control_instruction or "",
                        reference_wav_path_input=ref_input,
                        use_prompt_text=bool(reference_text and has_ref),
                        prompt_text_input=(reference_text or "") if has_ref else "",
                        cfg_value_input=cfg_value,
                        do_normalize=False,
                        denoise=dn,
                        api_name="/generate",
                    )
                result = await loop.run_in_executor(None, _predict)
                if isinstance(result, str) and os.path.exists(result):
                    with open(result, "rb") as f:
                        audio_bytes = f.read()
                    try:
                        os.unlink(result)
                    except Exception:
                        pass
                    logger.info(f"VoxCPM2 (HF demo, denoise={denoise_flag}, try {attempt+1}) generated {len(audio_bytes)} bytes for: {text[:50]}...")
                    return audio_bytes
                raise Exception(f"VoxCPM2 returned unexpected result: {result}")
            except Exception as e:
                last_err = str(e)[:200]
                low = last_err.lower()
                logger.warning(f"VoxCPM2 HF demo attempt {attempt+1}/6 (denoise={denoise_flag}) failed: {last_err}")
                if "quota" in low or "exceeded your pro" in low:
                    break  # out of quota — waiting won't help
                if "busy" in low or "in progress" in low or "queue" in low:
                    await asyncio.sleep(min(4 + attempt * 3, 15))  # demo busy — wait for our turn
                    continue
                # Other error (e.g. enhancer rejected the clip): retry once without denoise
                if denoise_flag:
                    denoise_flag = False
                    continue
                if attempt >= 1:
                    break
                await asyncio.sleep(1)

    # ── 2) User's Colab GPU (/voxcpm) — backup ──
    _gpu_url, _gpu_secret = _resolve_colab()
    if _gpu_url:
        try:
            import requests as _rq

            def _call_colab_voxcpm():
                headers = {"ngrok-skip-browser-warning": "1"}
                if _gpu_secret:
                    headers["X-Voxidub-Secret"] = _gpu_secret
                data = {"text": text, "control": control_instruction or "", "cfg_value": str(cfg_value)}
                fh = open(reference_audio_path, "rb") if has_ref else None
                files = {"reference": (os.path.basename(reference_audio_path), fh, "application/octet-stream")} if fh else None
                try:
                    return _rq.post(f"{_gpu_url}/voxcpm", data=data, files=files, headers=headers, timeout=300)
                finally:
                    if fh is not None:
                        try:
                            fh.close()
                        except Exception:
                            pass

            r = await loop.run_in_executor(None, _call_colab_voxcpm)
            if r.status_code == 200 and r.content and len(r.content) > 1000 and r.content[:4] == b"RIFF":
                logger.info(f"VoxCPM2 (Colab GPU backup, {r.headers.get('X-Voxidub-Seconds', '?')}s) generated {len(r.content)} bytes for: {text[:50]}...")
                return r.content
            logger.info(f"Colab GPU /voxcpm backup not available ({r.status_code})")
        except Exception as e:
            logger.info(f"Colab GPU /voxcpm backup unreachable ({str(e)[:120]})")

    low = last_err.lower()
    if "quota" in low or "exceeded your pro" in low:
        raise HTTPException(status_code=429, detail=(
            "VoxCPM2 demo daily quota is used up on HuggingFace. Please try again later "
            "or pick another voice for this line."
        ))
    raise HTTPException(status_code=502, detail=(
        "VoxCPM2 demo is busy right now. Please try again in a minute or pick another voice. "
        f"Details: {last_err}"
    ))


class VoxCPMPreviewRequest(BaseModel):
    text: str
    control_instruction: str = ""
    cfg_value: float = 2.0


@api_router.post("/voxcpm-preview")
async def preview_voxcpm(req: VoxCPMPreviewRequest, authorization: str = Header(None)):
    """Preview VoxCPM2 TTS — free, 30 languages, emotion control."""
    await get_current_user(authorization)
    audio_bytes = await synthesize_voxcpm(
        text=req.text,
        control_instruction=req.control_instruction,
        cfg_value=req.cfg_value,
    )
    is_wav = audio_bytes[:4] == b"RIFF"
    return Response(content=audio_bytes, media_type="audio/wav" if is_wav else "audio/mpeg")


@api_router.post("/voxcpm-clone-preview")
async def preview_voxcpm_clone(text: str = Form(""), control_instruction: str = Form(""), cfg_value: float = Form(2.0), reference_audio: UploadFile = File(...), authorization: str = Header(None)):
    """Preview VoxCPM2 voice cloning — upload reference audio + text."""
    await get_current_user(authorization)
    # Save reference audio to temp file
    ref_path = os.path.join(tempfile.gettempdir(), f"voxcpm_ref_{uuid.uuid4().hex[:8]}.wav")
    with open(ref_path, "wb") as f:
        f.write(await reference_audio.read())
    try:
        audio_bytes = await synthesize_voxcpm(
            text=text or "VoxCPM2 voice cloning test.",
            control_instruction=control_instruction,
            reference_audio_path=ref_path,
            cfg_value=cfg_value,
        )
    finally:
        try:
            os.unlink(ref_path)
        except Exception:
            pass
    is_wav = audio_bytes[:4] == b"RIFF"
    return Response(content=audio_bytes, media_type="audio/wav" if is_wav else "audio/mpeg")


@api_router.post("/upload-voxcpm-reference")
async def upload_voxcpm_reference(file: UploadFile = File(...), authorization: str = Header(None)):
    """Upload a reference audio file for VoxCPM2 voice cloning. Stored persistently per actor."""
    user = await get_current_user(authorization)
    ext = file.filename.split(".")[-1].lower() if "." in file.filename else "wav"
    ref_path = f"{APP_NAME}/voxcpm_refs/{user.user_id}/{uuid.uuid4().hex[:12]}.{ext}"
    data = await file.read()
    put_object(ref_path, data, f"audio/{ext}")
    return {"path": ref_path, "size": len(data)}





# ── Voice Library (shared VoxCPM2 clone voices for ALL users) ──
# Each entry is a short, clean reference clip (3–20 s) that any project's actor
# can use as its VoxCPM2 clone voice. Saving requires the uploader to confirm
# they have the voice owner's permission (stored with a timestamp).
VOICE_LIBRARY_DIR = f"{APP_NAME}/voice_library"
VOICE_LIBRARY_CATEGORIES = [
    "hero", "heroine", "old_man", "old_woman", "boy", "girl",
    "villain", "king_boss", "narrator", "other",
]


def _voice_lib_public(v: dict, user_id: str) -> dict:
    out = {k: v.get(k) for k in ("voice_id", "name", "gender", "category", "source", "duration",
                                  "owner_name", "created_at", "audio_path")}
    out["is_owner"] = v.get("owner_user_id") == user_id
    return out


def _process_library_clip(src_path: str, start: float, end: float, clean_music: bool) -> tuple:
    """Cut [start, end] (max 20 s) from any audio/video file, optionally remove
    background music (Demucs), then mono 16 kHz + voice band-pass + loudnorm.
    Returns (wav_bytes, duration_seconds)."""
    tmp_dir = tempfile.mkdtemp(prefix="voicelib_")
    try:
        cut = os.path.join(tmp_dir, "cut.wav")
        dur = max(0.0, (end - start)) if end and end > start else 15.0
        dur = min(dur, 20.0)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(0.0, start):.3f}", "-i", src_path,
               "-t", f"{dur:.3f}", "-vn", "-ac", "2", "-ar", "44100", cut]
        r = subprocess.run(cmd, capture_output=True, timeout=120)
        if r.returncode != 0 or not os.path.exists(cut) or os.path.getsize(cut) < 2000:
            raise HTTPException(status_code=400, detail="Could not read audio from this file. Please upload an audio or video file.")
        work = cut
        if clean_music:
            try:
                voc = extract_vocals_for_transcription(cut)
                if voc and voc != cut and os.path.exists(voc):
                    work = voc
                    logger.info("Voice library: background music removed (Demucs)")
            except Exception as e:
                logger.warning(f"Voice library: music removal skipped ({e})")
        final = os.path.join(tmp_dir, "final.wav")
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", work, "-ac", "1", "-ar", "16000",
                            "-af", "highpass=f=70,lowpass=f=8000,loudnorm=I=-23:LRA=7:TP=-2", final],
                           capture_output=True, timeout=60)
        if r.returncode != 0 or not os.path.exists(final):
            raise HTTPException(status_code=500, detail="Audio processing failed")
        with open(final, "rb") as f:
            data = f.read()
        real_dur = max(0.0, (len(data) - 44) / 32000.0)
        if real_dur < 3.0:
            raise HTTPException(status_code=400, detail="The voice clip must be at least 3 seconds long (5–10 s works best).")
        return data, round(real_dur, 1)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _clip_gender(wav_path: str) -> str:
    try:
        segs = [{"start": 0.0, "end": 60.0, "speaker": "X", "gender": "unknown"}]
        assign_gender_by_pitch(wav_path, segs)
        g = segs[0].get("gender")
        return g if g in ("male", "female") else "unknown"
    except Exception:
        return "unknown"


async def _save_library_voice(user, data: bytes, duration: float, name: str, gender: str,
                              category: str, source: str) -> dict:
    voice_id = f"vl_{uuid.uuid4().hex[:12]}"
    rel = f"{VOICE_LIBRARY_DIR}/{voice_id}.wav"
    put_object(rel, data, "audio/wav")
    if gender not in ("male", "female"):
        gender = _clip_gender(os.path.join(str(LOCAL_STORAGE_DIR), rel))
    now = datetime.now(timezone.utc).isoformat()
    doc = {
        "voice_id": voice_id, "name": name, "gender": gender,
        "category": category if category in VOICE_LIBRARY_CATEGORIES else "other",
        "source": source, "duration": duration, "audio_path": rel,
        "owner_user_id": user.user_id, "owner_name": user.name,
        "consent_confirmed": True, "consent_at": now, "created_at": now,
    }
    await db.voice_library.insert_one(dict(doc))
    logger.info(f"Voice library: '{name}' saved by {user.user_id} ({duration}s, {gender})")
    return _voice_lib_public(doc, user.user_id)


def _clean_voice_fields(name: str, source: str, consent) -> tuple:
    if str(consent).lower() not in ("true", "1", "yes", "on"):
        raise HTTPException(status_code=400, detail="Please confirm you have the voice owner's permission before saving.")
    name = (name or "").strip()[:60]
    if not name:
        raise HTTPException(status_code=400, detail="Please give the voice a name.")
    return name, (source or "").strip()[:60]


@api_router.get("/voice-library")
async def list_voice_library(authorization: str = Header(None)):
    user = await get_current_user(authorization)
    items = await db.voice_library.find({"deleted": {"$ne": True}}, {"_id": 0}).sort("created_at", -1).to_list(length=1000)
    return {"voices": [_voice_lib_public(v, user.user_id) for v in items],
            "categories": VOICE_LIBRARY_CATEGORIES}


@api_router.post("/voice-library")
async def add_voice_library(
    file: UploadFile = File(...),
    name: str = Form(...),
    gender: str = Form("auto"),
    category: str = Form("other"),
    source: str = Form(""),
    start: float = Form(0.0),
    end: float = Form(0.0),
    clean_music: bool = Form(True),
    consent: str = Form("false"),
    transcript: str = Form(""),
    authorization: str = Header(None),
):
    """Add a voice from an uploaded audio/video file (cut start→end, max 20 s)."""
    user = await get_current_user(authorization)
    name, source = _clean_voice_fields(name, source, consent)
    _assert_disk_space()
    tmp_dir = tempfile.mkdtemp(prefix="voicelib_up_")
    try:
        ext = (file.filename or "clip").rsplit(".", 1)[-1].lower()[:5] if "." in (file.filename or "") else "bin"
        src = os.path.join(tmp_dir, f"src.{ext}")
        size = 0
        with open(src, "wb") as f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > 500 * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="File too large (max 500 MB)")
                f.write(chunk)
        loop = asyncio.get_event_loop()
        data, dur = await loop.run_in_executor(
            None, _ctx_run(lambda: _process_library_clip(src, float(start or 0), float(end or 0), bool(clean_music))))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    saved = await _save_library_voice(user, data, dur, name, gender, category, source)
    if (transcript or "").strip():
        try:
            await _cache_ref_transcript(os.path.join(str(LOCAL_STORAGE_DIR), saved["audio_path"]), transcript[:500])
            await db.voice_library.update_one({"voice_id": saved["voice_id"]}, {"$set": {"transcript": transcript.strip()[:500]}})
        except Exception as e:
            logger.warning(f"Voice library transcript not saved: {e}")
    return saved


class VoiceFromActorRequest(BaseModel):
    project_id: str
    actor_id: str
    name: str
    gender: Optional[str] = "auto"
    category: Optional[str] = "other"
    source: Optional[str] = ""
    consent: bool = False


@api_router.post("/voice-library/from-actor")
async def add_voice_library_from_actor(req: VoiceFromActorRequest, authorization: str = Header(None)):
    """Save a detected actor's voice (from a dubbed episode) into the library.
    Builds a clean 6–15 s reference from the actor's longest lines."""
    user = await get_current_user(authorization)
    name, source = _clean_voice_fields(req.name, req.source, req.consent)
    project = await db.projects.find_one({"project_id": req.project_id, "user_id": user.user_id}, {"_id": 0})
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    actor = next((a for a in project.get("actors", []) if a.get("id") == req.actor_id), None)
    if not actor:
        raise HTTPException(status_code=404, detail="Actor not found")
    if not project.get("original_file_path"):
        raise HTTPException(status_code=400, detail="This project's video is no longer available. Please re-upload it first.")
    # Always build a FRESH reference from this actor's own lines (ignore any custom ref)
    tmp_actor = {k: v for k, v in actor.items() if k != "voxcpm_reference_audio"}
    # persist=False: build a temporary clip only — never touch the project's actor
    ref_abs = await ensure_actor_voxcpm_reference(project, tmp_actor, project.get("segments", []), persist=False)
    if not ref_abs or not os.path.exists(ref_abs):
        raise HTTPException(status_code=400, detail="Could not extract this actor's voice (no usable lines found).")
    try:
        with open(ref_abs, "rb") as f:
            data = f.read()
    finally:
        try:
            os.unlink(ref_abs)
        except Exception:
            pass
    dur = round(max(0.0, (len(data) - 44) / 32000.0), 1)
    if dur < 3.0:
        raise HTTPException(status_code=400, detail="This actor speaks too little (need at least 3 seconds).")
    gender = req.gender if req.gender in ("male", "female") else (actor.get("gender") if actor.get("gender") in ("male", "female") else "auto")
    return await _save_library_voice(user, data, dur, name, gender, req.category or "other", source)


@api_router.get("/voice-library/{voice_id}/audio")
async def get_voice_library_audio(voice_id: str, authorization: str = Header(None)):
    await get_current_user(authorization)
    v = await db.voice_library.find_one({"voice_id": voice_id}, {"_id": 0})
    if not v:
        raise HTTPException(status_code=404, detail="Voice not found")
    try:
        data, _ = get_object(v["audio_path"])
    except Exception:
        raise HTTPException(status_code=404, detail="Voice audio file missing")
    return Response(content=data, media_type="audio/wav")


@api_router.delete("/voice-library/{voice_id}")
async def delete_voice_library(voice_id: str, authorization: str = Header(None)):
    user = await get_current_user(authorization)
    v = await db.voice_library.find_one({"voice_id": voice_id, "deleted": {"$ne": True}}, {"_id": 0})
    if not v:
        raise HTTPException(status_code=404, detail="Voice not found")
    if v.get("owner_user_id") != user.user_id:
        raise HTTPException(status_code=403, detail="Only the person who added this voice can delete it")
    # SOFT delete: hide from the library but keep the clip on disk, so projects
    # whose actors already use this voice keep working.
    await db.voice_library.update_one(
        {"voice_id": voice_id},
        {"$set": {"deleted": True, "deleted_at": datetime.now(timezone.utc).isoformat()}})
    return {"status": "deleted"}


class KiriLoginRequest(BaseModel):
    email: str
    password: str


@api_router.post("/kiri-login")
async def kiri_login_endpoint(req: KiriLoginRequest, authorization: str = Header(None)):
    """Log the user into KiriTTS and return a JWT the frontend can store locally.

    The JWT (NOT the password) is also echoed back so the frontend can store it
    in localStorage. Do NOT persist the password on our servers.
    """
    await get_current_user(authorization)  # require VoxiDub login
    email = (req.email or "").strip()
    password = req.password or ""
    if not email or not password:
        raise HTTPException(status_code=400, detail="email and password required")
    jwt = await kiri_login(email, password)
    clones = await kiri_list_clones(jwt)
    # Strip sensitive/internal fields; return only what the picker needs.
    safe_clones = [
        {
            "id": c.get("id"),
            "name": c.get("name") or f"Clone {c.get('id')}",
            "status": c.get("status"),
            "gender": (c.get("gender") or "").upper() or "MALE",
            "duration": c.get("duration"),
            "created_at": c.get("created_at"),
        }
        for c in clones
        if c.get("status") == "ready"
    ]
    return {"jwt": jwt, "clones": safe_clones, "total": len(safe_clones)}


class KiriClonePreviewRequest(BaseModel):
    text: str
    voice_clone_id: int
    jwt: str


@api_router.post("/kiri-clone-preview")
async def kiri_clone_preview(req: KiriClonePreviewRequest):
    """Preview a Kiri voice clone using the user's stored JWT."""
    audio_bytes = await synthesize_kiri_clone(req.text, req.voice_clone_id, req.jwt)
    is_wav = audio_bytes[:4] == b"RIFF"
    return Response(content=audio_bytes, media_type="audio/wav" if is_wav else "audio/mpeg")




@api_router.get("/kiri-voices")
async def list_kiri_voices():
    """List available Kiri TTS voices (Khmer-native)."""
    if not KIRI_TTS_API_KEY:
        return {"voices": [], "total": 0, "enabled": False}
    return {"voices": KIRI_TTS_VOICES, "total": len(KIRI_TTS_VOICES), "enabled": True}


class KiriTTSRequest(BaseModel):
    text: str
    voice_name: str = "Kiri"


@api_router.post("/kiri-tts-preview")
async def preview_kiri_tts(req: KiriTTSRequest):
    """Preview a Kiri TTS voice. Kiri returns WAV (mislabelled as audio/mpeg)."""
    if not KIRI_TTS_API_KEY:
        raise HTTPException(status_code=400, detail="Kiri TTS not configured")
    audio_bytes = await synthesize_kiri_tts(req.text, req.voice_name)
    # First 4 bytes of WAV = "RIFF"; if so return audio/wav, else audio/mpeg
    is_wav = audio_bytes[:4] == b"RIFF"
    return Response(content=audio_bytes, media_type="audio/wav" if is_wav else "audio/mpeg")


async def synthesize_gemini_tts(text: str, voice_name: str) -> bytes:
    """Synthesize speech using Gemini TTS. Returns WAV bytes.

    Uses the async client (client.aio) and wraps the call in asyncio.wait_for
    so a stalled API request cannot block the FastAPI event loop forever — a
    single hang would otherwise freeze the entire 'Combine' pipeline because
    Gemini TTS is run sequentially with a 7s gap between segments.
    """
    import wave, io
    from google import genai
    from google.genai import types as gtypes

    client = genai.Client(api_key=GEMINI_TTS_API_KEY)
    # Gemini TTS sometimes misinterprets non-Latin text (Khmer, Thai, Lao...) as
    # an instruction prompt and refuses with 400 INVALID_ARGUMENT: "Model tried
    # to generate text, but it should only be used for TTS."
    # Prefixing with "Say:" forces TTS mode regardless of language/script.
    # If the caller already passed a tagged prompt like "[drama] ...", keep it.
    prompt = text if text.lstrip().startswith(("[", "Say:")) else f"Say: {text}"
    try:
        response = await asyncio.wait_for(
            client.aio.models.generate_content(
                model='gemini-2.5-flash-preview-tts',
                contents=prompt,
                config=gtypes.GenerateContentConfig(
                    response_modalities=['AUDIO'],
                    speech_config=gtypes.SpeechConfig(
                        voice_config=gtypes.VoiceConfig(
                            prebuilt_voice_config=gtypes.PrebuiltVoiceConfig(
                                voice_name=voice_name,
                            )
                        )
                    ),
                ),
            ),
            timeout=90.0,
        )
    except asyncio.TimeoutError:
        raise Exception("Gemini TTS request timed out after 90s")
    if not response.candidates or not response.candidates[0].content or not response.candidates[0].content.parts:
        raise Exception("Gemini TTS returned empty response")
    pcm_data = response.candidates[0].content.parts[0].inline_data.data
    # Convert PCM to WAV
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm_data)
    return buf.getvalue()




# Auto-process: transcribe + translate, then auto-assign actors to VoxCPM clone.
# (Audio generation is NOT done here — user clicks "Combine" to render with VoxCPM.)
@api_router.post("/projects/{project_id}/auto-process")
async def auto_process(project_id: str, speed: int = Query(2), target_language: str = Query("km"), bg_volume: int = Query(0), voice_volume: int = Query(100), voice_duck: bool = Query(True), authorization: str = Header(None)):
    from emergentintegrations.llm.openai import OpenAISpeechToText
    from emergentintegrations.llm.chat import LlmChat, UserMessage
    
    user = await get_current_user(authorization)
    project = strip_oid(await db.projects.find_one({"project_id": project_id, "user_id": user.user_id}))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if not project.get("original_file_path"):
        raise HTTPException(status_code=400, detail="No file uploaded")
    
    # Prevent double-click: skip if already processing
    qs = queue_status.get(project_id, {})
    if qs.get("status") == "processing":
        return {"status": "processing", "message": "Already processing. Please wait..."}
    
    import time as _time
    queue_status[project_id] = {"position": 0, "status": "processing", "step": "starting", "progress": 0, "total": 2, "started_at": _time.time()}
    
    auth_header = f"Bearer {authorization.split('Bearer ')[-1] if 'Bearer ' in (authorization or '') else authorization}"
    
    async def _auto_process_background():
        nonlocal project
        try:
            # Step 1: Transcribe (if not done)
            if project.get("status") in ["created", "uploaded"]:
                queue_status[project_id].update({"step": "transcribing", "progress": 0, "total": 2})
                await db.projects.update_one(
                    {"project_id": project_id},
                    {"$set": {"status": "transcribing", "updated_at": datetime.now(timezone.utc).isoformat()}}
                )
                await transcribe_segments(project_id, authorization=auth_header)
                project = await db.projects.find_one({"project_id": project_id}, {"_id": 0})
            
            # Step 2: Translate (if not done)
            if project.get("status") == "transcribed":
                queue_status[project_id].update({"step": "translating", "progress": 1, "total": 2})
                await translate_segments(project_id, target_language=target_language, authorization=auth_header)
                project = await db.projects.find_one({"project_id": project_id}, {"_id": 0})

            # Step 3: Auto-assign every detected actor to VoxCPM clone + extract a
            # clean 5-second reference clip from each actor's longest segment so
            # the user can click "Combine" right away without manually picking
            # voices or uploading reference audio.
            if project.get("status") == "translated":
                queue_status[project_id].update({"step": "preparing_voxcpm", "progress": 2, "total": 2})
                try:
                    actors = list(project.get("actors", []))
                    segments = project.get("segments", [])
                    changed = False
                    for actor in actors:
                        if actor.get("tts_provider") and actor.get("voxcpm_reference_audio"):
                            continue
                        actor["tts_provider"] = "voxcpm"
                        # Build a default style instruction based on gender so the
                        # voice still sounds reasonable if the auto-extracted clip
                        # is too noisy to clone from.
                        if not actor.get("voxcpm_instruction"):
                            gender = actor.get("gender", "female")
                            age = actor.get("age_category") or "adult"
                            actor["voxcpm_instruction"] = (
                                f"A {age} {'male' if gender == 'male' else 'female'} voice"
                            )
                        actor["voxcpm_cfg"] = actor.get("voxcpm_cfg", 2.0)
                        try:
                            ref_path = await ensure_actor_voxcpm_reference(project, actor, segments)
                            if ref_path:
                                # Store as a path relative to LOCAL_STORAGE_DIR (same
                                # convention as voxcpm uploads) so the synth code can
                                # resolve it on the next Combine.
                                rel = str(Path(ref_path).relative_to(LOCAL_STORAGE_DIR)) if str(ref_path).startswith(str(LOCAL_STORAGE_DIR)) else ref_path
                                actor["voxcpm_reference_audio"] = rel
                        except Exception as ref_err:
                            logger.warning(f"Auto VoxCPM reference extraction failed for actor {actor.get('id')}: {ref_err}")
                        changed = True
                    if changed:
                        await db.projects.update_one(
                            {"project_id": project_id},
                            {"$set": {"actors": actors, "updated_at": datetime.now(timezone.utc).isoformat()}}
                        )
                    # Mark as ready for the user to Combine (no audio generated yet)
                    await db.projects.update_one(
                        {"project_id": project_id},
                        {"$set": {"status": "translated", "updated_at": datetime.now(timezone.utc).isoformat()}}
                    )
                except Exception as prep_err:
                    logger.warning(f"VoxCPM auto-prep failed (continuing — user can still Combine): {prep_err}")

            queue_status[project_id] = {"position": 0, "status": "done", "step": "done"}
            
        except Exception as e:
            queue_status[project_id] = {"position": 0, "status": "error", "step": "error"}
            logger.error(f"Auto-process error: {e}")
            await db.projects.update_one(
                {"project_id": project_id},
                {"$set": {"status": "error", "updated_at": datetime.now(timezone.utc).isoformat()}}
            )
    
    asyncio.create_task(_auto_process_background())
    return {"status": "processing", "message": "Auto-processing started. Detecting speakers + translating + preparing VoxCPM clones..."}

# ============================================================
# TOOLS API ENDPOINTS (standalone video/audio tools)
# ============================================================

TOOLS_OUTPUT_DIR = LOCAL_STORAGE_DIR / "tools_output"
TOOLS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_VIDEO_DURATION = 600  # 10 minutes

async def check_video_duration(video_path: str):
    """Raise error if video is longer than 10 minutes."""
    duration = get_media_duration(video_path)
    if duration > MAX_VIDEO_DURATION:
        raise HTTPException(status_code=400, detail=f"Video too long ({int(duration // 60)}min {int(duration % 60)}s). Max 10 minutes.")

# 1. Add Subtitles
@api_router.post("/tools/add-subtitles")
async def tool_add_subtitles(video: UploadFile = File(...), srt: UploadFile = File(...),
    font_size: int = Form(24), font_color: str = Form("white"), position: str = Form("bottom"),
    authorization: str = Header(None)):
    await get_current_user(authorization)
    with tempfile.TemporaryDirectory() as tmp:
        vid_path = os.path.join(tmp, f"input_{video.filename}")
        srt_path = os.path.join(tmp, f"subs.srt")
        out_name = f"subtitled_{uuid.uuid4().hex[:8]}.mp4"
        out_path = str(TOOLS_OUTPUT_DIR / out_name)
        with open(vid_path, "wb") as f: f.write(await video.read())
        with open(srt_path, "wb") as f: f.write(await srt.read())
        await check_video_duration(vid_path)
        y_pos = "10" if position == "top" else "(h-text_h)/2" if position == "center" else "h-th-20"
        style = f"FontSize={font_size},PrimaryColour=&H00{'FFFFFF' if font_color=='white' else 'FFFF00' if font_color=='yellow' else '00FF00' if font_color=='green' else '00FFFF'}&"
        cmd = ["ffmpeg", "-y", "-i", vid_path, "-vf", f"subtitles={srt_path}:force_style='{style}'", "-c:a", "copy", out_path]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise HTTPException(status_code=500, detail=f"FFmpeg error: {r.stderr[:300]}")
    return {"download_url": f"/api/tools/download/{out_name}"}

# 2. Translate SRT
@api_router.post("/tools/translate-srt")
async def tool_translate_srt(srt: UploadFile = File(...), target_language: str = Form("km"), authorization: str = Header(None)):
    from emergentintegrations.llm.chat import LlmChat, UserMessage
    await get_current_user(authorization)
    content = (await srt.read()).decode("utf-8", errors="replace")
    # Parse SRT lines
    lines = content.strip().split("\n")
    text_lines = [l for l in lines if l.strip() and not l.strip().isdigit() and "-->" not in l]
    if not text_lines:
        raise HTTPException(status_code=400, detail="No text found in SRT")
    target_name = LANGUAGE_NAMES.get(target_language, target_language)
    chat = make_llm_chat(api_key=EMERGENT_LLM_KEY, session_id=f"srt_{uuid.uuid4().hex[:6]}",
        system_message=f"Translate the following subtitles to {target_name}. Keep the same number of lines. Return ONLY the translated lines, one per line.")
    # Gemini 3.1 Pro — best for Khmer/Asian SRT translation
    chat.with_model("gemini", "gemini-3.1-pro-preview")
    result = await chat.send_message(UserMessage(text="\n".join(text_lines)))
    translated_lines = result.strip().split("\n")
    # Rebuild SRT with translated lines
    output_lines = []
    text_idx = 0
    for l in lines:
        if l.strip() and not l.strip().isdigit() and "-->" not in l and text_idx < len(translated_lines):
            output_lines.append(translated_lines[text_idx])
            text_idx += 1
        else:
            output_lines.append(l)
    out_name = f"translated_{uuid.uuid4().hex[:8]}.srt"
    out_path = str(TOOLS_OUTPUT_DIR / out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(output_lines))
    return {"download_url": f"/api/tools/download/{out_name}"}

# 2b. Translate Text
class TranslateTextReq(BaseModel):
    text: str
    target_language: str = "km"

@api_router.post("/tools/translate-text")
async def tool_translate_text(req: TranslateTextReq, authorization: str = Header(None)):
    from emergentintegrations.llm.chat import LlmChat, UserMessage
    await get_current_user(authorization)
    target_name = LANGUAGE_NAMES.get(req.target_language, req.target_language)
    chat = make_llm_chat(api_key=EMERGENT_LLM_KEY, session_id=f"txt_{uuid.uuid4().hex[:6]}",
        system_message=f"Translate the text to {target_name}. Return ONLY the translation, nothing else.")
    # Gemini 3.1 Pro — best for Khmer/Asian text translation
    chat.with_model("gemini", "gemini-3.1-pro-preview")
    result = await chat.send_message(UserMessage(text=req.text))
    return {"translated": result.strip()}

# 3. Trim Video
@api_router.post("/tools/trim-video")
async def tool_trim_video(video: UploadFile = File(...), start_time: str = Form("00:00:00"), end_time: str = Form("00:00:30"),
    authorization: str = Header(None)):
    await get_current_user(authorization)
    with tempfile.TemporaryDirectory() as tmp:
        vid_path = os.path.join(tmp, f"input_{video.filename}")
        ext = video.filename.split(".")[-1] if "." in video.filename else "mp4"
        out_name = f"trimmed_{uuid.uuid4().hex[:8]}.{ext}"
        out_path = str(TOOLS_OUTPUT_DIR / out_name)
        with open(vid_path, "wb") as f: f.write(await video.read())
        await check_video_duration(vid_path)
        cmd = ["ffmpeg", "-y", "-i", vid_path, "-ss", start_time, "-to", end_time, "-c", "copy", out_path]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise HTTPException(status_code=500, detail=f"FFmpeg error: {r.stderr[:300]}")
    return {"download_url": f"/api/tools/download/{out_name}"}

# 4. AI Clips
@api_router.post("/tools/ai-clips")
async def tool_ai_clips(video: UploadFile = File(...), clip_count: int = Form(3), clip_duration: int = Form(30),
    authorization: str = Header(None)):
    from emergentintegrations.llm.openai import OpenAISpeechToText
    from emergentintegrations.llm.chat import LlmChat, UserMessage
    await get_current_user(authorization)
    with tempfile.TemporaryDirectory() as tmp:
        vid_path = os.path.join(tmp, f"input_{video.filename}")
        audio_path = os.path.join(tmp, "audio.wav")
        with open(vid_path, "wb") as f: f.write(await video.read())
        await check_video_duration(vid_path)
        # Get duration
        duration = get_media_duration(vid_path)
        if duration < clip_duration:
            raise HTTPException(status_code=400, detail=f"Video too short ({duration:.0f}s) for {clip_duration}s clips")
        # Extract audio for transcription
        subprocess.run(["ffmpeg", "-y", "-i", vid_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_path], capture_output=True)
        # Transcribe
        stt = OpenAISpeechToText(api_key=EMERGENT_LLM_KEY)
        with open(audio_path, "rb") as af:
            response = await stt.transcribe(file=af, model="whisper-1", response_format="verbose_json")
        segments = response.segments if hasattr(response, 'segments') else []
        # Ask GPT to pick best moments
        seg_text = "\n".join([f"{s['start']:.1f}-{s['end']:.1f}: {s['text']}" for s in segments])
        chat = make_llm_chat(api_key=EMERGENT_LLM_KEY, session_id=f"clips_{uuid.uuid4().hex[:6]}",
            system_message=f"""Pick the {clip_count} most interesting/engaging moments from this video transcript.
Each clip should be about {clip_duration} seconds long. Video is {duration:.0f}s total.
Return ONLY a JSON array: [{{"start": 10.0, "end": 40.0, "reason": "..."}}]""")
        # Claude Sonnet 4.6 — best at picking interesting moments / engagement analysis
        chat.with_model("anthropic", "claude-sonnet-4-6")
        result = await chat.send_message(UserMessage(text=seg_text))
        clips_data = []
        try:
            start_i = result.index("[")
            end_i = result.rindex("]") + 1
            clips_data = json.loads(result[start_i:end_i])
        except Exception:
            # Fallback: evenly spaced clips
            step = duration / (clip_count + 1)
            clips_data = [{"start": round(step * (i+1) - clip_duration/2, 1), "end": round(step * (i+1) + clip_duration/2, 1)} for i in range(clip_count)]
        # Cut clips
        output_clips = []
        for i, c in enumerate(clips_data[:clip_count]):
            clip_name = f"clip_{uuid.uuid4().hex[:8]}_{i+1}.mp4"
            clip_path = str(TOOLS_OUTPUT_DIR / clip_name)
            start = max(0, float(c.get("start", 0)))
            end = min(duration, float(c.get("end", start + clip_duration)))
            cmd = ["ffmpeg", "-y", "-i", vid_path, "-ss", str(start), "-to", str(end), "-c", "copy", clip_path]
            subprocess.run(cmd, capture_output=True)
            output_clips.append({"url": f"/api/tools/download/{clip_name}", "start": round(start, 1), "end": round(end, 1)})
    return {"clips": output_clips}

# 5. Text to Speech
class TTSReq(BaseModel):
    text: str
    voice: str = "dara"
    speed: int = 0

@api_router.post("/tools/text-to-speech")
async def tool_text_to_speech(req: TTSReq, authorization: str = Header(None)):
    await get_current_user(authorization)
    out_path = os.path.join(tempfile.gettempdir(), f"tts_{uuid.uuid4().hex}.wav")
    voice_id = req.voice
    if is_mms_voice(voice_id):
        mms_speed = (1.0 + req.speed / 100.0) * 1.0
        generate_mms_tts(req.text, out_path, speed=max(0.5, mms_speed), female=is_mms_female(voice_id))
    else:
        # Edge TTS - resolve any voice ID to full Edge TTS name
        import edge_tts
        edge_voice = resolve_edge_voice_name(voice_id)
        rate = f"+{req.speed}%" if req.speed >= 0 else f"{req.speed}%"
        out_mp3 = out_path.replace(".wav", ".mp3")
        communicate = edge_tts.Communicate(req.text, voice=edge_voice, rate=rate)
        await communicate.save(out_mp3)
        out_path = out_mp3
    with open(out_path, "rb") as f:
        data = f.read()
    os.unlink(out_path)
    media = "audio/wav" if out_path.endswith(".wav") else "audio/mpeg"
    return Response(content=data, media_type=media)

# 6. Resize Video
@api_router.post("/tools/resize-video")
async def tool_resize_video(video: UploadFile = File(...), resolution: str = Form("1920:1080"),
    authorization: str = Header(None)):
    await get_current_user(authorization)
    with tempfile.TemporaryDirectory() as tmp:
        vid_path = os.path.join(tmp, f"input_{video.filename}")
        out_name = f"resized_{uuid.uuid4().hex[:8]}.mp4"
        out_path = str(TOOLS_OUTPUT_DIR / out_name)
        with open(vid_path, "wb") as f: f.write(await video.read())
        await check_video_duration(vid_path)
        cmd = ["ffmpeg", "-y", "-i", vid_path, "-vf", f"scale={resolution}:force_original_aspect_ratio=decrease,pad={resolution}:(ow-iw)/2:(oh-ih)/2", "-c:a", "copy", out_path]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise HTTPException(status_code=500, detail=f"FFmpeg error: {r.stderr[:300]}")
    return {"download_url": f"/api/tools/download/{out_name}"}

# 7. Convert Video
@api_router.post("/tools/convert-video")
async def tool_convert_video(video: UploadFile = File(...), output_format: str = Form("mp4"),
    authorization: str = Header(None)):
    await get_current_user(authorization)
    with tempfile.TemporaryDirectory() as tmp:
        vid_path = os.path.join(tmp, f"input_{video.filename}")
        out_name = f"converted_{uuid.uuid4().hex[:8]}.{output_format}"
        out_path = str(TOOLS_OUTPUT_DIR / out_name)
        with open(vid_path, "wb") as f: f.write(await video.read())
        await check_video_duration(vid_path)
        if output_format in ("mp3", "wav"):
            cmd = ["ffmpeg", "-y", "-i", vid_path, "-vn", out_path]
        else:
            cmd = ["ffmpeg", "-y", "-i", vid_path, "-c:v", "libx264", "-c:a", "aac", out_path]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise HTTPException(status_code=500, detail=f"FFmpeg error: {r.stderr[:300]}")
    return {"download_url": f"/api/tools/download/{out_name}"}

# Tools file download
@api_router.get("/tools/download/{filename}")
async def tool_download(filename: str):
    file_path = TOOLS_OUTPUT_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    ext = filename.split(".")[-1].lower()
    ct_map = {"mp4": "video/mp4", "mov": "video/quicktime", "avi": "video/x-msvideo", "webm": "video/webm",
              "mkv": "video/x-matroska", "mp3": "audio/mpeg", "wav": "audio/wav", "srt": "text/plain"}
    with open(file_path, "rb") as f:
        data = f.read()
    return Response(content=data, media_type=ct_map.get(ext, "application/octet-stream"),
                    headers={"Content-Disposition": f"attachment; filename={filename}"})

# 8. Voice Replace (Demucs + Whisper + GPT + TTS + Mix)
@api_router.post("/tools/voice-replace")
async def tool_voice_replace(video: UploadFile = File(...), extra_text: str = Form(""),
    voice: str = Form("dara"), target_language: str = Form("km"), authorization: str = Header(None)):
    from emergentintegrations.llm.openai import OpenAISpeechToText
    from emergentintegrations.llm.chat import LlmChat, UserMessage
    user = await get_current_user(authorization)
    
    with tempfile.TemporaryDirectory() as tmp:
        vid_path = os.path.join(tmp, f"input_{video.filename}")
        audio_path = os.path.join(tmp, "audio.wav")
        bg_path = os.path.join(tmp, "background.wav")
        tts_path = os.path.join(tmp, "tts_output.wav")
        with open(vid_path, "wb") as f: f.write(await video.read())
        await check_video_duration(vid_path)
        
        # Step 1: Extract audio
        subprocess.run(["ffmpeg", "-y", "-i", vid_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_path], capture_output=True)
        
        # Step 2: Demucs vocal removal (get background only)
        logger.info("Voice Replace: Running Demucs...")
        import shutil as sh
        try:
            bg_bytes = await asyncio.get_event_loop().run_in_executor(None, _ctx_run(lambda: extract_background_audio(vid_path)))
            if bg_bytes:
                with open(bg_path, "wb") as bgf:
                    bgf.write(bg_bytes)
            else:
                sh.copy2(audio_path, bg_path)
        except Exception as e:
            logger.warning(f"Demucs failed: {e}, using original audio as background")
            sh.copy2(audio_path, bg_path)
        
        # Step 3: Transcribe with Whisper
        logger.info("Voice Replace: Transcribing...")
        stt = OpenAISpeechToText(api_key=EMERGENT_LLM_KEY)
        with open(audio_path, "rb") as af:
            response = await stt.transcribe(file=af, model="whisper-1", response_format="verbose_json")
        original_text = response.text if hasattr(response, 'text') else str(response)
        
        # Step 4: GPT rewrite + add extra text
        logger.info("Voice Replace: GPT rewriting...")
        target_name = LANGUAGE_NAMES.get(target_language, target_language)
        prompt_text = f"Original speech:\n{original_text}"
        if extra_text.strip():
            prompt_text += f"\n\nAdditional text to include:\n{extra_text}"
        
        chat = make_llm_chat(api_key=EMERGENT_LLM_KEY, session_id=f"vr_{uuid.uuid4().hex[:6]}",
            system_message=f"Rewrite and translate the following speech into {target_name}. Make it sound natural and professional. If additional text is provided, incorporate it naturally. Return ONLY the translated text.")
        # Gemini 3.1 Pro — best for Khmer/Asian speech rewriting
        chat.with_model("gemini", "gemini-3.1-pro-preview")
        final_text = await chat.send_message(UserMessage(text=prompt_text))
        logger.info(f"Voice Replace: Final text ({len(final_text)} chars)")
        
        # Step 5: Generate TTS
        logger.info(f"Voice Replace: Generating TTS with {voice}...")
        voice_id = voice
        if is_mms_voice(voice_id):
            mms_speed = 1.0
            generate_mms_tts(final_text.strip(), tts_path, speed=mms_speed, female=is_mms_female(voice_id))
        else:
            import edge_tts
            edge_voice = resolve_edge_voice_name(voice_id)
            tts_mp3 = tts_path.replace(".wav", ".mp3")
            communicate = edge_tts.Communicate(final_text.strip(), voice=edge_voice)
            await communicate.save(tts_mp3)
            subprocess.run(["ffmpeg", "-y", "-i", tts_mp3, tts_path], capture_output=True)
        
        # Step 6: Mix TTS + background
        logger.info("Voice Replace: Mixing...")
        out_name = f"voice_replaced_{uuid.uuid4().hex[:8]}.mp4"
        out_path = str(TOOLS_OUTPUT_DIR / out_name)
        
        is_video = video.filename.lower().endswith(('.mp4', '.mov', '.avi', '.mkv', '.webm'))
        if is_video:
            mixed_audio = os.path.join(tmp, "mixed.wav")
            cmd_mix = ["ffmpeg", "-y", "-i", bg_path, "-i", tts_path,
                       "-filter_complex", "[0:a]volume=0.3[bg];[1:a]volume=1.0[voice];[bg][voice]amix=inputs=2:duration=longest[out]",
                       "-map", "[out]", mixed_audio]
            subprocess.run(cmd_mix, capture_output=True)
            cmd_final = ["ffmpeg", "-y", "-i", vid_path, "-i", mixed_audio,
                         "-c:v", "copy", "-map", "0:v:0", "-map", "1:a:0", "-shortest", out_path]
            subprocess.run(cmd_final, capture_output=True)
        else:
            out_name = out_name.replace(".mp4", ".wav")
            out_path = str(TOOLS_OUTPUT_DIR / out_name)
            cmd_mix = ["ffmpeg", "-y", "-i", bg_path, "-i", tts_path,
                       "-filter_complex", "[0:a]volume=0.3[bg];[1:a]volume=1.0[voice];[bg][voice]amix=inputs=2:duration=longest[out]",
                       "-map", "[out]", out_path]
            subprocess.run(cmd_mix, capture_output=True)
        
        logger.info(f"Voice Replace: Done! Output: {out_name}")
    return {"download_url": f"/api/tools/download/{out_name}"}

# 9. Add Logo
@api_router.post("/tools/add-logo")
async def tool_add_logo(video: UploadFile = File(...), logo: UploadFile = File(...),
    position_x: int = Form(80), position_y: int = Form(5),
    logo_size: int = Form(15), opacity: int = Form(100),
    authorization: str = Header(None)):
    await get_current_user(authorization)
    with tempfile.TemporaryDirectory() as tmp:
        vid_path = os.path.join(tmp, f"input_{video.filename}")
        logo_path = os.path.join(tmp, f"logo_{logo.filename}")
        out_name = f"logo_{uuid.uuid4().hex[:8]}.mp4"
        out_path = str(TOOLS_OUTPUT_DIR / out_name)
        with open(vid_path, "wb") as f: f.write(await video.read())
        await check_video_duration(vid_path)
        with open(logo_path, "wb") as f: f.write(await logo.read())
        
        # Convert percent position to FFmpeg overlay expression
        # position_x and position_y are 0-100 percent of video
        px = max(0, min(100, position_x))
        py = max(0, min(100, position_y))
        overlay_x = f"(W-w)*{px}/100"
        overlay_y = f"(H-h)*{py}/100"
        overlay_pos = f"{overlay_x}:{overlay_y}"
        
        # Build FFmpeg filter
        alpha = opacity / 100.0
        scale_filter = f"[1:v]scale=iw*{logo_size}/100:-1"
        if alpha < 1.0:
            scale_filter += f",format=rgba,colorchannelmixer=aa={alpha}"
        scale_filter += "[logo]"
        
        filter_complex = f"{scale_filter};[0:v][logo]overlay={overlay_pos}[out]"
        
        cmd = ["ffmpeg", "-y", "-i", vid_path, "-i", logo_path,
               "-filter_complex", filter_complex, "-map", "[out]", "-map", "0:a?",
               "-c:a", "copy", out_path]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise HTTPException(status_code=500, detail=f"FFmpeg error: {r.stderr[:300]}")
    return {"download_url": f"/api/tools/download/{out_name}"}


@api_router.post("/tools/extract-voice")
async def tool_extract_voice(file: UploadFile = File(...), authorization: str = Header(None)):
    """Extract voice only from video/audio — remove background music/sfx using Demucs AI. Output MP3."""
    await get_current_user(authorization)
    with tempfile.TemporaryDirectory() as tmp:
        ext = file.filename.split(".")[-1].lower() if "." in file.filename else "mp4"
        input_path = os.path.join(tmp, f"input.{ext}")
        with open(input_path, "wb") as f:
            f.write(await file.read())

        # Extract audio as 44100Hz stereo WAV (Demucs requirement)
        audio_44k = os.path.join(tmp, "audio_44k.wav")
        cmd1 = ["ffmpeg", "-y", "-i", input_path, "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", audio_44k]
        r1 = subprocess.run(cmd1, capture_output=True, text=True, timeout=120)
        if r1.returncode != 0 or not os.path.exists(audio_44k):
            raise HTTPException(status_code=500, detail="Failed to extract audio from file")

        # Use Demucs to extract vocals
        vocals_path = await asyncio.get_event_loop().run_in_executor(
            None, _ctx_run(lambda: extract_vocals_for_transcription(audio_44k))
        )

        if not os.path.exists(vocals_path):
            raise HTTPException(status_code=500, detail="Demucs vocal extraction failed")

        # Convert to MP3
        out_name = f"voice_{uuid.uuid4().hex[:8]}.mp3"
        out_path = str(TOOLS_OUTPUT_DIR / out_name)
        cmd2 = ["ffmpeg", "-y", "-i", vocals_path, "-codec:a", "libmp3lame", "-q:a", "2", out_path]
        r2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=60)
        if r2.returncode != 0:
            raise HTTPException(status_code=500, detail=f"MP3 conversion failed: {r2.stderr[:200]}")

    return {"download_url": f"/api/tools/download/{out_name}"}



app.include_router(api_router)
app.add_middleware(CORSMiddleware, allow_credentials=True, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Serve frontend build in production (Railway/Docker)
FRONTEND_BUILD = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "build")
if os.path.isdir(FRONTEND_BUILD):
    from starlette.staticfiles import StaticFiles
    from starlette.responses import FileResponse

    @app.get("/shared/{path:path}")
    async def serve_shared_page(path: str):
        return FileResponse(os.path.join(FRONTEND_BUILD, "index.html"))

    @app.get("/dashboard")
    @app.get("/editor/{path:path}")
    async def serve_spa_routes(path: str = ""):
        return FileResponse(os.path.join(FRONTEND_BUILD, "index.html"))

    app.mount("/", StaticFiles(directory=FRONTEND_BUILD, html=True), name="frontend")

async def colab_keepalive_loop():
    """Ping the Colab GPU helper's /health every COLAB_KEEPALIVE_SECONDS so the
    free Colab kernel + ngrok tunnel never go idle. This removes the ~100s
    cold-start penalty on the first Demucs/diarize request of each session."""
    if not COLAB_GPU_URL:
        return
    interval = max(20, COLAB_KEEPALIVE_SECONDS)
    _colab_keepalive["enabled"] = True
    _colab_keepalive["interval_s"] = interval
    headers = {"ngrok-skip-browser-warning": "1"}
    if COLAB_GPU_SECRET:
        headers["X-Voxidub-Secret"] = COLAB_GPU_SECRET
    logger.info(f"Colab keep-alive started — pinging {COLAB_GPU_URL}/health every {interval}s")
    prev_ok = None
    async with httpx.AsyncClient(timeout=15) as ac:
        while True:
            try:
                r = await ac.get(f"{COLAB_GPU_URL}/health", headers=headers)
                ok = (r.status_code == 200)
                _colab_keepalive["last_ping_at"] = datetime.now(timezone.utc).isoformat()
                _colab_keepalive["last_ok"] = ok
                _colab_keepalive["consecutive_failures"] = 0 if ok else _colab_keepalive["consecutive_failures"] + 1
                if ok != prev_ok:
                    logger.info(f"Colab keep-alive: {'WARM' if ok else f'DOWN (HTTP {r.status_code})'}")
                    prev_ok = ok
            except Exception as e:
                _colab_keepalive["last_ping_at"] = datetime.now(timezone.utc).isoformat()
                _colab_keepalive["last_ok"] = False
                _colab_keepalive["consecutive_failures"] += 1
                if prev_ok is not False:
                    logger.info(f"Colab keep-alive: unreachable ({str(e)[:80]})")
                    prev_ok = False
            await asyncio.sleep(interval)


@app.on_event("startup")
async def startup():
    logger.info("Storage initialized (local)")
    # Preload SpeechBrain ONLY if explicitly enabled (PRELOAD_SPEAKER_MODEL=true).
    # By default we DON'T preload, because speaker diarization is offloaded to the
    # user's own Colab GPU — eagerly importing torch + loading the ECAPA model at
    # boot can OOM-crash low-memory (1Gi) production pods, which takes the WHOLE API
    # down (including /auth/* → users see "Authentication failed"). The model still
    # lazy-loads on demand via get_speaker_classifier() if a CPU fallback is needed.
    if os.environ.get("PRELOAD_SPEAKER_MODEL", "false").strip().lower() in ("1", "true", "yes", "on"):
        try:
            asyncio.get_event_loop().run_in_executor(None, get_speaker_classifier)
        except Exception as e:
            logger.warning(f"SpeechBrain preload skipped (may not be available): {e}")
    else:
        logger.info("SpeechBrain preload disabled (lightweight boot; diarization runs on user GPU)")
    # Keep the optional Colab GPU helper warm so the first Demucs/diarize call
    # of a session doesn't pay the ~100s cold-start penalty.
    if COLAB_GPU_URL:
        asyncio.create_task(colab_keepalive_loop())
    # Disk saver: free heavy MEDIA files (NOT the user's work) for projects that
    # have been inactive beyond MEDIA_RETENTION_HOURS, plus stale tools outputs.
    # Whole-project deletion (auto_cleanup_old_projects, below) stays DISABLED.
    asyncio.create_task(auto_cleanup_old_media())


async def auto_cleanup_old_media():
    """Loop wrapper around _media_cleanup_sweep — frees disk WITHOUT losing the
    user's work (segments/translations are kept; only heavy media is removed).
    Tunable via env MEDIA_RETENTION_HOURS / CLEANUP_INTERVAL_MIN."""
    retention = float(os.environ.get("MEDIA_RETENTION_HOURS", "6"))
    interval_min = float(os.environ.get("CLEANUP_INTERVAL_MIN", "30"))
    await asyncio.sleep(60)  # let startup settle before first sweep
    logger.info(f"Media auto-cleanup active — clearing media for projects idle > {retention}h every {interval_min}min")
    while True:
        freed = await _media_cleanup_sweep(retention)
        if freed:
            logger.info(f"Media auto-cleanup: cleared media for {freed} project(s) idle > {retention}h (work preserved)")
        await asyncio.sleep(interval_min * 60)


_MEDIA_FIELDS = ["original_file_path", "dubbed_audio_path", "dubbed_video_path",
                 "extracted_audio_path", "bg_audio_path"]


async def _media_cleanup_sweep(retention_hours: float, user_id: str = None) -> int:
    """One disk-cleanup pass. Clears heavy MEDIA files (NOT segments/translations)
    for projects whose `updated_at` is older than retention_hours, plus stale
    tools-output files. Keeps the project doc + the user's work; sets media_expired
    so the UI can prompt a re-upload. If user_id is given, only that user's projects
    are swept (used by the on-demand endpoint). Returns count cleaned. Never raises."""
    import time as _time
    freed = 0
    try:
        cutoff_str = (datetime.now(timezone.utc) - timedelta(hours=retention_hours)).isoformat()
        gcs_on = gcs_storage.gcs_enabled()
        query = {
            "updated_at": {"$lt": cutoff_str},
            "$or": [{f: {"$nin": [None, ""]}} for f in _MEDIA_FIELDS],
        }
        if gcs_on:
            # Cloud copy persists, so a project only needs local-eviction once.
            query["local_evicted"] = {"$ne": True}
        if user_id:
            query["user_id"] = user_id
        projection = {"_id": 0, "project_id": 1, "user_id": 1}
        projection.update({f: 1 for f in _MEDIA_FIELDS})
        stale = await db.projects.find(query, projection).to_list(length=500)
        for proj in stale:
            unset = {}
            evicted_any = False
            for f in _MEDIA_FIELDS:
                p = proj.get(f)
                if p:
                    try:
                        # With cloud storage on, drop ONLY the local working copy
                        # (keep the durable cloud copy); otherwise delete for good.
                        delete_object(p, local_only=gcs_on)
                    except Exception:
                        pass
                    evicted_any = True
                    if not gcs_on:
                        unset[f] = ""
            proj_dir = LOCAL_STORAGE_DIR / APP_NAME / "uploads" / str(proj.get("user_id", "")) / str(proj.get("project_id", ""))
            if proj_dir.is_dir():
                try:
                    import shutil
                    shutil.rmtree(proj_dir)
                except Exception:
                    pass
            # Per-line emotion reference clips (voxcpm_line_ref_{project_id}_*.wav)
            try:
                for _lr in LOCAL_STORAGE_DIR.glob(f"voxcpm_line_ref_{proj.get('project_id', '')}_*.wav"):
                    _lr.unlink(missing_ok=True)
            except Exception:
                pass
            if gcs_on:
                # Media still available from the cloud — NOT expired; just mark
                # the local cache as evicted so we don't re-sweep it every pass.
                if evicted_any:
                    await db.projects.update_one(
                        {"project_id": proj["project_id"]},
                        {"$set": {"local_evicted": True}},
                    )
                    freed += 1
            elif unset:
                await db.projects.update_one(
                    {"project_id": proj["project_id"]},
                    {"$unset": unset,
                     "$set": {"media_expired": True, "audio_mix_dirty": True,
                              "updated_at": datetime.now(timezone.utc).isoformat()}},
                )
                freed += 1
        # Sweep stale tools-output downloads (global background pass only).
        try:
            if user_id is None and TOOLS_OUTPUT_DIR.is_dir():
                now_ts = _time.time()
                for f in TOOLS_OUTPUT_DIR.iterdir():
                    if f.is_file() and (now_ts - f.stat().st_mtime) > retention_hours * 3600:
                        try:
                            f.unlink()
                        except Exception:
                            pass
        except Exception:
            pass
    except Exception as e:
        logger.error(f"Media cleanup sweep error: {e}")
    return freed


async def auto_cleanup_old_projects():
    """Delete all projects older than 6 hours (free tier). Runs every 30 minutes."""
    CLEANUP_INTERVAL_HOURS = 0.5
    PROJECT_MAX_AGE_HOURS = 6
    while True:
        try:
            await asyncio.sleep(CLEANUP_INTERVAL_HOURS * 3600)
            cutoff = datetime.now(timezone.utc) - timedelta(hours=PROJECT_MAX_AGE_HOURS)
            cutoff_str = cutoff.isoformat()

            old_projects = await db.projects.find(
                {"created_at": {"$lt": cutoff_str}},
                {"_id": 0, "project_id": 1, "user_id": 1, "title": 1, "original_file_path": 1, "dubbed_audio_path": 1, "dubbed_video_path": 1}
            ).to_list(length=500)

            deleted_count = 0
            # Clean up files first
            for project in old_projects:
                for key in ["original_file_path", "dubbed_audio_path", "dubbed_video_path", "extracted_audio_path"]:
                    file_path = project.get(key)
                    if file_path:
                        try:
                            delete_object(file_path)
                        except Exception:
                            pass
                # Also clean project upload folder
                proj_dir = os.path.join("uploads", "voxidub", project.get("project_id", ""))
                if os.path.isdir(proj_dir):
                    try:
                        import shutil
                        shutil.rmtree(proj_dir)
                    except Exception:
                        pass
                deleted_count += 1

            # Bulk delete from DB
            if old_projects:
                project_ids = [p["project_id"] for p in old_projects]
                await db.projects.delete_many({"project_id": {"$in": project_ids}})

            if deleted_count > 0:
                logger.info(f"Auto-cleanup: deleted {deleted_count} projects older than {PROJECT_MAX_AGE_HOURS} hours")
        except Exception as e:
            logger.error(f"Auto-cleanup error: {e}")


@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()