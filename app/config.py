"""Settings from environment / .env. No secrets are ever written to the database or UI."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

SAMPLES_DIR = ROOT / "samples"
POLICIES_DIR = ROOT / "policies"
UPLOADS_DIR = ROOT / "uploads"
GENERATED_DIR = Path(os.environ.get("GENERATED_DIR", ROOT / "generated"))   # issued certificates
DB_PATH = Path(os.environ.get("DEMO_DB", ROOT / "demo.sqlite3"))

# mock | anthropic | openai  (openai = any OpenAI-compatible server: vLLM, LM Studio, Ollama)
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "mock")

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
ANTHROPIC_BASE_URL = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")

OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:1234/v1")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "not-needed")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "qwen2.5-vl-7b-instruct")

LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "120"))

# Public deployment
DEMO_PASSWORD = os.environ.get("DEMO_PASSWORD", "")          # empty = no login (local use)
# Incoming-case samples (applications, claims, transcripts, drafts) are NOT listed by default: the presenter uploads
# files, e.g. from the downloadable sample pack. Set PRELOAD_SAMPLES=true to list them as ready-made cases again.
PRELOAD_SAMPLES = os.environ.get("PRELOAD_SAMPLES", "false").lower() in ("1", "true", "yes")
ALLOW_UPLOADS = os.environ.get("ALLOW_UPLOADS", "true").lower() in ("1", "true", "yes")

# OCR resolution for scans and photos; lower it on small instances (Render free: 200)
OCR_DPI = int(os.environ.get("OCR_DPI", "300"))
MAX_IMAGE_PX = int(os.environ.get("MAX_IMAGE_PX", "2400"))   # longest side of an uploaded photo

# Version of the analysers. Stored on every case and finding, like analyzer_version in finops.
ANALYZER_VERSION = "2026-12-07.1"
