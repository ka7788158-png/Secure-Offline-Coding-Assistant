"""
OfflineAI Studio — Local FastAPI Backend (V2)

Features:
- Auto-detects OS, RAM, free disk space, and GPU/VRAM (NVIDIA / Apple Silicon / CPU fallback)
- Connects to local Ollama (http://127.0.0.1:11434) for:
    - Listing curated & installed local models with hardware fit checks
    - Real-time streaming model downloads (POST /api/models/pull)
    - Deleting models to free disk space (DELETE /api/models/{model_tag})
    - True multi-turn streaming chat (POST /api/chat)
- Offline PDF upload & local chunk retrieval (no external APIs or cloud uploads)
    - Uses pypdf + lightweight offline TF-IDF/keyword ranking out-of-the-box
      (works instantly with zero extra embedding download; easy to swap in FAISS/sentence-transformers)

Run locally:
    pip install -r requirements.txt
    uvicorn server:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import shutil
import subprocess
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import psutil
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf import PdfReader

OLLAMA_BASE_URL = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB limit
STATIC_DIR = Path(__file__).parent / "static"

# Curated catalog aligned with OfflineAI Studio UI
CURATED_MODELS: list[dict[str, Any]] = [
    {
        "id": "qwen2.5-coder:1.5b",
        "name": "Qwen2.5-Coder 1.5B",
        "category": "Coding",
        "params": "1.5B",
        "disk_gb": 1.0,
        "min_ram_gb": 4,
        "rec_vram_gb": 2,
        "quant": "Q4_K_M",
        "description": "Ultra-light modern coding model — fast even on CPU-only 8 GB laptops.",
    },
    {
        "id": "deepseek-coder:1.3b",
        "name": "DeepSeek-Coder 1.3B",
        "category": "Coding",
        "params": "1.3B",
        "disk_gb": 0.8,
        "min_ram_gb": 4,
        "rec_vram_gb": 2,
        "quant": "Q4_K_M",
        "description": "Quantized Ollama build of the specialized Python coding model from v1.",
    },
    {
        "id": "qwen2.5-coder:7b",
        "name": "Qwen2.5-Coder 7B",
        "category": "Coding",
        "params": "7B",
        "disk_gb": 4.7,
        "min_ram_gb": 12,
        "rec_vram_gb": 6,
        "quant": "Q4_K_M",
        "description": "Strong multi-language coding & debugging sweet spot for 16 GB laptops.",
    },
    {
        "id": "qwen2.5-coder:14b",
        "name": "Qwen2.5-Coder 14B",
        "category": "Coding",
        "params": "14B",
        "disk_gb": 9.0,
        "min_ram_gb": 24,
        "rec_vram_gb": 12,
        "quant": "Q4_K_M",
        "description": "Workstation-grade local coding model for 24–32 GB RAM / 12 GB+ VRAM.",
    },
    {
        "id": "deepseek-r1:1.5b",
        "name": "DeepSeek-R1 Distill 1.5B",
        "category": "Thinking",
        "params": "1.5B",
        "disk_gb": 1.1,
        "min_ram_gb": 4,
        "rec_vram_gb": 2,
        "quant": "Q4_K_M",
        "description": "Compact step-by-step reasoning for math, logic, and DSA dry runs.",
    },
    {
        "id": "deepseek-r1:7b",
        "name": "DeepSeek-R1 Distill 7B",
        "category": "Thinking",
        "params": "7B",
        "disk_gb": 4.7,
        "min_ram_gb": 12,
        "rec_vram_gb": 6,
        "quant": "Q4_K_M",
        "description": "Strong chain-of-thought reasoning balanced for 16 GB laptops.",
    },
    {
        "id": "deepseek-r1:8b",
        "name": "DeepSeek-R1 Distill 8B",
        "category": "Thinking",
        "params": "8B",
        "disk_gb": 4.9,
        "min_ram_gb": 16,
        "rec_vram_gb": 8,
        "quant": "Q4_K_M",
        "description": "Llama-based reasoning distill for sharper explanations with 8 GB+ VRAM.",
    },
    {
        "id": "llama3.2:1b",
        "name": "Llama 3.2 1B Instruct",
        "category": "General",
        "params": "1B",
        "disk_gb": 1.3,
        "min_ram_gb": 4,
        "rec_vram_gb": 2,
        "quant": "Q8_0 / Q4",
        "description": "Instant responses on almost any laptop for quick summaries & Q&A.",
    },
    {
        "id": "llama3.2:3b",
        "name": "Llama 3.2 3B Instruct",
        "category": "General",
        "params": "3B",
        "disk_gb": 2.0,
        "min_ram_gb": 8,
        "rec_vram_gb": 4,
        "quant": "Q4_K_M",
        "description": "Balanced everyday offline assistant for 8 GB+ RAM laptops.",
    },
    {
        "id": "phi3.5:3.8b",
        "name": "Phi-3.5 Mini 3.8B",
        "category": "General",
        "params": "3.8B",
        "disk_gb": 2.4,
        "min_ram_gb": 8,
        "rec_vram_gb": 4,
        "quant": "Q4_K_M",
        "description": "Compact reasoning & PDF summarization in a 2.4 GB footprint.",
    },
]

# In-memory store for uploaded PDFs: doc_id -> metadata + chunks
PDF_STORE: dict[str, dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Hardware Detection
# ---------------------------------------------------------------------------

def detect_gpu() -> dict[str, Any]:
    """Detect NVIDIA GPU via nvidia-smi, Apple Silicon unified memory, or CPU fallback."""
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=4,
            ).strip()
            if out:
                first_line = out.splitlines()[0]
                name, total_mb, free_mb = [p.strip() for p in first_line.split(",")[:3]]
                return {
                    "type": "nvidia",
                    "name": name,
                    "vram_gb": round(float(total_mb) / 1024, 1),
                    "vram_free_gb": round(float(free_mb) / 1024, 1),
                    "unified": False,
                }
        except Exception:
            pass

    if platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        total_ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)
        return {
            "type": "apple_silicon",
            "name": "Apple Silicon (Unified Memory)",
            "vram_gb": round(total_ram_gb * 0.72, 1),
            "vram_free_gb": None,
            "unified": True,
        }

    return {
        "type": "cpu",
        "name": "No Dedicated GPU Detected (CPU Mode)",
        "vram_gb": 0.0,
        "vram_free_gb": 0.0,
        "unified": False,
    }


def get_system_specs() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(Path.home())
    gpu = detect_gpu()

    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "arch": platform.machine(),
        "cpu_cores_logical": psutil.cpu_count(logical=True) or 1,
        "ram_total_gb": round(vm.total / (1024**3), 1),
        "ram_available_gb": round(vm.available / (1024**3), 1),
        "disk_free_gb": round(disk.free / (1024**3), 1),
        "disk_total_gb": round(disk.total / (1024**3), 1),
        "gpu": gpu,
    }


def evaluate_fit(model: dict[str, Any], specs: dict[str, Any]) -> dict[str, str]:
    ram = specs["ram_total_gb"]
    disk = specs["disk_free_gb"]
    vram = specs["gpu"]["vram_gb"]
    is_unified = specs["gpu"]["unified"]

    if disk < model["disk_gb"]:
        return {"status": "heavy", "label": "Low Disk", "reason": f"Needs {model['disk_gb']} GB free disk"}
    if ram < model["min_ram_gb"]:
        return {"status": "heavy", "label": "Too Heavy", "reason": f"Needs {model['min_ram_gb']} GB+ RAM"}
    if vram >= model["rec_vram_gb"]:
        reason = "Unified memory fit" if is_unified else "GPU accelerated fit"
        return {"status": "smooth", "label": "Runs Smoothly", "reason": reason}
    reason = "CPU mode (slower)" if vram == 0 else f"Rec. {model['rec_vram_gb']} GB VRAM"
    return {"status": "tight", "label": "Tight / CPU-Slow", "reason": reason}


# ---------------------------------------------------------------------------
# Lightweight Offline PDF Chunking & Keyword/TF-IDF Retrieval
# ---------------------------------------------------------------------------

STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "when", "where", "which", "how",
    "who", "why", "into", "about", "can", "will", "would", "could", "should",
    "your", "you", "they", "their", "them", "been", "being", "than", "then",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]{2,}", text.lower()) if t not in STOP_WORDS]


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def retrieve_top_chunks(doc_id: str, query: str, top_k: int = 3) -> list[str]:
    doc = PDF_STORE.get(doc_id)
    if not doc or not doc["chunks"]:
        return []

    q_tokens = tokenize(query)
    if not q_tokens:
        return doc["chunks"][:top_k]

    chunks = doc["chunks"]
    n_docs = len(chunks)
    doc_tf = [Counter(tokenize(c)) for c in chunks]

    df: dict[str, int] = Counter()
    for term in set(q_tokens):
        for tf in doc_tf:
            if tf[term] > 0:
                df[term] += 1

    scored: list[tuple[float, str]] = []
    for chunk, tf in zip(chunks, doc_tf):
        score = 0.0
        for term in q_tokens:
            if tf[term] > 0:
                idf = math.log((n_docs + 1) / (df[term] + 1)) + 1.0
                score += (1.0 + math.log(tf[term])) * idf
        scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    hits = [c for s, c in scored[:top_k] if s > 0]
    return hits if hits else chunks[: min(2, len(chunks))]


# ---------------------------------------------------------------------------
# FastAPI App & Shared HTTP Client
# ---------------------------------------------------------------------------

http_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global http_client
    http_client = httpx.AsyncClient(base_url=OLLAMA_BASE_URL, timeout=httpx.Timeout(300.0, connect=5.0))
    try:
        yield
    finally:
        await http_client.aclose()


app = FastAPI(
    title="OfflineAI Studio Backend",
    version="2.0.0",
    description="Local-first FastAPI server for hardware detection, Ollama streaming chat/downloads, and offline PDF Q&A.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(system|user|assistant)$")
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    model: str = Field(..., min_length=1, examples=["qwen2.5-coder:7b"])
    messages: list[ChatMessage] = Field(..., min_length=1)
    pdf_doc_id: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class PullModelRequest(BaseModel):
    model: str = Field(..., min_length=1, examples=["qwen2.5-coder:1.5b"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def fetch_installed_models() -> tuple[bool, list[dict[str, Any]]]:
    assert http_client is not None
    try:
        res = await http_client.get("/api/tags")
        res.raise_for_status()
        data = res.json()
        return True, data.get("models", [])
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.HTTPError):
        return False, []


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
async def serve_root():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse(
        {
            "app": "OfflineAI Studio Backend",
            "status": "running",
            "docs": "/docs",
            "tip": "Place offline_ai_studio.html at ./static/index.html to serve the UI directly from GET /.",
        }
    )


@app.get("/health")
async def health_check():
    ollama_ok, installed = await fetch_installed_models()
    return {
        "status": "ok",
        "ollama_url": OLLAMA_BASE_URL,
        "ollama_connected": ollama_ok,
        "installed_models_count": len(installed),
        "pdfs_loaded": len(PDF_STORE),
    }


@app.get("/api/system-specs")
async def system_specs():
    specs = get_system_specs()
    counts = {"smooth": 0, "tight": 0, "heavy": 0}
    for m in CURATED_MODELS:
        counts[evaluate_fit(m, specs)["status"]] += 1
    return {"specs": specs, "compatibility_summary": counts}


@app.get("/api/models")
async def list_models():
    specs = get_system_specs()
    ollama_ok, installed_raw = await fetch_installed_models()
    installed_names = {m.get("name", "") for m in installed_raw}

    catalog: list[dict[str, Any]] = []
    for m in CURATED_MODELS:
        catalog.append(
            {
                **m,
                "installed": m["id"] in installed_names or f"{m['id']}:latest" in installed_names,
                "fit": evaluate_fit(m, specs),
            }
        )

    # Also expose any custom Ollama models the user pulled outside the curated list
    curated_ids = {m["id"] for m in CURATED_MODELS}
    custom = [
        {
            "id": m.get("name"),
            "name": m.get("name"),
            "category": "Custom",
            "disk_gb": round(m.get("size", 0) / (1024**3), 2),
            "installed": True,
        }
        for m in installed_raw
        if m.get("name") not in curated_ids
    ]

    return {
        "ollama_connected": ollama_ok,
        "specs": specs,
        "catalog": catalog,
        "custom_installed": custom,
    }


@app.post("/api/models/pull")
async def pull_model(req: PullModelRequest):
    """Stream real-time model download progress (NDJSON) from local Ollama."""
    assert http_client is not None

    async def stream_progress() -> AsyncIterator[bytes]:
        try:
            async with http_client.stream(
                "POST", "/api/pull", json={"name": req.model, "stream": True}
            ) as resp:
                if resp.status_code != 200:
                    err = (await resp.aread()).decode("utf-8", errors="ignore")
                    yield (json.dumps({"error": err or f"Ollama HTTP {resp.status_code}"}) + "\n").encode()
                    return
                async for line in resp.aiter_lines():
                    if line.strip():
                        yield (line + "\n").encode()
        except httpx.ConnectError:
            msg = f"Cannot connect to Ollama at {OLLAMA_BASE_URL}. Start it first with 'ollama serve'."
            yield (json.dumps({"error": msg}) + "\n").encode()
        except httpx.HTTPError as exc:
            yield (json.dumps({"error": str(exc)}) + "\n").encode()

    return StreamingResponse(stream_progress(), media_type="application/x-ndjson")


@app.delete("/api/models/{model_tag:path}")
async def delete_model(model_tag: str):
    """Remove a downloaded model from Ollama to free disk space."""
    assert http_client is not None
    try:
        res = await http_client.request("DELETE", "/api/delete", json={"name": model_tag})
        if res.status_code == 404:
            raise HTTPException(status_code=404, detail=f"Model '{model_tag}' not found in Ollama.")
        res.raise_for_status()
        return {"deleted": True, "model": model_tag}
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail=f"Cannot connect to Ollama at {OLLAMA_BASE_URL}. Start it with 'ollama serve'.",
        )


@app.post("/api/pdf/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Extract and chunk an uploaded PDF strictly in local memory."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    raw = await file.read()
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")
    if len(raw) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds the 25 MB limit.")

    try:
        reader = PdfReader(BytesIO(raw))
        pages_text = [page.extract_text() or "" for page in reader.pages]
        full_text = "\n\n".join(pages_text).strip()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read PDF: {exc}")

    if not full_text:
        raise HTTPException(
            status_code=422,
            detail="No selectable text found in this PDF (it may be scanned images).",
        )

    chunks = chunk_text(full_text)
    doc_id = uuid.uuid4().hex[:12]
    PDF_STORE[doc_id] = {
        "doc_id": doc_id,
        "filename": file.filename,
        "pages": len(reader.pages),
        "chunks": chunks,
        "chunk_count": len(chunks),
        "size_kb": round(len(raw) / 1024, 1),
    }

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "pages": len(reader.pages),
        "chunk_count": len(chunks),
        "size_kb": round(len(raw) / 1024, 1),
    }


@app.get("/api/pdf/list")
async def list_pdfs():
    return {
        "documents": [
            {k: v for k, v in d.items() if k != "chunks"} for d in PDF_STORE.values()
        ]
    }


@app.delete("/api/pdf/{doc_id}")
async def delete_pdf(doc_id: str):
    if doc_id not in PDF_STORE:
        raise HTTPException(status_code=404, detail="PDF document not found.")
    removed = PDF_STORE.pop(doc_id)
    return {"deleted": True, "doc_id": doc_id, "filename": removed["filename"]}


@app.post("/api/chat")
async def chat_stream(req: ChatRequest):
    """True multi-turn streaming chat with optional offline PDF context injection."""
    assert http_client is not None

    messages = [{"role": m.role, "content": m.content} for m in req.messages]

    # Inject relevant PDF chunks if a local document is attached
    if req.pdf_doc_id:
        if req.pdf_doc_id not in PDF_STORE:
            raise HTTPException(status_code=404, detail="Attached PDF document not found.")
        last_user_query = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
        )
        hits = retrieve_top_chunks(req.pdf_doc_id, last_user_query, top_k=3)
        doc_name = PDF_STORE[req.pdf_doc_id]["filename"]
        if hits:
            context_block = "\n\n---\n\n".join(hits)
            rag_system_prompt = (
                f"You are a helpful offline AI coding & document assistant. "
                f"Answer using the following local excerpts from '{doc_name}' when relevant. "
                f"If the excerpts don't contain the answer, say so clearly.\n\n"
                f"EXCERPTS:\n{context_block}"
            )
            messages.insert(0, {"role": "system", "content": rag_system_prompt})

    ollama_payload = {
        "model": req.model,
        "messages": messages,
        "stream": True,
        "options": {"temperature": req.temperature},
    }

    async def stream_tokens() -> AsyncIterator[bytes]:
        try:
            async with http_client.stream("POST", "/api/chat", json=ollama_payload) as resp:
                if resp.status_code != 200:
                    err = (await resp.aread()).decode("utf-8", errors="ignore")
                    yield (json.dumps({"error": err or f"Ollama HTTP {resp.status_code}"}) + "\n").encode()
                    return
                async for line in resp.aiter_lines():
                    if line.strip():
                        yield (line + "\n").encode()
        except httpx.ConnectError:
            msg = f"Cannot connect to Ollama at {OLLAMA_BASE_URL}. Start it first with 'ollama serve'."
            yield (json.dumps({"error": msg}) + "\n").encode()
        except httpx.HTTPError as exc:
            yield (json.dumps({"error": str(exc)}) + "\n").encode()

    return StreamingResponse(stream_tokens(), media_type="application/x-ndjson")
