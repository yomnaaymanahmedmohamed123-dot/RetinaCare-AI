
from __future__ import annotations

import asyncio
import json
import logging
import os
import queue
import re
import threading
import uuid
from pathlib import Path
from typing import Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
FRONTEND_DIR = BASE_DIR / "frontend"
GENERATED_DIR = BASE_DIR / "generated"

GENERATED_DIR.mkdir(exist_ok=True)
load_dotenv(BASE_DIR / ".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("holo_ai")

app = FastAPI(title="HOLO_AI – Interactive Holographic AI", version="1.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8000",
        "http://localhost:8000"
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)

app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")
app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")
app.mount("/generated", StaticFiles(directory=GENERATED_DIR), name="generated")

VOICE_REFERENCE = ASSETS_DIR / "voice_reference.ogg"
VOICE_REFERENCE_WAV = ASSETS_DIR / "voice_reference_xtts.wav"
XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

RETINACARE_API_URL = os.getenv(
    "RETINACARE_API_URL",
    "http://127.0.0.1:8001"
).rstrip("/")

gemini_client = None
xtts_engine = None
xtts_lock = asyncio.Lock()

audio_jobs: dict[str, dict] = {}


class HistoryMessage(BaseModel):
    role: Literal["user", "model"]
    text: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)
    voice: bool = True


def get_gemini_client():
    global gemini_client

    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        return None

    if gemini_client is None:
        from google import genai
        gemini_client = genai.Client(api_key=api_key)

    return gemini_client


def get_primary_model() -> str:
    return (
        os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
        or "gemini-3.8-flash"
    )


def get_fallback_model() -> str:
    return (
        os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash").strip()
        or "gemini-2.5-flash"
    )


def detect_xtts_language(text: str) -> str:
    arabic_chars = len(re.findall(r"[\u0600-\u06FF]", text))
    latin_chars = len(re.findall(r"[A-Za-z]", text))

    return "ar" if arabic_chars >= latin_chars else "en"


def prepare_reference_audio() -> Path:
    if not VOICE_REFERENCE.is_file():
        raise FileNotFoundError(
            f"Voice reference not found: {VOICE_REFERENCE}"
        )

    if (
        VOICE_REFERENCE_WAV.is_file()
        and VOICE_REFERENCE_WAV.stat().st_mtime
        >= VOICE_REFERENCE.stat().st_mtime
    ):
        return VOICE_REFERENCE_WAV

    try:
        import soundfile as sf

        audio, sample_rate = sf.read(
            str(VOICE_REFERENCE),
            dtype="float32",
            always_2d=False
        )

        sf.write(
            str(VOICE_REFERENCE_WAV),
            audio,
            sample_rate,
            subtype="PCM_16",
            format="WAV"
        )

        return VOICE_REFERENCE_WAV

    except Exception as exc:
        logger.warning(
            "Could not convert OGG reference to WAV; trying original: %s",
            exc
        )
        return VOICE_REFERENCE


def load_xtts():
    global xtts_engine

    if xtts_engine is not None:
        return xtts_engine

    from TTS.api import TTS
    import torch

    requested_device = os.getenv("XTTS_DEVICE", "auto").lower()

    if requested_device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    elif requested_device == "cuda" and not torch.cuda.is_available():
        logger.warning(
            "XTTS_DEVICE=cuda requested but CUDA is unavailable; "
            "falling back to CPU"
        )
        device = "cpu"

    else:
        device = requested_device

    logger.info("Loading XTTS v2 on %s", device)

    xtts_engine = TTS(
        model_name=XTTS_MODEL_NAME,
        progress_bar=False
    ).to(device)

    logger.info("XTTS v2 is ready on %s", device)

    return xtts_engine


def synthesize_speech_sync(text: str) -> str:
    if not VOICE_REFERENCE.is_file():
        raise FileNotFoundError(
            "assets/voice_reference.ogg is missing"
        )

    engine = load_xtts()
    reference_path = prepare_reference_audio()
    language = detect_xtts_language(text)

    output_name = f"{uuid.uuid4().hex}.wav"
    output_path = GENERATED_DIR / output_name

    import torch

    with torch.inference_mode():
        engine.tts_to_file(
            text=text,
            speaker_wav=str(reference_path),
            language=language,
            file_path=str(output_path),
            split_sentences=False
        )

    if not output_path.is_file() or output_path.stat().st_size < 1000:
        raise RuntimeError(
            "XTTS did not create a valid audio file"
        )

    return f"/generated/{output_name}"


def build_gemini_contents(
    message: str,
    history: list[HistoryMessage]
):
    contents = []

    for item in history[-10:]:
        contents.append({
            "role": item.role,
            "parts": [{"text": item.text}]
        })

    contents.append({
        "role": "user",
        "parts": [{"text": message}]
    })

    return contents


def get_gemini_config():
    from google.genai import types

    return types.GenerateContentConfig(
        system_instruction=(
            "You are HOLO AI, a fast and natural conversational assistant. "
            "Reply in the same language as the user. "
            "When the user writes Egyptian Arabic, use natural Egyptian Arabic. "
            "Keep answers concise, direct, and easy to speak aloud. "
            "Prefer 2 to 5 short sentences unless the user requests detail. "
            "Avoid unnecessary introductions and markdown tables."
        ),
        temperature=0.55,
        max_output_tokens=450
    )


def is_temporary_gemini_error(exc: Exception) -> bool:
    detail = str(exc).upper()

    status = getattr(exc, "code", None)

    if status is None:
        status = getattr(exc, "status_code", None)

    temporary_codes = {429, 500, 502, 503, 504}

    if status in temporary_codes:
        return True

    return any(
        marker in detail
        for marker in (
            "503",
            "UNAVAILABLE",
            "RESOURCE_EXHAUSTED",
            "429",
            "INTERNAL",
            "500",
            "502",
            "504",
            "HIGH DEMAND"
        )
    )


def clean_gemini_error(exc: Exception) -> str:
    detail = str(exc)

    if (
        "API_KEY_INVALID" in detail
        or "invalid api key" in detail.lower()
    ):
        return (
            "مفتاح Gemini غير صحيح. "
            "راجع GEMINI_API_KEY في ملف .env."
        )

    if "Gemini API key is missing" in detail:
        return (
            "مفتاح Gemini مش موجود. "
            "ضيفه في ملف .env ثم أعد تشغيل السيرفر."
        )

    if is_temporary_gemini_error(exc):
        return (
            "موديلات Gemini مش متاحة حاليًا بسبب ضغط مؤقت. "
            "حاول مرة تانية بعد قليل."
        )

    return detail[:500]


def extract_speech_chunks(buffer: str, final: bool = False):
    chunks = []
    remaining = buffer

    while remaining:
        sentence_match = re.search(
            r"""[.!?؟۔](?:["'»”)]*)\s+""",
            remaining
        )

        if sentence_match:
            end = sentence_match.end()
            chunk = remaining[:end].strip()

            if chunk:
                chunks.append(chunk)

            remaining = remaining[end:].strip()
            continue

        if len(remaining) > 150:
            split_at = remaining.rfind(" ", 0, 150)

            if split_at < 50:
                split_at = 150

            chunk = remaining[:split_at].strip()

            if chunk:
                chunks.append(chunk)

            remaining = remaining[split_at:].strip()
            continue

        break

    if final and remaining.strip():
        chunks.append(remaining.strip())
        remaining = ""

    return chunks, remaining


def generate_answer_stream_worker(
    message: str,
    history: list[HistoryMessage],
    event_queue: queue.Queue
):
    try:
        client = get_gemini_client()

        if client is None:
            raise RuntimeError(
                "Gemini API key is missing. Add GEMINI_API_KEY to the .env file."
            )

        primary_model = get_primary_model()
        fallback_model = get_fallback_model()

        models = [primary_model]

        if fallback_model and fallback_model != primary_model:
            models.append(fallback_model)

        full_answer = ""
        successful_model = None

        for model_index, model in enumerate(models):
            try:
                logger.info("Starting Gemini stream with model: %s", model)

                response_stream = client.models.generate_content_stream(
                    model=model,
                    contents=build_gemini_contents(message, history),
                    config=get_gemini_config()
                )

                current_answer = ""
                current_speech_buffer = ""

                for chunk in response_stream:
                    try:
                        text = chunk.text
                    except Exception:
                        text = None

                    if not text:
                        continue

                    current_answer += text
                    current_speech_buffer += text

                    event_queue.put({
                        "type": "token",
                        "text": text
                    })

                    speech_chunks, current_speech_buffer = (
                        extract_speech_chunks(current_speech_buffer)
                    )

                    for speech_chunk in speech_chunks:
                        event_queue.put({
                            "type": "audio_text",
                            "text": speech_chunk
                        })

                current_answer = current_answer.strip()

                if not current_answer:
                    raise RuntimeError(
                        "Gemini returned an empty response"
                    )

                remaining_chunks, current_speech_buffer = (
                    extract_speech_chunks(
                        current_speech_buffer,
                        final=True
                    )
                )

                for speech_chunk in remaining_chunks:
                    event_queue.put({
                        "type": "audio_text",
                        "text": speech_chunk
                    })

                full_answer = current_answer
                successful_model = model
                break

            except Exception as exc:
                logger.exception(
                    "Gemini stream failed using model %s",
                    model
                )

                if (
                    model_index + 1 < len(models)
                    and is_temporary_gemini_error(exc)
                ):
                    logger.warning(
                        "Switching to fallback model: %s",
                        models[model_index + 1]
                    )
                    continue

                raise

        if not full_answer:
            raise RuntimeError("Gemini returned an empty response")

        logger.info(
            "Gemini response completed using model: %s",
            successful_model
        )

        event_queue.put({
            "type": "complete",
            "answer": full_answer,
            "model": successful_model
        })

    except Exception as exc:
        logger.exception("Gemini streaming request failed")

        event_queue.put({
            "type": "error",
            "detail": clean_gemini_error(exc)
        })

    finally:
        event_queue.put(None)


async def build_audio_job_stream(
    job_id: str,
    text_queue: asyncio.Queue
):
    job = audio_jobs[job_id]

    try:
        while True:
            text = await text_queue.get()

            if text is None:
                break

            text = text.strip()

            if not text:
                continue

            async with xtts_lock:
                audio_url = await asyncio.to_thread(
                    synthesize_speech_sync,
                    text
                )

            job["chunks"].append(audio_url)

            logger.info(
                "Audio chunk ready for job %s. Total chunks: %s",
                job_id,
                len(job["chunks"])
            )

    except Exception as exc:
        logger.exception("XTTS synthesis failed")
        job["error"] = str(exc)[:500]

    finally:
        job["done"] = True


async def build_audio_job(job_id: str, answer: str):
    job = audio_jobs[job_id]

    try:
        chunks, _ = extract_speech_chunks(answer, final=True)

        for chunk in chunks:
            async with xtts_lock:
                audio_url = await asyncio.to_thread(
                    synthesize_speech_sync,
                    chunk
                )

            job["chunks"].append(audio_url)

        job["done"] = True

    except Exception as exc:
        logger.exception("XTTS synthesis failed")
        job["error"] = str(exc)[:500]
        job["done"] = True


@app.on_event("startup")
async def preload_voice_model():
    if not VOICE_REFERENCE.is_file():
        logger.warning(
            "Voice reference is missing; XTTS preload skipped"
        )
        return

    try:
        await asyncio.to_thread(load_xtts)

    except Exception:
        logger.exception(
            "XTTS preload failed; text chat will remain available"
        )


@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "project": "HOLO_AI",
        "gemini_configured": bool(
            os.getenv("GEMINI_API_KEY", "").strip()
        ),
        "gemini_model": get_primary_model(),
        "gemini_fallback_model": get_fallback_model(),
        "voice_reference_found": VOICE_REFERENCE.is_file(),
        "xtts_loaded": xtts_engine is not None,
        "retinacare_api": RETINACARE_API_URL
    }


@app.get("/api/retina/health")
async def retina_health():
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                f"{RETINACARE_API_URL}/health"
            )
            response.raise_for_status()
            return response.json()

    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"RetinaCare service is unavailable: {str(exc)}"
        )


@app.post("/api/retina/predict")
async def retina_predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="من فضلك ارفع صورة بصيغة صورة صحيحة."
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="الصورة المرفوعة فارغة."
        )

    if len(contents) > 15 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="حجم الصورة يجب ألا يتجاوز 15 ميجابايت."
        )

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{RETINACARE_API_URL}/predict",
                files={
                    "file": (
                        file.filename or "retina_image.jpg",
                        contents,
                        file.content_type
                    )
                }
            )

        if response.status_code >= 400:
            try:
                detail = response.json().get(
                    "detail",
                    "RetinaCare prediction failed."
                )
            except Exception:
                detail = "RetinaCare prediction failed."

            raise HTTPException(
                status_code=response.status_code,
                detail=detail
            )

        result = response.json()

        if result.get("gradcam_url"):
            result["gradcam_url"] = (
                f"{RETINACARE_API_URL}{result['gradcam_url']}"
            )

        return result

    except HTTPException:
        raise

    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="انتهت مهلة تحليل الصورة. حاول مرة أخرى."
        )

    except httpx.HTTPError as exc:
        logger.exception("RetinaCare request failed")
        raise HTTPException(
            status_code=503,
            detail=f"تعذر الاتصال بخدمة RetinaCare: {str(exc)}"
        )


@app.get("/api/voice-status")
def voice_status():
    try:
        import importlib.metadata as metadata
        version = metadata.version("coqui-tts")

    except Exception:
        try:
            import importlib.metadata as metadata
            version = metadata.version("TTS")

        except Exception:
            version = None

    try:
        import torch

        cuda_available = torch.cuda.is_available()

        gpu_name = (
            torch.cuda.get_device_name(0)
            if cuda_available else None
        )

        torch_version = torch.__version__

    except Exception:
        cuda_available = False
        gpu_name = None
        torch_version = None

    return {
        "reference_found": VOICE_REFERENCE.is_file(),
        "reference_file": "assets/voice_reference.ogg",
        "coqui_installed": version is not None,
        "coqui_version": version,
        "xtts_loaded": xtts_engine is not None,
        "device_setting": os.getenv("XTTS_DEVICE", "auto"),
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name
    }


@app.get("/api/audio/{job_id}")
async def audio_job_status(job_id: str):
    job = audio_jobs.get(job_id)

    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Audio job not found"
        )

    return {
        "chunks": job["chunks"],
        "done": job["done"],
        "error": job["error"]
    }


@app.post("/api/chat/stream")
async def chat_stream(payload: ChatRequest):
    message = payload.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="اكتب سؤالك الأول."
        )

    event_queue = queue.Queue()

    job_id = None
    audio_text_queue = None

    if payload.voice:
        job_id = uuid.uuid4().hex

        audio_jobs[job_id] = {
            "chunks": [],
            "done": False,
            "error": None
        }

        audio_text_queue = asyncio.Queue()

        asyncio.create_task(
            build_audio_job_stream(job_id, audio_text_queue)
        )

    worker = threading.Thread(
        target=generate_answer_stream_worker,
        args=(message, payload.history, event_queue),
        daemon=True
    )

    worker.start()

    async def event_generator():
        audio_closed = False

        try:
            while True:
                event = await asyncio.to_thread(event_queue.get)

                if event is None:
                    break

                event_type = event.get("type")

                if event_type == "audio_text":
                    if audio_text_queue is not None:
                        await audio_text_queue.put(event["text"])
                    continue

                if event_type == "complete":
                    if audio_text_queue is not None and not audio_closed:
                        await audio_text_queue.put(None)
                        audio_closed = True

                    event = {
                        "type": "complete",
                        "answer": event["answer"],
                        "audio_job_id": job_id,
                        "ai_configured": True,
                        "voice_generated": False,
                        "model": event.get("model")
                    }

                elif event_type == "error":
                    if audio_text_queue is not None and not audio_closed:
                        await audio_text_queue.put(None)
                        audio_closed = True

                yield json.dumps(
                    event,
                    ensure_ascii=False
                ) + "\n"

        finally:
            if audio_text_queue is not None and not audio_closed:
                await audio_text_queue.put(None)

    return StreamingResponse(
        event_generator(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive"
        }
    )


@app.post("/api/chat")
async def chat(payload: ChatRequest):
    message = payload.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="اكتب سؤالك الأول."
        )

    try:
        client = get_gemini_client()

        if client is None:
            raise RuntimeError(
                "Gemini API key is missing. Add GEMINI_API_KEY to the .env file."
            )

        model = get_primary_model()

        response = await asyncio.to_thread(
            client.models.generate_content,
            model=model,
            contents=build_gemini_contents(
                message,
                payload.history
            ),
            config=get_gemini_config()
        )

        answer = (response.text or "").strip()

        if not answer:
            raise RuntimeError("Gemini returned an empty response")

    except Exception as exc:
        logger.exception("Gemini request failed")

        raise HTTPException(
            status_code=502,
            detail=clean_gemini_error(exc)
        )

    job_id = None

    if payload.voice:
        job_id = uuid.uuid4().hex

        audio_jobs[job_id] = {
            "chunks": [],
            "done": False,
            "error": None
        }

        asyncio.create_task(
            build_audio_job(job_id, answer)
        )

    return {
        "answer": answer,
        "audio_job_id": job_id,
        "ai_configured": True,
        "voice_generated": False
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=False
    )
