from pathlib import Path
import importlib.metadata
import sys

ROOT = Path(__file__).resolve().parent
print("HOLO_AI setup check")
print("Python:", sys.version.split()[0])
print("Voice reference:", "OK" if (ROOT / "assets" / "voice_reference.ogg").is_file() else "MISSING")
for package in ("fastapi", "google-genai", "coqui-tts", "torch", "soundfile"):
    try:
        print(f"{package}:", importlib.metadata.version(package))
    except importlib.metadata.PackageNotFoundError:
        print(f"{package}: NOT INSTALLED")
try:
    import torch
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
except Exception as exc:
    print("PyTorch check failed:", exc)
try:
    from TTS.api import TTS
    print("XTTS import: OK")
except Exception as exc:
    print("XTTS import: FAILED -", repr(exc))
try:
    import soundfile as sf
    audio, sr = sf.read(str(ROOT / "assets" / "voice_reference.ogg"))
    print(f"Reference audio decode: OK ({sr} Hz, {len(audio)} samples)")
except Exception as exc:
    print("Reference audio decode: FAILED -", repr(exc))
print("Gemini API key:", "SET" if (ROOT / ".env").is_file() and "GEMINI_API_KEY=" in (ROOT / ".env").read_text(encoding="utf-8") and any(line.strip().startswith("GEMINI_API_KEY=") and line.split("=",1)[1].strip() for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines()) else "CHECK .env")
