
"""RetinaCare AI - Doctor Voice Engine."""

import asyncio
import logging
from pathlib import Path

import edge_tts

logger = logging.getLogger(__name__)


# ==================== Voice Configuration ====================

VOICES = {
    "ar": ("ar-EG-ShakirNeural", "ar-SA-HamedNeural"),
    "en": ("en-US-GuyNeural", "en-US-ChristopherNeural"),
}


# ==================== Audio Streaming ====================

async def _stream_audio(text: str, voice: str) -> bytes:
    """Collect generated audio directly in memory."""

    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate="-8%",
        pitch="-2Hz",
        connect_timeout=10,
        receive_timeout=15,
    )

    audio = bytearray()

    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])

    if not audio:
        raise RuntimeError("No audio received.")

    return bytes(audio)


# ==================== Retry and Voice Fallback ====================

async def _generate_audio(text: str, language: str) -> bytes:

    voices = VOICES.get(language, VOICES["en"])
    last_error = None

    for voice in voices:

        try:
            return await asyncio.wait_for(
                _stream_audio(text, voice),
                timeout=25,
            )

        except Exception as error:
            last_error = error

            logger.warning(
                "Voice %s failed: %s: %s",
                voice,
                type(error).__name__,
                error,
            )

            await asyncio.sleep(1)

    raise RuntimeError(
        f"Voice generation failed: {last_error}"
    ) from last_error


# ==================== Public Interface ====================

def generate_doctor_voice(
    text: str,
    language: str = "ar",
) -> bytes:

    text = text.strip()

    if not text:
        raise ValueError("Text cannot be empty.")

    return asyncio.run(
        _generate_audio(text, language)
    )


# ==================== Standalone Test ====================

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    text = (
        "أهلاً بيك في ريتينا كير. "
        "أنا مساعدك الطبي الذكي. "
        "هساعدك تفهم نتيجة فحص شبكية العين."
    )

    print("Generating doctor voice...")

    audio = generate_doctor_voice(text, "ar")

    output = Path(r"D:\Python_Temp\doctor_test.mp3")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(audio)

    print("SUCCESS")
    print(f"Audio size: {len(audio)} bytes")
    print(f"Saved to: {output}")
