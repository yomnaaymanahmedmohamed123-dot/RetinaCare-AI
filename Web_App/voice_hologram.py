"""RetinaCare AI - Doctor Voice Engine."""

import asyncio
import tempfile
from pathlib import Path

import edge_tts


# ==================== Voice Configuration ====================

VOICES = {
    "ar": "ar-EG-ShakirNeural",
    "en": "en-US-GuyNeural",
}


# ==================== Audio Generation ====================

async def _generate_audio(text: str, language: str) -> bytes:
    """Convert the AI assistant response into natural speech."""

    voice = VOICES.get(language, VOICES["en"])

    with tempfile.TemporaryDirectory() as directory:

        audio_path = Path(directory) / "doctor.mp3"

        communicate = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate="-8%",
            pitch="-2Hz",
            connect_timeout=10,
            receive_timeout=20,
        )

        await asyncio.wait_for(
            communicate.save(str(audio_path)),
            timeout=30,
        )

        return audio_path.read_bytes()


# ==================== Public Interface ====================

def generate_doctor_voice(
    text: str,
    language: str = "ar",
) -> bytes:
    """Generate doctor speech for the Streamlit application."""

    if not text.strip():
        raise ValueError("Text cannot be empty.")

    return asyncio.run(
        _generate_audio(text, language)
    )


# ==================== Standalone Test ====================

if __name__ == "__main__":

    text = (
        "أهلاً بيك في ريتينا كير. "
        "أنا مساعدك الطبي الذكي، "
        "وهساعدك تفهم نتيجة فحص شبكية العين."
    )

    try:

        print("Generating doctor voice...")

        audio = generate_doctor_voice(text)

        output = Path(r"D:\Python_Temp\doctor_test.mp3")

        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(audio)

        print("Doctor voice generated successfully.")
        print(f"Audio saved to: {output}")

    except TimeoutError:

        print("Voice service timeout. Please check your connection.")

    except Exception as error:

        print(f"Voice generation failed: {error}")