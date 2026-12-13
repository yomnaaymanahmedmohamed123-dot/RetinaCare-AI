
"""RetinaCare AI — Medical assistant and automatic voice output."""

import hashlib
import json
import logging
import re

import streamlit as st

from medical_assistant import ask_medical_assistant
from voice_hologram import generate_doctor_voice

logger = logging.getLogger(__name__)


# ==================== Utility Functions ====================

def clean_for_speech(text: str) -> str:
    """Remove Markdown formatting before speech synthesis."""

    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)

    return re.sub(r"[*#`]", "", text).strip()


def clear_doctor_audio():

    for key in (
        "doctor_audio",
        "doctor_text",
        "doctor_language",
    ):
        st.session_state.pop(key, None)


# ==================== Medical Assistant ====================

def render_medical_assistant():

    # -------------------- Interface --------------------

    st.title("RetinaCare AI Assistant")

    st.caption(
        "AI-powered retinal screening explanation "
        "and medical education."
    )

    st.info(
        "This is an AI educational assistant, "
        "not a physician or a definitive diagnosis."
    )

    selected_language = st.radio(
        "Language",
        ["العربية", "English"],
        horizontal=True,
        key="assistant_language",
    )

    language = (
        "ar" if selected_language == "العربية" else "en"
    )

    # -------------------- Screening Context --------------------

    results = st.session_state.get("prediction_results")

    prediction = None

    if results:

        prediction = {
            "predicted_class": results["predicted_class"],
            "confidence": float(results["confidence"]),
            "probabilities": {
                str(k): float(v)
                for k, v in results.get(
                    "probabilities", {}
                ).items()
            },
        }

        st.subheader("Your Screening Result")

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Stage",
            prediction["predicted_class"],
        )

        col2.metric(
            "Model Confidence",
            f"{prediction['confidence']:.2%}",
        )

        st.caption(
            "Model confidence is not a clinical "
            "probability of disease."
        )

    else:

        st.warning(
            "No screening result available. "
            "Complete Model Prediction or ask a general question."
        )

    # -------------------- Context Management --------------------

    context_id = hashlib.sha256(
        json.dumps(
            [prediction, language],
            sort_keys=True,
            default=str,
        ).encode()
    ).hexdigest()

    if st.session_state.get("assistant_context") != context_id:

        st.session_state["assistant_messages"] = []

        st.session_state["assistant_context"] = context_id

        clear_doctor_audio()

    messages = st.session_state.setdefault(
        "assistant_messages", []
    )

    if st.button("Clear Conversation"):

        messages.clear()

        clear_doctor_audio()

        st.rerun()

    # -------------------- Privacy Consent --------------------

    consent = st.checkbox(
        "I agree to send my screening summary and questions "
        "to external AI and speech services. "
        "Do not enter names or other identifying information.",
        key="medical_assistant_consent",
    )

    if not consent:

        clear_doctor_audio()

        return

    # -------------------- Conversation History --------------------

    for message in messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("provider"):

                st.caption(
                    f"AI Engine: {message['provider']}"
                )

    # -------------------- Screening Explanation --------------------

    explain = bool(prediction) and st.button(
        "Explain my screening result"
    )

    question = st.chat_input(
        "اسأل عن نتيجة فحص الشبكية..."
        if language == "ar"
        else "Ask about your retinal screening..."
    )

    if explain and not question:

        question = (
            "اشرح لي نتيجة فحص الشبكية والخطوات التالية."
            if language == "ar"
            else "Explain my screening result and appropriate next steps."
        )

    # -------------------- LLM Response --------------------

    if question:

        clear_doctor_audio()

        history = [
            {
                "role": message["role"],
                "content": message["content"],
            }
            for message in messages[-6:]
        ]

        messages.append({
            "role": "user",
            "content": question,
        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Generating response..."):

                try:

                    result = ask_medical_assistant(
                        question=question,
                        prediction=prediction,
                        language=language,
                        history=history,
                    )

                except Exception as error:

                    logger.warning(
                        "Assistant failed: %s",
                        type(error).__name__,
                    )

                    st.error(
                        "Assistant service unavailable. "
                        "Please try again."
                    )

                    return

            answer = result["answer"]

            st.markdown(answer)

            if result.get("provider"):

                st.caption(
                    f"AI Engine: {result['provider']}"
                )

            messages.append({
                "role": "assistant",
                "content": answer,
                "provider": result.get("provider"),
                "language": language,
                "success": result.get("success", False),
            })

    # -------------------- Automatic Voice Output --------------------

    last_answer = messages[-1] if messages else None

    if (
        not last_answer
        or last_answer["role"] != "assistant"
        or not last_answer.get("success")
    ):

        clear_doctor_audio()

        return

    st.divider()

    audio = last_answer.get("audio")

    autoplay = False

    retry = st.button(
        "🔊 Regenerate voice",
        key="assistant_retry_voice",
    )

    # Generate audio once per response

    if retry or (
        not audio
        and not last_answer.get("voice_attempted")
    ):

        last_answer["voice_attempted"] = True

        with st.spinner("Doctor is preparing to speak..."):

            try:

                audio = generate_doctor_voice(
                    clean_for_speech(
                        last_answer["content"]
                    ),
                    last_answer.get("language", "ar"),
                )

                if not audio:

                    raise RuntimeError(
                        "Empty audio response"
                    )

                last_answer["audio"] = audio

                autoplay = True

            except Exception as error:

                logger.warning(
                    "Voice failed: %s",
                    type(error).__name__,
                )

                st.warning(
                    "Voice temporarily unavailable. "
                    "The text response is still available."
                )

    # -------------------- Hologram Audio Interface --------------------

    if audio:

        st.session_state["doctor_audio"] = audio

        st.session_state["doctor_text"] = (
            last_answer["content"]
        )

        st.session_state["doctor_language"] = (
            last_answer.get("language", "ar")
        )

        st.audio(
            audio,
            format="audio/mp3",
            autoplay=autoplay,
        )

    else:

        clear_doctor_audio()

        st.caption(
            "Use Regenerate voice to retry speech generation."
        )
