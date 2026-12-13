"""RetinaCare AI - Interactive Medical Assistant UI."""

import hashlib
import json
import re

import streamlit as st

from medical_assistant import ask_medical_assistant
from voice_hologram import generate_doctor_voice


# ==================== Speech Preparation ====================

def clean_for_speech(text):

    text = re.sub(r"[*#`]", "", text)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)

    return text.strip()


# ==================== Main Assistant Page ====================

def render_medical_assistant():

    st.title("RetinaCare AI Assistant")

    st.caption(
        "AI-powered retinal screening explanation "
        "and medical education."
    )

    st.info(
        "This is an AI educational assistant, "
        "not a physician or a definitive diagnosis."
    )

    # -------------------- Language --------------------

    selected_language = st.radio(
        "Language",
        ["العربية", "English"],
        horizontal=True,
        key="assistant_language",
    )

    language = (
        "ar" if selected_language == "العربية"
        else "en"
    )

    # -------------------- Screening Context --------------------

    results = st.session_state.get(
        "prediction_results"
    )

    prediction = None

    if results:

        prediction = {
            "predicted_class": results["predicted_class"],
            "confidence": float(results["confidence"]),
            "probabilities": results.get(
                "probabilities", {}
            ),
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
            "You can ask general questions or "
            "complete Model Prediction first."
        )

    # -------------------- Session Management --------------------

    context_id = hashlib.sha256(
        json.dumps(
            prediction,
            sort_keys=True,
            default=str,
        ).encode()
    ).hexdigest()

    if (
        st.session_state.get("assistant_context")
        != context_id
    ):

        st.session_state["assistant_messages"] = []
        st.session_state["assistant_context"] = context_id

    if "assistant_messages" not in st.session_state:

        st.session_state["assistant_messages"] = []

    if st.button("Clear Conversation"):

        st.session_state["assistant_messages"] = []
        st.rerun()

    st.divider()

    # -------------------- Conversation --------------------

    messages = st.session_state["assistant_messages"]

    for message in messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("provider"):

                st.caption(
                    f"AI Engine: {message['provider']}"
                )

    # -------------------- User Input --------------------

    placeholder = (
        "اسأل عن نتيجة فحص الشبكية..."
        if language == "ar"
        else "Ask about your retinal screening..."
    )

    question = st.chat_input(placeholder)

    if question:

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

                except Exception:

                    st.error(
                        "Assistant service unavailable."
                    )

                    return

            answer = result["answer"]

            st.markdown(answer)

            if result["provider"]:

                st.caption(
                    f"AI Engine: {result['provider']}"
                )

            messages.append({
                "role": "assistant",
                "content": answer,
                "provider": result["provider"],
                "language": language,
                "success": result["success"],
            })

    # -------------------- Voice Output --------------------

    last_answer = next(
        (
            message
            for message in reversed(messages)
            if message["role"] == "assistant"
            and message.get("success")
        ),
        None,
    )

    if last_answer:

        st.divider()

        if st.button(
            "🔊 Listen to AI Assistant",
            use_container_width=True,
        ):

            with st.spinner("Generating voice..."):

                try:

                    audio = generate_doctor_voice(
                        clean_for_speech(
                            last_answer["content"]
                        ),
                        last_answer.get("language", "ar"),
                    )

                    st.audio(
                        audio,
                        format="audio/mp3",
                        autoplay=True,
                    )

                except Exception:

                    st.warning(
                        "Voice service temporarily unavailable. "
                        "The text response is still available."
                    )