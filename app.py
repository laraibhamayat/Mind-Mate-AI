
import streamlit as st
from openai import OpenAI

from rag import (
    build_knowledge_base,
    retrieve_context
)

from screening import (
    build_screening_prompt
)

from safety import (
    detect_crisis,
    get_crisis_response
)


# ============================================
# PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="MindMate AI",
    page_icon="🧠",
    layout="centered"
)


# ============================================
# HEADER
# ============================================

st.title("🧠 MindMate AI")

st.subheader(
    "Your AI-Powered Emotional Wellness Companion"
)

st.markdown(
    """
Welcome to MindMate!

A supportive AI companion designed to help you
explore your emotional wellness through conversation,
voice interaction, and general wellness information.
"""
)

st.warning(
    """
MindMate is an AI wellness support prototype.

It does not diagnose psychological disorders,
prescribe medication, or replace professional
mental healthcare.
"""
)


# ============================================
# PRIVACY AND CONSENT
# ============================================

st.markdown("### Before we begin")

st.caption(
    """
Your messages and voice recordings may be sent to
external AI services for processing.

Please do not share your full name, address,
passwords, or other identifying information.

This prototype is not intended for emergency care.
"""
)

consent = st.checkbox(
    "I understand that MindMate is an AI wellness tool "
    "and consent to processing my messages and audio "
    "through the AI service."
)

if not consent:

    st.info(
        "Please provide consent before starting "
        "the wellness conversation."
    )

    st.stop()


# ============================================
# API CLIENT
# ============================================

client = OpenAI(
    api_key=st.secrets["OPENAI_API_KEY"]
)


# ============================================
# LOAD KNOWLEDGE BASE
# ============================================

@st.cache_resource
def load_knowledge():

    return build_knowledge_base()


try:

    knowledge_base = load_knowledge()

except Exception as error:

    st.error(
        "The wellness knowledge base could not load."
    )

    st.exception(error)

    st.stop()


# ============================================
# SESSION STATE
# ============================================

if "messages" not in st.session_state:

    st.session_state.messages = []

if "screening_started" not in st.session_state:

    st.session_state.screening_started = False


# ============================================
# SYSTEM PROMPT
# ============================================

SYSTEM_PROMPT = build_screening_prompt()


# ============================================
# CRISIS SAFETY
# ============================================

def handle_crisis(user_text):

    response = get_crisis_response()

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response
        }
    )

    return response


# ============================================
# CHATBOT RESPONSE
# ============================================

def generate_response(user_text):

    # Check for crisis-related language
    if detect_crisis(user_text):

        return handle_crisis(user_text)

    # Retrieve relevant wellness information
    context, sources = retrieve_context(
        knowledge_base,
        user_text,
        k=3
    )

    # Add retrieved knowledge to the system prompt
    rag_prompt = f"""
You are provided with retrieved information
from the MindMate wellness knowledge base.

RETRIEVED INFORMATION:

{context}

SOURCE DOCUMENTS:

{", ".join(sources)}

Use the retrieved information when relevant.

Do not invent medical facts or claim that a source
supports information that it does not contain.

If the retrieved information is insufficient,
provide a supportive response and recommend
professional guidance when appropriate.

Do not diagnose psychological disorders.
"""

    # Prepare recent conversation history
    recent_messages = (
        st.session_state.messages[-12:]
    )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "system",
            "content": rag_prompt
        }
    ]

    messages.extend(
        recent_messages
    )

    # Generate AI response
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.4,
        max_tokens=500
    )

    answer = (
        response.choices[0]
        .message.content
    )

    # Save assistant response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    return answer


# ============================================
# VOICE TRANSCRIPTION
# ============================================

def transcribe_audio(audio_file):

    transcript = (
        client.audio.transcriptions.create(
            model="gpt-transcribe",
            file=(
                audio_file.name,
                audio_file.getvalue(),
                audio_file.type or "audio/wav"
            )
        )
    )

    return transcript.text


# ============================================
# TEXT TO SPEECH
# ============================================

def generate_audio(text):

    with (
        client.audio.speech
        .with_streaming_response
        .create(
            model="gpt-4o-mini-tts",
            voice="coral",
            input=text,
            instructions=(
                "Speak in a calm, warm, "
                "gentle, empathetic and natural voice. "
                "Use a supportive conversational tone."
            )
        )
    ) as response:

        audio_bytes = response.read()

    return audio_bytes


# ============================================
# WELCOME MESSAGE
# ============================================

if not st.session_state.messages:

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": (
                "Hello! I'm MindMate. "
                "I'm here to listen and support you. "
                "You can type or speak to me. "
                "What has been troubling you lately?"
            )
        }
    )


# ============================================
# DISPLAY CHAT HISTORY
# ============================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# ============================================
# CHAT INPUT
# ============================================

user_input = st.chat_input(
    "Tell me how you're feeling...",
    accept_audio=True,
    audio_sample_rate=16000
)


if user_input:

    # ========================================
    # TEXT INPUT
    # ========================================

    if user_input.text:

        user_text = (
            user_input.text.strip()
        )

    # ========================================
    # AUDIO INPUT
    # ========================================

    elif user_input.audio:

        audio_file = (
            user_input.audio
        )

        with st.spinner(
            "Listening to your voice..."
        ):

            try:

                user_text = transcribe_audio(
                    audio_file
                )

                st.caption(
                    "Voice transcription completed."
                )

            except Exception as error:

                st.error(
                    "Voice transcription failed."
                )

                st.exception(error)

                st.stop()

    else:

        user_text = ""

    # ========================================
    # PROCESS MESSAGE
    # ========================================

    if user_text:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_text
            }
        )

        with st.chat_message("user"):

            st.markdown(
                user_text
            )

        with st.chat_message("assistant"):

            with st.spinner(
                "MindMate is thinking..."
            ):

                try:

                    answer = generate_response(
                        user_text
                    )

                    st.markdown(
                        answer
                    )

                except Exception as error:

                    st.error(
                        "An error occurred while generating "
                        "the AI response. Please try again."
                    )

                    st.exception(error)

                    st.stop()

            # =================================
            # VOICE RESPONSE
            # =================================

            try:

                with st.spinner(
                    "Generating voice response..."
                ):

                    audio_bytes = generate_audio(
                        answer
                    )

                st.audio(
                    audio_bytes,
                    format="audio/mpeg"
                )

            except Exception:

                st.warning(
                    "Voice generation failed. "
                    "You can still read the response."
                )


# ============================================
# WELLNESS SUMMARY
# ============================================

st.divider()

st.markdown(
    "### 📝 Wellness Conversation Summary"
)

st.caption(
    """
Generate a summary of concerns you have shared
during this conversation.

This is not a clinical diagnosis or validated
psychological assessment.
"""
)

if st.button(
    "Generate My Wellness Summary"
):

    conversation = "\n".join(
        [
            f"{message['role']}: {message['content']}"
            for message in st.session_state.messages
        ]
    )

    summary_prompt = f"""
Review the following conversation.

Create a concise wellness summary with:

1. Possible wellness themes reported by the user
2. Reported duration, if mentioned
3. Reported impact on daily functioning, if mentioned
4. General coping suggestions grounded in the conversation
5. Whether professional support may be appropriate

Do not diagnose psychological disorders.

Do not invent symptoms, duration, frequency,
or clinical findings that the user did not report.

Clearly state that this summary is not a clinical diagnosis.

CONVERSATION:

{conversation}
"""

    with st.spinner(
        "Preparing your wellness summary..."
    ):

        summary = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a responsible emotional "
                        "wellness assistant. Summarize "
                        "reported experiences without "
                        "diagnosing mental disorders."
                    )
                },
                {
                    "role": "user",
                    "content": summary_prompt
                }
            ],
            temperature=0.2,
            max_tokens=600
        )

        summary_text = (
            summary.choices[0]
            .message.content
        )

    st.markdown(
        summary_text
    )

    st.warning(
        "This summary reflects information shared "
        "in the conversation. It is not a diagnosis "
        "or a substitute for professional assessment."
    )


# ============================================
# SIDEBAR
# ============================================

with st.sidebar:

    st.title(
        "🧠 MindMate AI"
    )

    st.markdown(
        """
### Features

- Voice interaction
- Emotional wellness conversation
- General wellness screening
- RAG-based information retrieval
- Coping strategies
- Wellness summary

### Important

MindMate does not diagnose,
prescribe medication, or
replace professional care.
"""
    )

    st.divider()

    if st.button(
        "Start New Conversation"
    ):

        st.session_state.messages = []

        st.rerun()

    st.caption(
        "MindMate AI | Agentic AI Hackathon"
    )

