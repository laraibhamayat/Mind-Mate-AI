
import streamlit as st
from openai import OpenAI
from gtts import gTTS
from io import BytesIO

from rag import build_knowledge_base, retrieve_context
from screening import build_screening_prompt
from safety import detect_crisis, get_crisis_response


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MindMate AI",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 MindMate AI")
st.subheader("Your AI-Powered Mental Wellness Companion")

st.write(
    "A supportive space to talk about stress, anxiety, sleep, "
    "and everyday emotional wellness."
)

st.info(
    "MindMate AI provides general emotional wellness support. "
    "It does not diagnose mental health conditions or replace "
    "professional mental healthcare."
)


# --------------------------------------------------
# 2. GROQ API CONFIGURATION
# --------------------------------------------------

if "GROQ_API_KEY" not in st.secrets:
    st.error(
        "Groq API key not found. Please add GROQ_API_KEY "
        "in your Streamlit Cloud Secrets."
    )
    st.stop()

client = OpenAI(
    api_key=st.secrets["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1"
)

# Current Groq model ID.
CHAT_MODEL = "openai/gpt-oss-20b"
TRANSCRIPTION_MODEL = "whisper-large-v3-turbo"


# --------------------------------------------------
# 3. LOAD KNOWLEDGE BASE
# --------------------------------------------------

@st.cache_resource
def load_knowledge_base():
    return build_knowledge_base()


try:
    knowledge_base = load_knowledge_base()
except Exception as e:
    st.error("Unable to load the wellness knowledge base.")
    st.error(str(e))
    st.stop()


# --------------------------------------------------
# 4. SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "consent" not in st.session_state:
    st.session_state.consent = False


# --------------------------------------------------
# 5. CONSENT
# --------------------------------------------------

st.markdown("### Before we begin")

consent = st.checkbox(
    "I understand that MindMate AI provides general wellness "
    "information and is not a substitute for professional care.",
    value=st.session_state.consent
)

st.session_state.consent = consent

if not consent:
    st.warning("Please provide consent before starting the conversation.")
    st.stop()


# --------------------------------------------------
# 6. GENERATE AI RESPONSE USING GROQ
# --------------------------------------------------

def generate_response(user_text):

    # Retrieve relevant information from the knowledge base
    context, sources = retrieve_context(
        knowledge_base,
        user_text,
        k=3
    )

    # Build the system prompt
    system_prompt = build_screening_prompt()

    system_prompt += """

Additional instructions:

- Be empathetic, respectful, and supportive.
- Use simple, understandable language.
- Ask one relevant follow-up question at a time.
- Do not diagnose psychological disorders.
- Do not prescribe medicines or treatments.
- Do not claim that you can replace a therapist.
- Suggest general coping strategies when appropriate.
- Encourage professional support when concerns are persistent
  or significantly affecting daily life.
- Do not invent facts or medical advice.
"""

    if context:
        system_prompt += f"""

Relevant information from the wellness knowledge base:

{context}

Use this information when it is relevant to the user's question.
Do not present retrieved information as a diagnosis.
"""

    # Prepare conversation history
    conversation = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    # Keep recent conversation history
    conversation.extend(
        st.session_state.messages[-12:]
    )

    # Generate response through Groq
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=conversation,
        max_completion_tokens=700
    )

    answer = response.choices[0].message.content

    return answer, sources


# --------------------------------------------------
# 7. SPEECH-TO-TEXT USING GROQ
# --------------------------------------------------

def transcribe_audio(audio_file):

    transcription = client.audio.transcriptions.create(
        file=(
            audio_file.name,
            audio_file.getvalue()
        ),
        model=TRANSCRIPTION_MODEL,
        response_format="text"
    )

    return str(transcription).strip()


# --------------------------------------------------
# 8. TEXT-TO-SPEECH
# --------------------------------------------------

def generate_audio(text):

    try:
        audio_buffer = BytesIO()

        speech = gTTS(
            text=text,
            lang="en"
        )

        speech.write_to_fp(audio_buffer)
        audio_buffer.seek(0)

        return audio_buffer

    except Exception:
        return None


# --------------------------------------------------
# 9. DISPLAY CHAT HISTORY
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# --------------------------------------------------
# 10. CHAT INPUT
# --------------------------------------------------

user_input = st.chat_input(
    "Share what's on your mind...",
    accept_audio=True,
    audio_sample_rate=16000
)


if user_input:

    user_text = ""

    # Get typed message
    if user_input.text:
        user_text = user_input.text.strip()

    # Get recorded audio and transcribe it
    elif user_input.audio:

        with st.spinner("Converting your speech into text..."):

            try:
                user_text = transcribe_audio(user_input.audio)

                if user_text:
                    st.caption(f"Transcribed message: {user_text}")

            except Exception as e:
                st.error("Unable to transcribe your audio.")
                st.error(str(e))

    if user_text:

        # Display and save user message
        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_text
            }
        )

        with st.chat_message("user"):
            st.markdown(user_text)

        # Check for crisis-related language
        if detect_crisis(user_text):

            answer = get_crisis_response()
            sources = []

        else:

            # Generate AI response
            with st.spinner("MindMate is thinking..."):

                try:
                    answer, sources = generate_response(user_text)

                except Exception as e:

                    st.error(
                        "Sorry, MindMate could not generate a response. "
                        "Please try again."
                    )

                    st.error(str(e))
                    st.stop()

        # Save assistant response
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        # Display assistant response
        with st.chat_message("assistant"):

            st.markdown(answer)

            # Show retrieved knowledge-base sources
            if sources:
                with st.expander("Information sources"):
                    for source in sources:
                        st.write(f"- {source}")

            # Optional voice output
            if st.button(
                "🔊 Read response aloud",
                key=f"audio_{len(st.session_state.messages)}"
            ):

                with st.spinner("Preparing audio..."):

                    audio_data = generate_audio(answer)

                    if audio_data:
                        st.audio(
                            audio_data,
                            format="audio/mp3"
                        )
                    else:
                        st.warning(
                            "Voice output is temporarily unavailable."
                        )


# --------------------------------------------------
# 11. CONVERSATION SUMMARY
# --------------------------------------------------

def generate_summary():

    if not st.session_state.messages:
        return "There is no conversation to summarize."

    conversation_text = "\n".join(
        [
            f"{message['role'].capitalize()}: {message['content']}"
            for message in st.session_state.messages
        ]
    )

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": """
You are summarizing a general emotional wellness conversation.

Create a brief, supportive summary containing:

1. Main concerns the user discussed.
2. Emotional wellness themes mentioned.
3. Coping strategies discussed.
4. Possible next steps or support options.

Do not diagnose the user.
Do not invent information.
Use respectful and non-judgmental language.
"""
            },
            {
                "role": "user",
                "content": conversation_text
            }
        ],
        max_completion_tokens=500
    )

    return response.choices[0].message.content


# --------------------------------------------------
# 12. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("MindMate AI")

    st.write(
        "Your private space for general emotional wellness support."
    )

    st.divider()

    st.subheader("Conversation Tools")

    if st.button("Generate Conversation Summary"):

        if not st.session_state.messages:
            st.warning("Start a conversation first.")

        else:

            with st.spinner("Preparing your summary..."):

                try:
                    summary = generate_summary()

                    st.session_state.summary = summary

                except Exception as e:
                    st.error("Unable to generate summary.")
                    st.error(str(e))

    if "summary" in st.session_state:

        st.subheader("Your Conversation Summary")

        st.write(st.session_state.summary)

    st.divider()

    if st.button("Clear Conversation"):

        st.session_state.messages = []

        if "summary" in st.session_state:
            del st.session_state.summary

        st.rerun()

    st.divider()

    st.caption(
        "MindMate AI is a wellness-support prototype, "
        "not a diagnostic or emergency service."
    )
