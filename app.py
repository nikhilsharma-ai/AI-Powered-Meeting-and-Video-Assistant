import os

# Avoid Streamlit watcher scanning heavy ML packages on Windows/Python 3.14.
os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

from dotenv import load_dotenv

load_dotenv()

from utils.hf_config import configure_hf_hub

configure_hf_hub()

import tempfile
import time

import streamlit as st

from pipeline import run_pipeline
from core.rag_engine import ask_question, load_rag_chain

st.set_page_config(
    page_title="AI Meeting Assistant",
    page_icon="🎙️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-header { font-size: 2rem; font-weight: 700; margin-bottom: 0.25rem; }
    .sub-header { color: #6b7280; margin-bottom: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

if "result" not in st.session_state:
    st.session_state.result = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None


def _check_api_keys():
    missing = []
    if not os.getenv("MISTRAL_API_KEY"):
        missing.append("MISTRAL_API_KEY")
    return missing


def _save_upload(uploaded_file) -> str:
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return tmp.name


st.markdown('<p class="main-header">🎙️ AI Meeting Assistant</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Upload meeting audio/video, PDF, or paste a YouTube link. '
    "Supports English, Hindi & Hinglish.</p>",
    unsafe_allow_html=True,
)

missing_keys = _check_api_keys()
if missing_keys:
    st.error(
        f"Missing API keys in `.env`: {', '.join(missing_keys)}. "
        "Copy `.env.example` to `.env` and add your keys."
    )
    st.stop()

with st.sidebar:
    st.header("Settings")
    input_mode = st.radio(
        "Input type",
        ["Upload file", "YouTube URL"],
        horizontal=True,
    )
    language = st.selectbox(
        "Audio language",
        ["english", "hindi", "hinglish"],
        help="English/Hindi use fast local Whisper. Hinglish uses Sarvam AI (needs SARVAM_API_KEY).",
    )

    if language == "hinglish" and not os.getenv("SARVAM_API_KEY"):
        st.warning("Hinglish requires SARVAM_API_KEY in your .env file.")

    st.divider()
    st.caption("⚡ Optimized for speed: faster-whisper, parallel LLM calls, MMR retrieval")

source = None
uploaded = None

if input_mode == "Upload file":
    uploaded = st.file_uploader(
        "Upload meeting file",
        type=["pdf", "mp3", "wav", "m4a", "mp4", "mkv", "avi", "mov", "webm", "ogg", "flac"],
        help="PDF for documents; audio/video for meetings",
    )
    if uploaded:
        source = _save_upload(uploaded)
else:
    source = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")

col1, col2 = st.columns([1, 4])
with col1:
    process_btn = st.button("🚀 Process Meeting", type="primary", use_container_width=True)
with col2:
    if st.session_state.result:
        st.caption(f"Last processed: **{st.session_state.result.get('title', 'Untitled')}**")

if process_btn:
    if not source:
        st.warning("Please upload a file or enter a YouTube URL.")
    elif input_mode == "Upload file" and uploaded and uploaded.name.lower().endswith(".pdf"):
        pass
    elif language == "hinglish" and not os.getenv("SARVAM_API_KEY"):
        st.error("Set SARVAM_API_KEY in .env to process Hinglish audio.")
    else:
        st.session_state.chat_history = []
        progress = st.progress(0, text="Starting...")
        status_box = st.empty()
        start = time.time()

        def update_status(msg: str):
            status_box.info(f"⏳ {msg}")

        try:
            update_status("Initializing pipeline...")
            progress.progress(10, text="Processing input...")

            result = run_pipeline(source, language=language, status_callback=update_status)

            progress.progress(100, text="Done!")
            elapsed = time.time() - start

            st.session_state.result = result
            st.session_state.rag_chain = result["rag_chain"]
            st.session_state.chat_history = []

            status_box.success(f"✅ Processed in {elapsed:.1f}s — {result['title']}")
            st.rerun()
        except Exception as e:
            progress.empty()
            status_box.error(f"Error: {e}")
        finally:
            if uploaded and source and os.path.exists(source):
                try:
                    os.remove(source)
                except OSError:
                    pass

result = st.session_state.result

if result:
    tab_summary, tab_actions, tab_chat, tab_transcript = st.tabs(
        ["📋 Summary", "✅ Insights", "💬 Ask AI", "📄 Full Content"]
    )

    with tab_summary:
        st.subheader(result["title"])
        st.markdown(result["summary"])

    with tab_actions:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### Action Items")
            st.markdown(result["action_items"])
            st.markdown("### Key Decisions")
            st.markdown(result["key_decisions"])
        with c2:
            st.markdown("### Open Questions")
            st.markdown(result["open_questions"])

    with tab_chat:
        st.markdown("Ask questions about the meeting or document. Answers are grounded in your content via RAG.")

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        question = st.chat_input("Ask about this meeting...")
        if question:
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching knowledge base..."):
                    try:
                        chain = st.session_state.rag_chain or load_rag_chain()
                        answer = ask_question(chain, question)
                    except Exception as e:
                        answer = f"Sorry, I could not answer: {e}"
                st.markdown(answer)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

    with tab_transcript:
        st.text_area(
            "Full extracted content",
            value=result["transcript"],
            height=400,
            disabled=True,
        )
        st.download_button(
            "Download transcript",
            data=result["transcript"],
            file_name="meeting_transcript.txt",
            mime="text/plain",
        )
else:
    st.info("Upload a file or paste a YouTube URL, then click **Process Meeting** to get started.")

    st.markdown("### Supported inputs")
    st.markdown(
        """
        | Type | Formats | Notes |
        |------|---------|-------|
        | **PDF** | `.pdf` | Text-based PDFs (not scanned images) |
        | **Audio** | `.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac` | English, Hindi, Hinglish |
        | **Video** | `.mp4`, `.mkv`, `.avi`, `.mov`, `.webm` | Audio is extracted automatically |
        | **YouTube** | Any public URL | Audio downloaded via yt-dlp |
        """
    )
