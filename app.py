import os
import streamlit as st
import uuid
from dotenv import load_dotenv
from Retrieval.qdrant_client import get_client
from Utils.upload_utils import _upload_signature
from Retrieval.retrieval import retrieve
from Generation.generation import generate_answer
from Ingestion.ingestion import process_audio, process_document, process_video, process_image
from Retrieval.indexing import index_text_chunks, index_image_vectors


load_dotenv()


os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

GENERATION_TEMPERATURE = 0.4


st.set_page_config(
    page_title="Multimodal RAG",
    page_icon="◆",
    layout="wide",
)

CUSTOM_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<script src="https://cdn.tailwindcss.com"></script>
<script>
  window.tailwind = window.tailwind || {};
  tailwind.config = {
    theme: {
      extend: {
        colors: {
          ink:    { 950:'#0A0B0F', 900:'#12131A', 800:'#171923', 700:'#1E212C' },
          mist:   { 200:'#F5F6FA', 400:'#A8ADBD', 600:'#6B7080' },
          accent: { DEFAULT:'#6C8CFF', strong:'#4E6FE0', soft:'rgba(108,140,255,0.12)' },
          violet: { DEFAULT:'#A78BFA' },
        },
        fontFamily: {
          display: ['"Plus Jakarta Sans"', 'sans-serif'],
          sans: ['Inter', 'sans-serif'],
          mono: ['"JetBrains Mono"', 'monospace'],
        },
      }
    }
  }
</script>

<style>
:root{
  --bg:#0A0B0F;
  --surface:#12131A;
  --surface-raised:#171923;
  --surface-hover:#1D2029;
  --border:#22252F;
  --border-soft:#191B23;
  --text:#F5F6FA;
  --text-soft:#A8ADBD;
  --text-faint:#5C6072;

  --accent:#6C8CFF;
  --accent-strong:#4E6FE0;
  --accent-soft:#6C8CFF1F;
  --violet:#A78BFA;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"]{
  background:
    radial-gradient(1000px 480px at 12% -10%, rgba(108,140,255,0.09), transparent 62%),
    radial-gradient(700px 380px at 92% 8%, rgba(167,139,250,0.06), transparent 60%),
    var(--bg) !important;
}
[data-testid="stHeader"]{ background:transparent !important; }
[data-testid="stToolbar"]{ visibility:hidden; }

* { font-family:'Inter', sans-serif; }

.block-container{
  padding-top:2.6rem;
  padding-bottom:8rem;
  max-width:1160px;
}

/* ---------- Hero ---------- */
.hero-section{
  padding-bottom:1.2rem;
}
.hero-badge{
  display:inline-flex;
  align-items:center;
  gap:8px;
  padding:6px 14px;
  border-radius:999px;
  background:var(--accent-soft);
  border:1px solid rgba(108,140,255,0.25);
}
.hero-badge-dot{
  width:6px; height:6px; border-radius:50%;
  background:var(--accent);
  box-shadow:0 0 8px var(--accent);
}

h1{
  font-family:'Plus Jakarta Sans', sans-serif !important;
  font-weight:800 !important;
  color:var(--text) !important;
}

.hero-title{
  margin:0 0 8px 0;
  line-height:1.08;
}

.hero-spacer{
  height:8px;
}

.hero-subtitle{
  margin:0;
  color:var(--text-soft);
  font-size:0.96rem;
  max-width:720px;
  line-height:1.7;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"]{
  background:var(--surface) !important;
  border-right:1px solid var(--border-soft) !important;
}
[data-testid="stSidebar"] .block-container{
  padding-top:2.4rem;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{
  color:var(--text-faint) !important;
}

.sidebar-brand{
  display:flex;
  align-items:center;
  gap:10px;
  margin-bottom:6px;
}
.sidebar-brand-mark{
  width:30px; height:30px;
  border-radius:9px;
  background:linear-gradient(135deg, var(--accent), var(--violet));
  display:flex; align-items:center; justify-content:center;
  font-family:'Plus Jakarta Sans', sans-serif;
  font-weight:800;
  font-size:0.85rem;
  color:#0A0B0F;
  flex-shrink:0;
}
.sidebar-brand-text{
  font-family:'Plus Jakarta Sans', sans-serif;
  font-weight:700;
  font-size:0.95rem;
  color:var(--text);
  line-height:1.2;
}
.sidebar-brand-sub{
  font-family:'JetBrains Mono', monospace;
  font-size:0.66rem;
  letter-spacing:0.08em;
  color:var(--text-faint);
  text-transform:uppercase;
}

.sidebar-divider{
  height:1px;
  background:var(--border-soft);
  margin:20px 0;
}

.sidebar-section-title{
  font-family:'JetBrains Mono', monospace;
  font-size:0.66rem;
  letter-spacing:0.1em;
  text-transform:uppercase;
  color:var(--text-faint);
  margin-bottom:12px;
}

.pipeline-row{
  display:flex;
  align-items:center;
  gap:10px;
  padding:8px 0;
  font-size:0.82rem;
  color:var(--text-soft);
}
.pipeline-dot{
  width:6px; height:6px; border-radius:50%;
  background:var(--text-faint);
  flex-shrink:0;
}
.pipeline-dot.active{
  background:var(--accent);
  box-shadow:0 0 6px var(--accent);
}

.status-pill{
  display:inline-flex;
  align-items:center;
  gap:7px;
  padding:5px 11px;
  border-radius:999px;
  background:var(--surface-raised);
  border:1px solid var(--border);
  font-family:'JetBrains Mono', monospace;
  font-size:0.7rem;
  color:var(--text-soft);
  margin-top:4px;
}
.status-pill-dot{
  width:6px; height:6px; border-radius:50%;
}
.status-pill-dot.ok{ background:#4ADE80; box-shadow:0 0 6px #4ADE80; }
.status-pill-dot.idle{ background:var(--text-faint); }

/* ---------- Upload section ---------- */
div[data-testid="stHorizontalBlock"]{
  gap:20px;
  align-items:stretch;
}
div[data-testid="stHorizontalBlock"] div[data-testid="column"]{
  padding:0 0.25rem;
  margin-top:0.35rem;
}
div[data-testid="stHorizontalBlock"] div[data-testid="column"] > div{
  padding-top:0.35rem;
}

div[data-testid="column"] h3{
  font-family:'JetBrains Mono', monospace !important;
  font-weight:600 !important;
  font-size:0.7rem !important;
  letter-spacing:0.1em !important;
  text-transform:uppercase;
  color:var(--accent) !important;
  margin-bottom:14px !important;
  padding-bottom:0 !important;
  display:flex;
  align-items:center;
  gap:8px;
}

[data-testid="stFileUploaderDropzone"]{
  background:var(--surface-raised) !important;
  border:1.5px dashed var(--border) !important;
  border-radius:12px !important;
  transition:border-color 0.18s ease, background 0.18s ease;
}
[data-testid="stFileUploaderDropzone"]:hover{
  border-color:var(--accent) !important;
  background:var(--surface-hover) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] span{
  font-size:0.8rem !important;
  color:var(--text-soft) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] small{
  font-size:0.68rem !important;
  color:var(--text-faint) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] svg{
  fill:var(--text-faint) !important;
}
[data-testid="stFileUploader"] section button{
  font-family:'Inter', sans-serif !important;
  font-size:0.74rem !important;
  font-weight:500 !important;
  border:1px solid var(--border) !important;
  background:var(--surface-hover) !important;
  color:var(--text) !important;
  border-radius:8px !important;
}
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"]{
  background:var(--surface-raised) !important;
  border-radius:9px !important;
  border:1px solid var(--border) !important;
}
[data-testid="stFileUploaderFileName"]{
  color:var(--text) !important;
  font-size:0.8rem !important;
}

/* ---------- Alerts ---------- */
[data-testid="stAlert"]{
  border-radius:14px !important;
  border:1px solid var(--border) !important;
  background:var(--surface) !important;
  padding:16px 20px !important;
  margin-top:26px !important;
}
div[data-baseweb="notification"][kind="success"]{
  background:#0E241F !important;
  border:1px solid #145F52 !important;
  border-radius:14px !important;
}
div[data-baseweb="notification"][kind="success"] *{
  color:#6EE7DB !important;
}
div[data-baseweb="notification"][kind="info"]{
  background:#12141F !important;
  border:1px solid var(--border) !important;
  border-radius:14px !important;
}
div[data-baseweb="notification"][kind="info"] *{
  color:var(--text-soft) !important;
}
div[data-baseweb="notification"][kind="error"]{
  background:#2A1518 !important;
  border:1px solid #6B2530 !important;
  border-radius:14px !important;
}
div[data-baseweb="notification"][kind="error"] *{
  color:#F2A0AC !important;
}
div[data-baseweb="notification"][kind="warning"]{
  background:#2A2310 !important;
  border:1px solid #6B5A1F !important;
  border-radius:14px !important;
}
div[data-baseweb="notification"][kind="warning"] *{
  color:#F2D27A !important;
}

/* ---------- Composer bar ---------- */
[data-testid="stForm"]{
  position:fixed !important;
  top:auto !important;
  height:auto !important;
  bottom:0;
  left:0;
  right:0;
  z-index:999;
  background:linear-gradient(to top, var(--bg) 60%, rgba(10,11,15,0));
  border:none;
  padding:20px 0 28px 0;
  display:flex;
  justify-content:center;
}
[data-testid="stForm"] > div{
  max-width:1160px;
  width:92%;
  margin:0 auto;
  background:var(--surface);
  border:1px solid var(--border);
  border-radius:20px;
  padding:8px 8px 8px 24px;
  box-shadow:0 16px 40px rgba(0,0,0,0.55);
  display:flex;
  align-items:center;
  transition:border-color 0.18s ease, box-shadow 0.18s ease;
}
[data-testid="stForm"] > div:focus-within{
  border-color:var(--accent);
  box-shadow:0 16px 40px rgba(0,0,0,0.55), 0 0 0 3px rgba(108,140,255,0.16);
}

[data-testid="stForm"] [data-testid="stTextInput"]{ flex:1; }
[data-testid="stForm"] [data-testid="stTextInput"] > div{
  border:none !important;
  background:transparent !important;
}
[data-testid="stForm"] input{
  border:none !important;
  background:transparent !important;
  color:var(--text) !important;
  font-size:0.98rem !important;
  box-shadow:none !important;
  padding:14px 0 !important;
}
[data-testid="stForm"] input::placeholder{
  color:var(--text-faint) !important;
}
[data-testid="stForm"] input:focus{ box-shadow:none !important; }

[data-testid="stForm"] button{
  border-radius:14px !important;
  width:46px !important;
  height:46px !important;
  min-height:46px !important;
  background:linear-gradient(135deg, var(--accent), var(--accent-strong)) !important;
  border:none !important;
  color:#0A0B0F !important;
  font-size:1.1rem !important;
  display:flex;
  align-items:center;
  justify-content:center;
  transition:filter 0.15s ease, transform 0.1s ease;
}
[data-testid="stForm"] button:hover{
  filter:brightness(1.1);
  transform:translateY(-1px) scale(1.02);
}
[data-testid="stForm"] button p{ margin:0 !important; }

/* ---------- Answer card ---------- */
.answer-card{
  margin-top:34px;
  background:var(--surface);
  border:1px solid var(--border);
  border-radius:18px;
  padding:26px 28px;
}
.answer-card-header{
  display:flex;
  align-items:center;
  gap:10px;
  margin-bottom:16px;
  padding-bottom:14px;
  border-bottom:1px solid var(--border-soft);
}
.answer-card-icon{
  width:26px; height:26px;
  border-radius:8px;
  background:var(--accent-soft);
  display:flex; align-items:center; justify-content:center;
  color:var(--accent);
  font-size:0.75rem;
  flex-shrink:0;
}
.answer-card-title{
  font-family:'Plus Jakarta Sans', sans-serif;
  font-weight:700;
  font-size:0.95rem;
  color:var(--text);
}

.block-container [data-testid="stMarkdownContainer"] p{
  color:var(--text) !important;
  font-size:0.98rem !important;
  line-height:1.75 !important;
}

/* ---------- Spinners ---------- */
[data-testid="stSpinner"] div{
  color:var(--text-soft) !important;
}

::selection{ background:var(--accent-soft); }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


HERO_HTML = """
<div class="hero-section w-full pt-1 pb-9 border-b border-[#191B23]">
  <div class="hero-badge mb-5">
    <span class="hero-badge-dot"></span>
    <span class="font-mono text-[10.5px] uppercase tracking-[0.12em] text-accent">Infinity AI | Multi-modal RAG</span>
  </div>
  <h1 class="hero-title text-4xl sm:text-5xl lg:text-6xl leading-tight">
    Infinity AI | Multi-modal RAG
  </h1>
  <div class="hero-spacer"></div>
  <p class="hero-subtitle">
    Drop in source material below and query it in natural language &mdash; every
    modality is embedded, indexed, and retrieved through one unified pipeline.
  </p>
</div>
"""

st.markdown(HERO_HTML, unsafe_allow_html=True)


if "current_document_id" not in st.session_state:
    st.session_state.current_document_id = None

if "indexed_signature" not in st.session_state:
    st.session_state.indexed_signature = None

if "indexed_chunk_count" not in st.session_state:
    st.session_state.indexed_chunk_count = 0


DOCUMENT_TYPES = ["pdf", "docx", "pptx", "xlsx", "xls", "csv", "tsv", "txt", "md", "json"]
AUDIO_TYPES = ["mp3", "wav", "m4a", "flac", "ogg"]
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "webm"]
IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "gif", "bmp", "tiff", "tif"]


upload_container = st.container()
with upload_container:
    col_left, col_mid_left, col_mid_right, col_right = st.columns([1, 1, 1, 1], gap="large")

    with col_left:
        st.subheader("[ DOC ]")
        document_file = st.file_uploader(
            "Upload a Document",
            type=DOCUMENT_TYPES,
            key="document_uploader",
        )

    with col_mid_left:
        st.subheader("[ AUD ]")
        audio_file = st.file_uploader(
            "Upload an audio file",
            type=AUDIO_TYPES,
            key="audio_uploader",
        )

    with col_mid_right:
        st.subheader("[ VID ]")
        video_file = st.file_uploader(
            "Upload a video file",
            type=VIDEO_TYPES,
            key="video_uploader",
        )

    with col_right:
        st.subheader("[ IMG ]")
        image_file = st.file_uploader(
            "Upload an Image",
            type=IMAGE_TYPES,
            key="image_uploader",
        )

any_uploaded = document_file or audio_file or video_file or image_file
upload_signature = _upload_signature(document_file, audio_file, video_file, image_file)


if any_uploaded and st.session_state.get("indexed_signature") != upload_signature:
    st.session_state["current_document_id"] = str(uuid.uuid4())

    try:
        client = get_client()
    except ValueError as exc:
        st.error(str(exc))
        st.info(
            "Find your cluster URL in the Qdrant Cloud dashboard under **Cluster Details**. "
            "For local development, run `docker run -p 6333:6333 qdrant/qdrant` "
            "and leave `QDRANT_URL` unset."
        )
        st.stop()

    total_chunks = 0
    with st.spinner("Processing and indexing uploaded files..."):
        if document_file:
            document_chunks = process_document(document_file)
            total_chunks += index_text_chunks(
                client,
                document_chunks["text_chunks"],
                modality="document",
                source=document_file.name,
                document_id=st.session_state["current_document_id"],
            )

        if audio_file:
            audio_chunks = process_audio(audio_file)
            total_chunks += index_text_chunks(
                client,
                audio_chunks["text_chunks"],
                modality="audio",
                source=audio_file.name,
                document_id=st.session_state["current_document_id"],
            )

            if audio_chunks.get("images"):
                index_image_vectors(
                    client,
                    images=audio_chunks["images"],
                    descriptions=audio_chunks.get("image_descriptions", []),
                    modality="audio",
                    source=audio_file.name,
                    document_id=st.session_state["current_document_id"],
                )

        if video_file:
            video_chunks = process_video(video_file)

            total_chunks += index_text_chunks(
                client,
                video_chunks["text_chunks"],
                modality="video",
                source=video_file.name,
                document_id=st.session_state["current_document_id"],
            )

            if video_chunks.get("images"):
                index_image_vectors(
                    client,
                    images=video_chunks["images"],
                    descriptions=video_chunks.get("image_descriptions", []),
                    modality="video",
                    source=video_file.name,
                    document_id=st.session_state["current_document_id"],
                )

        if image_file:
            image_data = process_image(image_file)

            total_chunks += index_text_chunks(
                client,
                [image_data["description"]],
                modality="image",
                source=image_file.name,
                document_id=st.session_state["current_document_id"],
            )

            index_image_vectors(
                client,
                images=[image_data["image"]],
                descriptions=[image_data["description"]],
                modality="image",
                source=image_file.name,
                document_id=st.session_state["current_document_id"],
            )

    st.session_state.indexed_signature = upload_signature
    st.session_state.indexed_chunk_count = total_chunks


if any_uploaded and st.session_state.get("indexed_chunk_count", 0) > 0:
    st.success(
        f"Indexed successfully! ({st.session_state.get('indexed_chunk_count', 0)} chunks in Qdrant)"
    )

with st.form(key="ask_form", clear_on_submit=False, border=False):
    input_col, btn_col = st.columns([0.94, 0.06])
    with input_col:
        question = st.text_input(
            "Ask anything about your context...",
            placeholder="Ask anything ...",
            label_visibility="collapsed",
            key="question_input",
        )
    with btn_col:
        submitted = st.form_submit_button("➤")

if submitted and question:
    try:
        client = get_client()
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    try:
        with st.spinner("Retrieving relevant information..."):
            results = retrieve(
                query=question,
                client=client,
                document_id=st.session_state["current_document_id"],
                limit=5,
            )
    except Exception as exc:
        st.error(f"Could not reach Qdrant: {exc}")
        st.info(
            "Check that Qdrant is running and that `QDRANT_URL` in `.env` points to your cluster.")
        st.stop()

    with st.spinner("Generating answer..."):
        gen_kwargs = {"user_question": question, "retrieved_chunks": results}

        import inspect
        try:
            accepts_temperature = "temperature" in inspect.signature(generate_answer).parameters
        except (TypeError, ValueError):
            accepts_temperature = False

        if accepts_temperature:
            gen_kwargs["temperature"] = GENERATION_TEMPERATURE

        answer = generate_answer(**gen_kwargs)

    st.markdown(
        """
        <div class="answer-card">
            <div class="answer-card-header">
                <div class="answer-card-icon">◆</div>
                <div class="answer-card-title">Answer</div>
            </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(answer)
    st.markdown("</div>", unsafe_allow_html=True)