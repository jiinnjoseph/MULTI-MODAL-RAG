import os
import streamlit as st
import uuid
from dotenv import load_dotenv
from Retrieval.qdrant_client import get_client
from Utils.upload_utils import _upload_signature


load_dotenv()


# Avoid macOS fork + native-library crashes when Streamlit reloads.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


st.set_page_config(
    page_title="Multimodal RAG",
    page_icon="🤖",
    layout="wide",
)

CUSTOM_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<script src="https://cdn.tailwindcss.com"></script>
<script>
  // Tailwind design tokens for the hand-authored hero/console markup below.
  // (Streamlit's own widgets don't expose class hooks, so they're themed
  // with the matching CSS variables further down instead.)
  window.tailwind = window.tailwind || {};
  tailwind.config = {
    theme: {
      extend: {
        colors: {
          ink:      { 950:'#131211', 900:'#1C1A17', 800:'#221F1B', 700:'#2E2A25' },
          mist:     { 300:'#F3EFE9', 500:'#A39B8F', 700:'#6B655C' },
          sky:      { DEFAULT:'#3FBEEB', strong:'#1E9CCB', soft:'rgba(63,190,235,0.14)' },
        },
        fontFamily: {
          display: ['"Space Grotesk"', 'sans-serif'],
          sans: ['Inter', 'sans-serif'],
          mono: ['"JetBrains Mono"', 'monospace'],
        },
      }
    }
  }
</script>

<style>
:root{
  --bg:#131211;
  --surface:#1C1A17;
  --surface-raised:#221F1B;
  --surface-hover:#28241F;
  --border:#2E2A25;
  --border-soft:#211E1A;
  --text:#F3EFE9;
  --text-soft:#A39B8F;
  --text-faint:#6B655C;

  --accent:#3FBEEB;
  --accent-soft:#3FBEEB14;
  --accent-strong:#1E9CCB;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"]{
  background:
    radial-gradient(900px 420px at 15% -12%, rgba(63,190,235,0.07), transparent 60%),
    var(--bg) !important;
}
[data-testid="stHeader"]{ background:transparent !important; }
[data-testid="stToolbar"]{ visibility:hidden; }

* { font-family:'Inter', sans-serif; }

.block-container{
  padding-top:2.4rem;
  padding-bottom:4rem;
  max-width:1120px;
}

/* ---------- Hero / minimal header (hand-authored Tailwind markup) ---------- */
.hero-eyebrow{
  letter-spacing:0.16em;
}
.temp-track{
  background:var(--border-soft);
}
.temp-fill{
  transition:width 0.35s ease, background-color 0.35s ease;
}

/* legacy h1 fallback, kept minimal in case st.title is ever restored */
h1{
  font-family:'Space Grotesk', sans-serif !important;
  font-weight:700 !important;
  color:var(--text) !important;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"]{
  background:var(--surface) !important;
  border-right:1px solid var(--border-soft) !important;
}
[data-testid="stSidebar"] .block-container{
  padding-top:2.2rem;
}
[data-testid="stSidebar"] label p{
  font-family:'JetBrains Mono', monospace !important;
  font-size:0.72rem !important;
  letter-spacing:0.08em !important;
  text-transform:uppercase;
  color:var(--text-soft) !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{
  color:var(--text-faint) !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"]{
  background:var(--accent) !important;
  border-color:var(--accent) !important;
  box-shadow:0 0 0 4px var(--accent-soft) !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div{
  background:var(--accent) !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div:first-child{
  background:var(--border) !important;
}
[data-testid="stTickBar"]{ display:none; }

/* ---------- Upload columns (modality console cards) ---------- */
div[data-testid="stHorizontalBlock"]{
  gap:18px;
}
div[data-testid="stHorizontalBlock"] div[data-testid="column"]{
  background:linear-gradient(180deg, var(--surface) 0%, var(--surface) 100%);
  border:1px solid var(--border);
  border-radius:16px;
  padding:20px 18px 18px 18px;
  transition:border-color 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease;
}
div[data-testid="stHorizontalBlock"] div[data-testid="column"]:hover{
  border-color:var(--accent-strong);
  box-shadow:0 8px 28px rgba(30,156,203,0.10);
  transform:translateY(-1px);
}

div[data-testid="column"] h3{
  font-family:'JetBrains Mono', monospace !important;
  font-weight:600 !important;
  font-size:0.72rem !important;
  letter-spacing:0.12em !important;
  text-transform:uppercase;
  color:var(--accent) !important;
  margin-bottom:12px !important;
  padding-bottom:0 !important;
}

[data-testid="stFileUploaderDropzone"]{
  background:var(--surface-raised) !important;
  border:1.5px dashed var(--border) !important;
  border-radius:10px !important;
  transition:border-color 0.15s ease, background 0.15s ease;
}
[data-testid="stFileUploaderDropzone"]:hover{
  border-color:var(--accent) !important;
  background:var(--surface-hover) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] span{
  font-size:0.82rem !important;
  color:var(--text-soft) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] small{
  font-size:0.7rem !important;
  color:var(--text-faint) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] svg{
  fill:var(--text-faint) !important;
}
[data-testid="stFileUploader"] section button{
  font-family:'Inter', sans-serif !important;
  font-size:0.76rem !important;
  font-weight:500 !important;
  border:1px solid var(--border) !important;
  background:var(--surface-hover) !important;
  color:var(--text) !important;
  border-radius:8px !important;
}
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"]{
  background:var(--surface-raised) !important;
  border-radius:8px !important;
  border:1px solid var(--border) !important;
}
[data-testid="stFileUploaderFileName"]{
  color:var(--text) !important;
  font-size:0.82rem !important;
}

/* ---------- Alerts (st.success / st.error / st.info / st.warning) ---------- */
[data-testid="stAlert"]{
  border-radius:12px !important;
  border:1px solid var(--border) !important;
  background:var(--surface) !important;
  padding:14px 18px !important;
  margin-top:28px !important;
}
[data-testid="stAlertContentSuccess"]{ color:#7FE9CD !important; }
div[data-baseweb="notification"][kind="success"]{
  background:#0E241F !important;
  border:1px solid #145F52 !important;
}
div[data-baseweb="notification"][kind="success"] *{
  color:#6EE7DB !important;
}
div[data-baseweb="notification"][kind="info"]{
  background:#141B2C !important;
  border:1px solid var(--border) !important;
}
div[data-baseweb="notification"][kind="info"] *{
  color:var(--text-soft) !important;
}
div[data-baseweb="notification"][kind="error"]{
  background:#2A1518 !important;
  border:1px solid #6B2530 !important;
}
div[data-baseweb="notification"][kind="error"] *{
  color:#F2A0AC !important;
}
div[data-baseweb="notification"][kind="warning"]{
  background:#2A2310 !important;
  border:1px solid #6B5A1F !important;
}
div[data-baseweb="notification"][kind="warning"] *{
  color:#F2D27A !important;
}

/* ---------- Bottom composer bar (form: text input + arrow submit) ---------- */
.block-container{
  padding-bottom:7.5rem !important;
}

[data-testid="stForm"]{
  position:fixed !important;
  top:auto !important;
  height:auto !important;
  bottom:0;
  left:0;
  right:0;
  z-index:999;
  background:linear-gradient(to top, var(--bg) 65%, rgba(11,15,23,0));
  border:none;
  padding:18px 0 26px 0;
  display:flex;
  justify-content:center;
}
[data-testid="stForm"] > div{
  max-width:1120px;
  width:92%;
  margin:0 auto;
  background:var(--surface);
  border:1px solid var(--border);
  border-radius:30px;
  padding:6px 6px 6px 22px;
  box-shadow:0 12px 30px rgba(0,0,0,0.5);
  display:flex;
  align-items:center;
  transition:border-color 0.15s ease;
}
[data-testid="stForm"] > div:focus-within{
  border-color:var(--accent);
  box-shadow:0 12px 30px rgba(0,0,0,0.5), 0 0 0 3px rgba(63,190,235,0.16);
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
  font-size:0.96rem !important;
  box-shadow:none !important;
  padding:12px 0 !important;
}
[data-testid="stForm"] input::placeholder{
  color:var(--text-faint) !important;
}
[data-testid="stForm"] input:focus{ box-shadow:none !important; }

[data-testid="stForm"] button{
  border-radius:50% !important;
  width:42px !important;
  height:42px !important;
  min-height:42px !important;
  background:var(--accent) !important;
  border:none !important;
  color:#0A2530 !important;
  font-size:1.05rem !important;
  display:flex;
  align-items:center;
  justify-content:center;
  transition:filter 0.15s ease, transform 0.1s ease;
}
[data-testid="stForm"] button:hover{
  filter:brightness(1.08);
  transform:translateY(-1px);
}
[data-testid="stForm"] button p{ margin:0 !important; }

/* ---------- Answer output ---------- */
.block-container h3{
  font-family:'Inter', sans-serif !important;
  font-weight:600 !important;
  font-size:1.05rem !important;
  color:var(--text) !important;
  margin-top:32px !important;
  margin-bottom:14px !important;
  padding-bottom:12px !important;
  border-bottom:1px solid var(--border-soft) !important;
}

.block-container [data-testid="stMarkdownContainer"] p{
  color:var(--text) !important;
  font-size:0.98rem !important;
  line-height:1.7 !important;
}

/* ---------- Spinners ---------- */
[data-testid="stSpinner"] div{
  color:var(--text-soft) !important;
}

::selection{ background:var(--accent-soft); }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


with st.sidebar:
    st.markdown(
        '<div class="hero-eyebrow font-mono text-[11px] uppercase text-sky mb-5">Model Settings</div>',
        unsafe_allow_html=True,
    )
    temperature = st.slider(
        "Response Temperature",
        min_value=0.0,
        max_value=1.0,
        value=st.session_state.get("temperature", 0.6),
        step=0.05,
        key="temperature",
        help="Lower keeps answers precise and grounded in the retrieved chunks. "
             "Higher lets the model phrase and explore more freely.",
    )
    if temperature < 0.35:
        temp_label = "Precise"
    elif temperature < 0.7:
        temp_label = "Balanced"
    else:
        temp_label = "Exploratory"
    st.caption(f"{temp_label} · applied to the next answer generated")


def _lerp_hex(c1: str, c2: str, t: float) -> str:
    """Interpolate between two hex colors for the temperature indicator."""
    c1, c2 = c1.lstrip("#"), c2.lstrip("#")
    r1, g1, b1 = int(c1[0:2], 16), int(c1[2:4], 16), int(c1[4:6], 16)
    r2, g2, b2 = int(c2[0:2], 16), int(c2[2:4], 16), int(c2[4:6], 16)
    r = round(r1 + (r2 - r1) * t)
    g = round(g1 + (g2 - g1) * t)
    b = round(b1 + (b2 - b1) * t)
    return f"#{r:02X}{g:02X}{b:02X}"


_temp_color = _lerp_hex("#6B655C", "#3FBEEB", temperature)

HERO_HTML = f"""
<div class="w-full pt-2 pb-9 border-b border-[#221F1B]">
  <div class="hero-eyebrow font-mono text-[11px] uppercase text-sky/90 mb-4">
    Multimodal Retrieval Engine
  </div>
  <h1 class="font-display text-4xl md:text-[2.65rem] font-semibold text-mist-300 leading-[1.1] tracking-tight max-w-2xl">
    Ask anything across documents, audio, video &amp; <span class="text-sky">images</span>
  </h1>
  <p class="mt-4 text-[0.95rem] text-mist-500 max-w-xl leading-relaxed">
    Drop in source material below and query it in natural language &mdash; every
    modality is embedded, indexed, and retrieved through one unified pipeline.
  </p>

  <div class="mt-7 flex items-center gap-3">
    <div class="temp-track w-32 h-1 rounded-full overflow-hidden">
      <div class="temp-fill h-full rounded-full" style="width:{temperature * 100:.0f}%; background-color:{_temp_color};"></div>
    </div>
    <span class="font-mono text-[11px] text-mist-700">temp {temperature:.2f} &middot; {temp_label.lower()}</span>
  </div>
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


col_pdf, col_audio, col_video ,col_image= st.columns(4)

with col_pdf:
    st.subheader("[ DOC ]")
    document_file = st.file_uploader(
        "Upload a Document",
        type=DOCUMENT_TYPES,
        key="document_uploader",
    )

with col_audio:
    st.subheader("[ AUD ]")
    audio_file = st.file_uploader(
        "Upload an audio file",
        type=AUDIO_TYPES,
        key="audio_uploader",
    )

with col_video:
    st.subheader("[ VID ]")
    video_file = st.file_uploader(
        "Upload a video file",
        type=VIDEO_TYPES,
        key="video_uploader",

    )


with col_image:
    st.subheader("[ IMG ]")
    image_file = st.file_uploader(
        "Upload an Image",
        type=IMAGE_TYPES,
        key= "image_uploader"
    )
 
any_uploaded = document_file or audio_file or video_file or image_file
upload_signature = _upload_signature(document_file, audio_file, video_file , image_file)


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

        try:
            from Ingestion.ingestion import process_audio, process_document, process_video, process_image
            from Retrieval.indexing import index_text_chunks, index_image_vectors
        except Exception as exc:
            st.error(f"Could not initialize the ingestion pipeline: {exc}")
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
        from Retrieval.retrieval import retrieve
        from Generation.generation import generate_answer
    except Exception as exc:
        st.error(f"Could not load the retrieval/generation modules: {exc}")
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
            gen_kwargs["temperature"] = st.session_state.get("temperature", 0.6)

        answer = generate_answer(**gen_kwargs)

        if not accepts_temperature:
            st.caption(
                "⚠️ The temperature slider is set, but `generate_answer()` doesn't accept a "
                "`temperature` argument yet — see the note below to wire it up."
            )

    st.markdown("### Answer")
    st.write(answer)