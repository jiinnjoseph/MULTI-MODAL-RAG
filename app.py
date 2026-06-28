import os
import streamlit as st
import uuid
from dotenv import load_dotenv
from Retrieval.qdrant_client import get_client
from Ingestion.ingestion import process_audio, process_document, process_video,process_image
from Retrieval.indexing import index_text_chunks,index_image_vectors
from Generation.generation import generate_answer
from Retrieval.retrieval import retrieve
from Utils.upload_utils import _upload_signature



load_dotenv()
client = get_client()


# Avoid macOS fork + native-library crashes when Streamlit reloads.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


st.set_page_config(
    page_title="Multimodal RAG",
    page_icon="🤖",
    layout="wide",
)


# ─────────────────────────────────────────────────────────────────────────
# Theme — professional dark mode (enterprise register)
#
# Color    — bg #0F1115 · surface #161A20 · surface-raised #1C212A
#            accent (primary) #4FD1C5 (cyan-teal) · text #E7E9EC · text-soft #8A929E
# Type     — "Inter" for everything; "JetBrains Mono" for counts/labels
# This block is pure CSS injection via st.markdown — no Streamlit logic
# below this point has been altered from the original.
# ─────────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">

<style>
:root{
  --bg:#0F1115;
  --surface:#161A20;
  --surface-raised:#1C212A;
  --surface-hover:#232936;
  --border:#262C38;
  --border-soft:#1D222C;
  --text:#E7E9EC;
  --text-soft:#8A929E;
  --text-faint:#5B6270;

  --accent:#4FD1C5;
  --accent-soft:#4FD1C514;
  --accent-strong:#36B5A9;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"]{
  background:var(--bg) !important;
}
[data-testid="stHeader"]{ background:transparent !important; }
[data-testid="stToolbar"]{ visibility:hidden; }

* { font-family:'Inter', sans-serif; }

.block-container{
  padding-top:3rem;
  padding-bottom:4rem;
  max-width:1080px;
}

/* ---------- Title ---------- */
h1{
  font-family:'Inter', sans-serif !important;
  font-weight:700 !important;
  font-size:2.1rem !important;
  letter-spacing:-0.01em !important;
  color:var(--text) !important;
  margin-bottom:0.3rem !important;
  padding-bottom:0 !important;
}
h1 + div{ margin-bottom:0 !important; }

/* faux subtitle rule under the title for breathing room */
.block-container > div:nth-child(2){
  border-bottom:1px solid var(--border-soft);
  padding-bottom:2.2rem;
  margin-bottom:2.2rem;
}

/* ---------- Upload columns ---------- */
div[data-testid="stHorizontalBlock"]{
  gap:20px;
}
div[data-testid="stHorizontalBlock"] div[data-testid="column"]{
  background:var(--surface);
  border:1px solid var(--border);
  border-radius:14px;
  padding:22px 20px 20px 20px;
  transition:border-color 0.15s ease;
}
div[data-testid="stHorizontalBlock"] div[data-testid="column"]:hover{
  border-color:var(--accent-strong);
}

div[data-testid="column"] h3{
  font-family:'Inter', sans-serif !important;
  font-weight:600 !important;
  font-size:0.95rem !important;
  color:var(--text) !important;
  margin-bottom:14px !important;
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
  background:#0E2420 !important;
  border:1px solid #1F6F5E !important;
}
div[data-baseweb="notification"][kind="success"] *{
  color:#7FE9CD !important;
}
div[data-baseweb="notification"][kind="info"]{
  background:#15202B !important;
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
/* Reserve space at the bottom of the page so content isn't hidden behind
   the fixed bar. */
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
  background:linear-gradient(to top, var(--bg) 65%, rgba(15,17,21,0));
  border:none;
  padding:18px 0 26px 0;
  display:flex;
  justify-content:center;
}
[data-testid="stForm"] > div{
  max-width:1080px;
  width:92%;
  margin:0 auto;
  background:var(--surface);
  border:1px solid var(--border);
  border-radius:30px;
  padding:6px 6px 6px 22px;
  box-shadow:0 12px 30px rgba(0,0,0,0.45);
  display:flex;
  align-items:center;
  transition:border-color 0.15s ease;
}
[data-testid="stForm"] > div:focus-within{
  border-color:var(--accent);
  box-shadow:0 12px 30px rgba(0,0,0,0.45), 0 0 0 3px rgba(79,209,197,0.14);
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
  color:#06201D !important;
  font-size:1.05rem !important;
  display:flex;
  align-items:center;
  justify-content:center;
  transition:background 0.15s ease, transform 0.1s ease;
}
[data-testid="stForm"] button:hover{
  background:var(--accent-strong) !important;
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


st.title("Multimodal RAG Assistant")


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
    st.subheader("📄 Document")
    document_file = st.file_uploader(
        "Upload a Document",
        type=DOCUMENT_TYPES,
        key="document_uploader",
    )

with col_audio:
    st.subheader("🎵 Audio")
    audio_file = st.file_uploader(
        "Upload an audio file",
        type=AUDIO_TYPES,
        key="audio_uploader",
    )

with col_video:
    st.subheader("🎬 Video")
    video_file = st.file_uploader(
        "Upload a video file",
        type=VIDEO_TYPES,
        key="video_uploader",

    )


with col_image:
    st.subheader("📸 Image")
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
                    document_id=st.session_state["current_document_id"]
                )
                 
                if audio_chunks["images"]:
                    index_image_vectors(
                        client,
                        images=audio_chunks["images"],
                        descriptions=[audio_chunks["image_descriptions"]],
                        modality="audio",
                        source=image_file.name,
                        document_id=st.session_state["current_document_id"], 
                    )

            if video_file:
                video_chunks = process_video(video_file)

                total_chunks += index_text_chunks(
                    client,
                    video_chunks["text_chunks"],
                    modality="video",
                    source=video_file.name,
                    document_id=st.session_state["current_document_id"]
                    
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
        st.form_submit_button("➤")

if question:
        
        try:
            client = get_client()
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        try:
            with st.spinner("Retrieving relevant information..."):
                results = retrieve(query=question, client=client, document_id=st.session_state["current_document_id"],limit=5)
        except Exception as exc:
            st.error(f"Could not reach Qdrant: {exc}")
            st.info(
                "Check that Qdrant is running and that `QDRANT_URL` in `.env` points to your cluster."
            )
            st.stop()

        with st.spinner("Generating answer..."):
            answer = generate_answer(
                user_question=question,
                retrieved_chunks=results,
            )

        st.markdown("### Answer")
        st.write(answer)