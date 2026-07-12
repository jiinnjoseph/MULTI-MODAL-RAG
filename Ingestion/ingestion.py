from __future__ import annotations
import ssl
import tempfile
import base64
import streamlit as st
import cv2
import pandas as pd
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from google import genai
import certifi
import numpy as np
import ffmpeg
from google.genai import types
from docx import Document
import docx.oxml.ns as ns
import pytesseract
import mimetypes
import tempfile
from pathlib import Path
from google.genai import types
from faster_whisper import WhisperModel
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from groq import Groq
from dotenv import load_dotenv
from ultralytics import YOLO
from Utils.secrets import get_secret
from langchain_text_splitters import (
    MarkdownTextSplitter,
    RecursiveCharacterTextSplitter,
    RecursiveJsonSplitter,
)
from PIL import Image
from pypdf import PdfReader

load_dotenv()

gemini_api_key = get_secret("GEMINI_API_KEY")
if gemini_api_key:
    client = genai.Client(api_key=gemini_api_key)
else:
    client = None


@lru_cache(maxsize=1)
def _get_whisper_model():
    return WhisperModel("base", device="cpu",compute_type="int8",)



def _get_gemini_client():
    if client is None:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Please add it to Streamlit Cloud secrets or your local .env file."
        )
    return client

ssl._create_default_https_context = lambda: ssl.create_default_context(
    cafile=certifi.where()
)

SUPPORTED_DOCUMENTS = {".pdf", ".docx", ".pptx", ".xlsx", ".xls", ".csv", ".tsv", ".txt", ".md", ".json",}
SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff", ".tif"}
SUPPORTED_AUDIO = {".mp3", ".wav", ".m4a"}
SUPPORTED_VIDEO = {".mp4", ".mkv", ".mov", ".avi", ".webm"}

_VISION_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


_RAG_PROMPT = """
Extract all information from this image for a RAG knowledge base.
Be precise and literal — do not infer or assume anything not clearly visible.
Structure your output as:
- Type: (screenshot / chart / diagram / document / photo / other)
- Text content: (all visible text, exactly as written)
- Visual content: (describe charts, diagrams, tables, layouts)
- Key information: (the most important facts for retrieval)
If something is unclear or not visible, say 'not visible' — do not guess.
"""

_OCR_PROMPT = """
Extract all visible text from this image exactly as written.
Respond only with the text and nothing else.
If no text is visible, respond with an empty string.
"""

AUDIO_PROMPT = PROMPT = """
Analyze this audio.

Return:
1. A verbatim transcript of all spoken content.
2. A summary.
3. Description of music.
4. Description of environmental sounds.
5. Speaker information if multiple speakers exist.
6. Important keywords.

If there is no speech, state that clearly and describe the audio instead.
"""

_GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"


@st.cache_resource
def _get_vision_model():
    return YOLO("yolov8n.pt")

@lru_cache(maxsize=1)
def _get_groq_client() -> Groq:
    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set.")
    return Groq(api_key=api_key)


def _describe_image(
    img_bytes: bytes,
    media_type: str = "image/png",
    prompt: str = _RAG_PROMPT,
) -> str:
    image_b64 = base64.b64encode(img_bytes).decode("utf-8")

    response = _get_groq_client().chat.completions.create(
        model=_GROQ_VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt.strip(),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{image_b64}"
                        },
                    },
                ],
            }
        ],
        temperature=0,
    )

    return response.choices[0].message.content.strip()


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _prepare_image(data: bytes, ext: str) -> tuple[bytes, str]:
    """Convert unsupported formats (BMP, TIFF) to PNG for GROQ vision."""
    if ext not in _VISION_MEDIA_TYPES:
        return _pil_to_png_bytes(Image.open(BytesIO(data))), "image/png"
    return data, _VISION_MEDIA_TYPES[ext]


def _ocr_image_bytes(img_bytes: bytes) -> str:
    image = Image.open(BytesIO(img_bytes)).convert("RGB")
    try:
        text = pytesseract.image_to_string(image)
        if text and text.strip():
            return text.strip()
    except Exception:
        pass
    return _describe_image(img_bytes, media_type="image/png", prompt=_OCR_PROMPT)


def _extract_video_frames(
    video_path: Path,
    frame_interval: float = 2.0,
    max_frames: int = 5,
) -> list[bytes]:

    frame_interval = float(frame_interval)

    frame_bytes: list[bytes] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        frames_pattern = str(Path(tmp_dir) / "frame_%04d.jpg")

        (
            ffmpeg
            .input(str(video_path))
            .filter("fps", fps=1.0 / frame_interval)
            .output(
                frames_pattern,
                start_number=1,
                vframes=max_frames,
                format="image2",
            )
            .overwrite_output()
            .run(quiet=True)
        )

        for frame_file in sorted(Path(tmp_dir).glob("frame_*.jpg")):
            frame_bytes.append(frame_file.read_bytes())

    return frame_bytes

def _extract_pdf(data: bytes) -> str:
    reader = PdfReader(BytesIO(data))
    parts: list[str] = []
    for i, page in enumerate(reader.pages, 1):
        text = page.extract_text()
        if text and text.strip():
            parts.append(f"[Page {i} - Text]\n{text.strip()}")
        for j, img_obj in enumerate(page.images, 1):
            try:
                img_bytes = _pil_to_png_bytes(Image.open(BytesIO(img_obj.data)))
                parts.append(f"[Page {i} - Image {j}]\n{_describe_image(img_bytes)}")
            except Exception:
                continue
    return "\n\n".join(parts)


def _extract_docx(data: bytes) -> str:
   
    doc = Document(BytesIO(data))
    parts: list[str] = []
    for block in doc.element.body:
        if block.tag == ns.qn("w:p"):
            text = "".join(n.text or "" for n in block.iter() if n.tag == ns.qn("w:t"))
            if text.strip():
                parts.append(text.strip())
        elif block.tag == ns.qn("w:tbl"):
            for row in block.iter(ns.qn("w:tr")):
                cells = [
                    "".join(n.text or "" for n in cell.iter(ns.qn("w:t"))).strip()
                    for cell in row.iter(ns.qn("w:tc"))
                ]
                if any(cells):
                    parts.append(" | ".join(cells))
    for rel in doc.part.rels.values():
        if "image" in rel.reltype:
            try:
                img_bytes = _pil_to_png_bytes(Image.open(BytesIO(rel.target_part.blob)))
                parts.append(f"[Embedded Image]\n{_describe_image(img_bytes)}")
            except Exception:
                continue
    return "\n\n".join(parts)


def _extract_pptx(data: bytes) -> str:
   
    prs = Presentation(BytesIO(data))
    parts: list[str] = []
    for i, slide in enumerate(prs.slides, 1):
        slide_parts: list[str] = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                slide_parts.append(shape.text.strip())
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                try:
                    img_bytes = _pil_to_png_bytes(Image.open(BytesIO(shape.image.blob)))
                    slide_parts.append(f"[Image]\n{_describe_image(img_bytes)}")
                except Exception:
                    continue
        if slide_parts:
            parts.append(f"[Slide {i}]\n" + "\n\n".join(slide_parts))
    return "\n\n".join(parts)


def _extract_xlsx(data: bytes) -> str:
   
    xl = pd.ExcelFile(BytesIO(data))
    parts: list[str] = []
    for sheet in xl.sheet_names:
        df = xl.parse(sheet).fillna("").astype(str)
        parts.append(f"[Sheet: {sheet}]\n{df.to_string(index=False)}")
    return "\n\n".join(parts)


def _extract_csv(data: bytes) -> str:
    
    try:
        df = pd.read_csv(BytesIO(data), encoding="utf-8").fillna("").astype(str)
    except UnicodeDecodeError:
        df = pd.read_csv(BytesIO(data), encoding="latin-1").fillna("").astype(str)
    return df.to_string(index=False)


def _extract_text(data: bytes) -> str:
    return data.decode("utf-8", errors="ignore").strip()


_DOCUMENT_EXTRACTORS = {
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
    ".pptx": _extract_pptx,
    ".xlsx": _extract_xlsx,
    ".xls": _extract_xlsx,
    ".csv": _extract_csv,
    ".tsv": _extract_csv,
    ".txt": _extract_text,
    ".md": _extract_text,
    ".json": _extract_text,
}


def extract_document_content(file_bytes: bytes, filename: str) -> str:
    ext = Path(filename).suffix.lower()
    extractor = _DOCUMENT_EXTRACTORS.get(ext)
    if not extractor:
        raise ValueError(f"Unsupported format: '{ext}'. Supported: {list(_DOCUMENT_EXTRACTORS)}")
    text = extractor(file_bytes)
    if not text.strip():
        raise ValueError(f"Extraction returned empty content for '{filename}'.")
    return text


def split_document(
    text: str,
    filename: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[str]:
    ext = Path(filename).suffix.lower()
    if ext in (".xlsx", ".xls", ".csv", ".tsv"):
        return [line for line in text.splitlines() if line.strip()]
    if ext == ".json":
        import json

        return RecursiveJsonSplitter(max_chunk_size=chunk_size).split_text(
            json_data=json.loads(text)
        )
    if ext == ".md":
        return MarkdownTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        ).split_text(text)
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    ).split_text(text)


def extract_image_content(image_bytes: bytes, filename: str) -> dict:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_IMAGES:
        raise ValueError(f"Unsupported image format: '{ext}'. Supported: {SUPPORTED_IMAGES}")
    data, media_type = _prepare_image(image_bytes, ext)
    text = _describe_image(data, media_type)
    if not text:
        raise ValueError(f"Vision extraction returned empty content for '{filename}'.")
    return {"filename": filename, "text": text, "method": "vision"}


def split_image_content(
    extracted: dict,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[dict]:
    text = extracted.get("text", "").strip()
    if not text:
        raise ValueError(f"No content to split for '{extracted.get('filename')}'")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [
        {
            "chunk_index": i,
            "text": chunk,
            "source": extracted["filename"],
            "method": "vision",
        }
        for i, chunk in enumerate(splitter.split_text(text))
    ]




def _transcribe_audio_whisper(audio_path: Path) -> str:
    """Primary transcription using Whisper."""

    model = _get_whisper_model()
    segments, _ = model.transcribe(str(audio_path))

    text = " ".join(segment.text.strip() for segment in segments).strip()

    if (
    not text
    or len(text.split()) < 5
    or text.lower() in {
        "[music]",
        "music",
        "[applause]",
        "...",
    }):
     raise RuntimeError("Whisper produced insufficient transcript.")

    return text


def _transcribe_audio_gemini(audio_path: Path) -> str:
    """Fallback transcription using Gemini File API."""
    gemini_client = _get_gemini_client()

    if gemini_client is None:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    uploaded = gemini_client.files.upload(file=str(audio_path))

    response = gemini_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            uploaded,
            "Transcribe this audio exactly. Return only the transcript.",
        ],
    )

    return response.text.strip()


def extract_audio_content(file_bytes: bytes, filename: str) -> str:
    suffix = Path(filename).suffix or ".wav"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)

    try:
        
        try:
            return _transcribe_audio_whisper(tmp_path)
        except Exception as e:
            print(f"Whisper failed: {e}")

        try:
            return _transcribe_audio_gemini(tmp_path)
        except Exception as e:
            print(f"Gemini File API failed: {e}")

        gemini_client = _get_gemini_client()

        if gemini_client is None:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        mime_type = (
            mimetypes.guess_type(filename)[0]
            or "audio/wav"
        )

        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                AUDIO_PROMPT,
                types.Part.from_bytes(
                    data=file_bytes,
                    mime_type=mime_type,
                ),
            ],
        )

        return response.text.strip()

    finally:
        tmp_path.unlink(missing_ok=True)



         
def split_audio_content(
    text: str, chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[str]:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    ).split_text(text)


def extract_video_content(
    file_bytes: bytes,
    filename: str,
    frame_interval: float = 2.0,
    max_frames: int = 5,
) -> str:
    """Transcribe audio via Whisper and optionally OCR/describe sampled frames."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_VIDEO:
        raise ValueError(f"Unsupported video format: '{ext}'. Supported: {SUPPORTED_VIDEO}")

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_vid:
        tmp_vid.write(file_bytes)
        tmp_vid_path = Path(tmp_vid.name)

    tmp_audio_path = tmp_vid_path.with_suffix(".wav")
    try:
        ffmpeg.input(str(tmp_vid_path)).output(
            str(tmp_audio_path), ac=1, ar=16000
        ).overwrite_output().run(quiet=True)

        audio_text = extract_audio_content(tmp_audio_path.read_bytes(),tmp_audio_path.name,)

        frame_texts: list[str] = []
        frame_descriptions: list[str] = []
        try:
            frames = _extract_video_frames(
                tmp_vid_path, frame_interval=frame_interval, max_frames=max_frames
            )
            for frame_bytes in frames:
                ocr_text = _ocr_image_bytes(frame_bytes)
                if ocr_text:
                    frame_texts.append(ocr_text)
                description = _describe_image(
                    frame_bytes,
                    media_type="image/jpeg",
                    prompt=(
                        "Describe the scene, objects, and incidents visible in this "
                        "video frame for RAG retrieval. Be factual and concise."
                    ),
                )
                if description:
                    frame_descriptions.append(description)
        except Exception:
            pass

        parts: list[str] = []
        if audio_text:
            parts.append(audio_text)
        if frame_texts:
            parts.append("[Video frame OCR]\n" + "\n\n".join(frame_texts))
        if frame_descriptions:
            parts.append("[Video frame description]\n" + "\n\n".join(frame_descriptions))

        combined = "\n\n".join(parts)
        if not combined.strip():
            raise ValueError(f"Video extraction returned empty content for '{filename}'.")
        return combined
    finally:
        tmp_vid_path.unlink(missing_ok=True)
        tmp_audio_path.unlink(missing_ok=True)



def detect_objects(frame_bytes: bytes):
    np_arr = np.frombuffer(frame_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    model = _get_vision_model()
    results = model(img, verbose=False)[0]

    objects = []

    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        conf = float(box.conf[0])

        objects.append({
            "label": label,
            "confidence": conf
        })

    return objects

def split_video_content(
    text: str, chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[str]:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    ).split_text(text)



def process_document(uploaded_file):
    file_bytes = uploaded_file.read()
    text = extract_document_content(
        file_bytes,
        uploaded_file.name,
    )
    chunks = split_document(text,uploaded_file.name)

    return {
        "text_chunks": chunks,
        "images": [],
        "image_descriptions": [],
    }


def process_image(uploaded_file):
    img_bytes = uploaded_file.read()
    image = Image.open(BytesIO(img_bytes)).convert("RGB")
    description = _describe_image(
        img_bytes,
        media_type=uploaded_file.type,
    )

    return {
        "image": image,
        "description": description,
    }

def process_audio(uploaded_file):
    transcript = extract_audio_content(
        uploaded_file.read(),
        uploaded_file.name,
    )

    return {
        "text_chunks": split_audio_content(transcript),
        "images": [],
        "image_descriptions": [],
    }


def process_video(uploaded_file):
    video_bytes = uploaded_file.read()
    filename = uploaded_file.name

    suffix = Path(filename).suffix

    with tempfile.NamedTemporaryFile(
        suffix=suffix,
        delete=False
    ) as tmp_video:
        tmp_video.write(video_bytes)
        video_path = Path(tmp_video.name)

    transcript = extract_video_content(video_bytes, filename)

    frames = _extract_video_frames(video_path, frame_interval=2.0)

    text_chunks = split_video_content(transcript)

    enriched_frames = []

    for frame in frames:
        objects = detect_objects(frame)

        enriched_frames.append({
            "frame": frame,
            "objects": objects,
        })

    video_path.unlink(missing_ok=True)

    images = []
    descriptions = []
    for frame_data in enriched_frames:
        frame_bytes = frame_data["frame"]
        image = Image.open(BytesIO(frame_bytes)).convert("RGB")
        images.append(image)
        descriptions.append(
            "Detected objects: "
            + ", ".join(obj["label"] for obj in frame_data["objects"])
            if frame_data["objects"]
            else "No objects detected."
        )

    return {
        "text_chunks": text_chunks,
        "images": images,
        "image_descriptions": descriptions,
    }