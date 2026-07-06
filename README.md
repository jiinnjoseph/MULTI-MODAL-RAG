# Multimodal RAG Assistant

A Streamlit-based multimodal Retrieval-Augmented Generation (RAG) application that lets you upload documents, images, audio, and video, extract meaning from them, index the content into Qdrant, and ask questions about the uploaded context.

This project combines:
- document parsing and chunking
- audio transcription and description
- video frame extraction and OCR
- image description and visual embeddings
- semantic retrieval with Qdrant
- answer generation with an LLM

---

## What this project does

The app provides a single interface where you can:
1. Upload one or more media files.
2. Extract text, transcripts, visual descriptions, and frame-level content.
3. Embed and store the content in Qdrant.
4. Ask natural language questions and receive grounded answers based on the uploaded materials.

It is designed for use cases such as:
- searching through PDFs, presentations, spreadsheets, and text files
- asking questions about uploaded images
- analyzing audio content and extracting transcripts
- exploring video content through frame descriptions and OCR

---

## Project structure

```text
.
├── app.py                     # Streamlit frontend and app workflow
├── requirements.txt           # Python dependencies
├── yolov8n.pt                 # YOLO object detection model weights
├── Embeddings/                # Text and image embedding logic
├── Generation/                # LLM answer generation
├── Ingestion/                 # Content extraction and preprocessing
├── Retrieval/                 # Qdrant client, indexing, and retrieval logic
├── Utils/                     # Upload helpers
└── qdrant_storage/            # Local Qdrant storage directory
```

### Main modules
- [app.py](app.py): UI, upload handling, indexing trigger, query submission, and answer display
- [Ingestion/ingestion.py](Ingestion/ingestion.py): extraction for documents, images, audio, and video
- [Embeddings/embeddings.py](Embeddings/embeddings.py): text embeddings with BGE and image embeddings with CLIP
- [Retrieval/indexing.py](Retrieval/indexing.py): vector indexing into Qdrant
- [Retrieval/retrieval.py](Retrieval/retrieval.py): similarity search and retrieval logic
- [Generation/generation.py](Generation/generation.py): answer generation from retrieved context

---

## Features

### Supported input types
- Documents: PDF, DOCX, PPTX, XLSX, XLS, CSV, TSV, TXT, MD, JSON
- Audio: MP3, WAV, M4A, FLAC, OGG
- Video: MP4, MOV, AVI, MKV, WEBM
- Images: JPG, JPEG, PNG, WEBP, GIF, BMP, TIFF, TIF

### Included capabilities
- OCR-style text extraction from images and video frames
- Image understanding with vision models
- Audio transcription and summarization-style analysis
- Video frame sampling and description
- Hybrid retrieval from text and image vector spaces
- Grounded answer generation using retrieved context only

---

## Tech stack

- Python 3.10+
- Streamlit for the web UI
- Qdrant for vector storage and retrieval
- Sentence Transformers for text embeddings
- CLIP for image embeddings
- YOLO for object detection in video frames
- Groq and Google Gemini for content understanding and answer generation
- PyPDF, python-docx, python-pptx, pandas, Pillow, ffmpeg, and other utilities for preprocessing

---

## Prerequisites

Before running the project, make sure you have:
- Python installed
- A running Qdrant instance
- API keys for the services used by the app
- Tesseract installed if OCR-based image extraction is important

### Qdrant
You can run Qdrant locally with Docker:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

If you use a remote Qdrant cloud cluster, set the connection URL accordingly.

### Tesseract (for OCR)
On macOS:

```bash
brew install tesseract
```

---

## Environment configuration

Create a `.env` file in the project root with the following variables:

```env
QDRANT_URL=http://localhost:6333
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
```

If you are using Qdrant Cloud, replace the URL with your cluster endpoint.

---

## Installation

1. Clone the repository and navigate to the project folder.
2. Create and activate a virtual environment (recommended).
3. Install the dependencies:

```bash
pip install -r requirements.txt
```

If you are using the workspace virtual environment already present in this project, you can use its Python binary directly.

---

## Running the app

Start the Streamlit application with:

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit in your browser.

---

## How the app works

### 1. Upload content
The Streamlit interface lets you upload a document, audio file, video file, or image.

### 2. Ingest and extract
The ingestion pipeline reads the uploaded content and extracts:
- text from documents
- transcripts from audio/video
- OCR and descriptions from images/video frames

### 3. Chunk and index
The extracted content is split into chunks and embedded using:
- BGE-based text embeddings for text/chunk retrieval
- CLIP-based image embeddings for visual similarity search

These vectors are stored in Qdrant in two collections:
- `rag_text` for text-based embeddings
- `rag_image` for visual embeddings

### 4. Retrieve and answer
When you ask a question:
- the app searches the indexed vectors for relevant content
- the retrieved context is passed to an LLM
- the model generates an answer grounded in the uploaded material

---

## Example workflow

1. Upload a PDF report.
2. Ask: “What are the key findings in this document?”
3. The app retrieves the matching sections and generates an answer.
4. Upload an image or video and ask questions about what appears in it.

---

## Notes and limitations

- The app depends on external services and models, so valid API keys and network access are required.
- Large files or long videos may take more time to process.
- Model quality depends on the quality of the uploaded media and the underlying LLM/vision services.
- OCR quality varies with image clarity and formatting.

---

## Future improvements

Possible next steps for this project include:
- adding a chat history experience
- supporting multi-file batch ingestion
- improving metadata filtering and document-level search
- adding a more polished admin/debug interface
- supporting local-only inference options for offline use

---

## License

This project does not currently include a license file. If you plan to reuse or redistribute it, add an appropriate license before sharing it publicly.
