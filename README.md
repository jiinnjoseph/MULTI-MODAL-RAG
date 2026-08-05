# Multimodal RAG Assistant

This project is a Streamlit-based multimodal Retrieval-Augmented Generation (RAG) application. It lets you upload documents, images, audio, and video, extract meaningful content from them, index that content into Qdrant, and then ask questions about the uploaded materials in natural language.

The app combines:
- document parsing and chunking
- audio transcription and description
- video frame extraction and analysis
- image description and visual embeddings
- semantic retrieval with Qdrant
- grounded answer generation with an LLM

---

## What this project does

The application provides a single workflow for working with mixed media:

1. Upload one or more supported files.
2. Extract content such as text, transcripts, OCR, image descriptions, and video frame summaries.
3. Convert that content into embeddings and store it in Qdrant.
4. Ask questions and receive answers grounded in the uploaded context.

Typical use cases include:
- searching through PDF, DOCX, PPTX, spreadsheet, and text documents
- asking questions about uploaded images
- analyzing audio recordings and extracting transcripts
- exploring video files through sampled frames and descriptions

---

## Supported input types

### Documents
- PDF
- DOCX
- PPTX
- XLSX
- XLS
- CSV
- TSV
- TXT
- MD
- JSON

### Audio
- MP3
- WAV
- M4A

### Video
- MP4
- MKV
- MOV
- AVI
- WEBM

### Images
- JPG
- JPEG
- PNG
- WEBP
- GIF
- BMP
- TIFF
- TIF

---

## Project structure

```text
.
├── app.py                     # Streamlit UI and main application flow
├── requirements.txt           # Python dependencies
├── packages.txt               # OS-level packages needed by the pipeline
├── yolov8n.pt                 # YOLO model weights used for video/image analysis
├── Embeddings/                # Text and image embedding logic
├── Generation/                # LLM answer generation
├── Ingestion/                 # File parsing, extraction, transcription, and chunking
├── Retrieval/                 # Qdrant client, indexing, and retrieval logic
├── Utils/                     # Upload helpers and secret handling
├── qdrant_storage/            # Local Qdrant storage directory
└── env/                       # Example local Python environment
```

### Main modules
- [app.py](app.py): UI, upload handling, indexing trigger, query submission, and answer display
- [Ingestion/ingestion.py](Ingestion/ingestion.py): extraction logic for documents, images, audio, and video
- [Embeddings/embeddings.py](Embeddings/embeddings.py): BGE text embeddings and CLIP image embeddings
- [Retrieval/indexing.py](Retrieval/indexing.py): indexing chunks and image vectors into Qdrant
- [Retrieval/retrieval.py](Retrieval/retrieval.py): similarity search and retrieval logic
- [Generation/generation.py](Generation/generation.py): grounded answer generation from retrieved context

---

## How the pipeline works

The app follows a complete RAG workflow:

### 1. Upload and classify
The Streamlit interface accepts one or more files. Each upload is classified by type: document, image, audio, or video.

### 2. Ingest and extract content
Depending on the file type, the ingestion pipeline performs different extraction steps:
- Documents are parsed with tools such as PyPDF, python-docx, python-pptx, and pandas.
- Images are described with a vision-capable model and can also be OCR-processed.
- Audio is transcribed using Whisper.
- Video is sampled into frames and those frames are analyzed for descriptions and OCR-like content.

### 3. Chunk and embed
The extracted content is split into manageable chunks and converted into vector embeddings.
- Text content uses BGE-based embeddings.
- Image and video frame content uses CLIP-based embeddings.

### 4. Index into Qdrant
The embeddings are stored in Qdrant in two collections:
- rag_text for text and semantic chunk retrieval
- rag_image for visual embeddings used for image/video matching

### 5. Retrieve and answer
When you submit a question:
- the system retrieves relevant chunks and/or images from Qdrant
- the retrieved context is passed to the LLM
- the model generates a grounded answer based only on the uploaded content

---

## Requirements

### Software
- Python 3.10+
- Docker (recommended for local Qdrant)
- Streamlit
- ffmpeg
- Tesseract OCR

### External services
You will need API access for the following services:
- Groq
- Google Gemini

### System packages
The repository includes [packages.txt](packages.txt) for Linux environments. On macOS, the equivalent install steps are usually:

```bash
brew install ffmpeg tesseract
```

---

## Environment setup

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd MULTI-MODAL
```

### 2. Create and activate a virtual environment
You can use the workspace environment already included in [env](env), or create your own:

```bash
source env/bin/activate
```

If you prefer to create a fresh environment instead:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
Create a file named .env in the project root with the following values:

```env
QDRANT_URL=http://localhost:6333
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
```

If you are using Streamlit Cloud or another hosted environment, you can store the same values in the platform secrets manager instead of a local .env file.

### 5. Start Qdrant
A local Qdrant instance is required for indexing and retrieval.

With Docker:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

If you are using Qdrant Cloud, replace the URL in your environment variables with the remote endpoint.

---

## Running the app

Start the application with:

```bash
streamlit run app.py
```

Then open the local Streamlit URL that appears in the terminal.

---

## Usage workflow

1. Launch the app.
2. Upload one or more supported files.
3. Wait for the indexing step to complete.
4. Enter a question in the prompt area.
5. Review the generated answer, which is based on the retrieved content from your uploaded files.

Example flow:
- Upload a PDF report and ask, “What are the key findings?”
- Upload an image and ask, “What objects or text are visible?”
- Upload audio and ask for a summary or transcript-based explanation

---

## Important implementation notes

- The app uses two vector collections in Qdrant: one for text retrieval and one for visual retrieval.
- The indexing step creates a document-level identifier so uploads can be tracked and queried together.
- The answer generator is grounded and should only rely on retrieved context, not invented facts.
- Large files, long videos, and large batches of uploads may take longer to process.

---

## Troubleshooting

### Qdrant connection errors
If the app cannot reach Qdrant:
- confirm that Qdrant is running
- verify that QDRANT_URL points to the correct address
- check that port 6333 is open if you are using the local Docker container

### Missing API keys
If answers do not generate:
- confirm that GEMINI_API_KEY and GROQ_API_KEY are available
- check your local .env file or your cloud secrets configuration

### OCR and vision issues
If image or video extraction seems poor:
- ensure Tesseract is installed
- ensure ffmpeg is installed and available in your PATH
- use clearer source files when possible

### Dependency problems
If the app fails on startup:
- recreate the virtual environment
- reinstall dependencies with pip install -r requirements.txt
- verify that Python and pip are using the intended environment

---

## Notes and limitations

- The quality of results depends on the quality of the uploaded content and the underlying models.
- OCR quality can vary for blurry, low-resolution, or heavily formatted images.
- Long videos and large documents may take more time to process.
- The app relies on external APIs and therefore requires network access and valid credentials.

---

## License

No license file is currently included in the repository. If you plan to reuse or redistribute this project, add an appropriate license before sharing it publicly.