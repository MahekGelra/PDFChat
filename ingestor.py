# ingestor.py
# This file handles: PDF → parse → embed → store in FAISS
# Think of it as "teaching" the system about the PDF

import os
import time
import fitz  # PyMuPDF — reads PDF pages and extracts images
from google import genai
from google.genai import types
from llama_parse import LlamaParse
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

# ── Constants ──────────────────────────────────────────────────────────────
DB_PATH = "vectorstore/db_faiss"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── Gemini client (for vision) ─────────────────────────────────────────────
# We force vertexai=False so it uses the free Developer API, not Google Cloud
gemini_client = genai.Client(
    vertexai=False,
    api_key=os.getenv("GEMINI_API_KEY")
)


def describe_image(image_bytes: bytes) -> str:
    """
    CONCEPT: Multimodal AI
    Normal RAG can only read text. But PDFs have charts, diagrams, figures.
    We send each page image to Gemini Vision → it returns a text description.
    That description gets embedded just like regular text → now we can search it!
    """
    try:
        time.sleep(2)  # Rate limiting — free tier allows 15 req/min
        response = gemini_client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                """Analyze this image thoroughly:
                1. LAYOUT: What is at the center, top, bottom, left, right?
                2. If DIAGRAM/MODEL: List every labeled element and its position.
                3. If CHART/GRAPH: Extract all numbers, axis labels, trends.
                4. If TABLE: Summarize rows, columns, and key values.
                5. ARROWS/CONNECTIONS: What connects to what, in which direction?
                6. TEXT: List all visible text labels exactly as written.
                Be extremely specific. Do not skip any element."""
            ]
        )
        return response.text
    except Exception as e:
        print(f"  [Vision Error] {e}")
        return ""


def ingest_pdf(pdf_path: str) -> int:
    """
    Main ingestion function.
    Takes a PDF path → returns number of chunks stored.
    """
    print("\n=== PDFChat: Starting Ingestion ===")

    # ── STEP 1: Parse text + tables with LlamaParse ────────────────────────
    # CONCEPT: Why not just use PyMuPDF for text too?
    # PyMuPDF reads raw text — tables become garbled, formatting is lost.
    # LlamaParse returns clean Markdown — tables stay as | col | col | rows.
    # This matters when someone asks "what was revenue in 2024?" from a table.
    print("[1/4] Parsing text and tables with LlamaParse...")
    try:
        parser = LlamaParse(
            result_type="markdown",  # Returns tables as Markdown, not raw text
            api_key=os.getenv("LLAMA_CLOUD_API_KEY"),
            verbose=False
        )
        parsed_docs = parser.load_data(pdf_path)
        print(f"  → {len(parsed_docs)} pages parsed")
    except Exception as e:
        print(f"  [LlamaParse Error] {e}")
        parsed_docs = []

    # ── STEP 2: Extract images + describe them with Gemini ─────────────────
    print("[2/4] Extracting visuals and describing with Gemini Vision...")
    doc = fitz.open(pdf_path)
    page_visual_descriptions = {}  # { page_number: "description text" }

    for page_index in range(len(doc)):
        page = doc[page_index]
        page_num = page_index + 1

        # Check if this page has any images or vector drawings
        has_images = len(page.get_images(full=True)) > 0
        has_drawings = len(page.get_drawings()) > 0

        if has_images or has_drawings:
            print(f"  → Page {page_num} has visuals, sending to Gemini...")
            # Render the entire page as an image (2x zoom for clarity)
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_bytes = pix.tobytes("png")
            description = describe_image(img_bytes)
            if description:
                page_visual_descriptions[page_num] = description

    print(f"  → {len(page_visual_descriptions)} pages had visuals")

    # ── STEP 3: Combine text + visual descriptions per page ────────────────
    # CONCEPT: We merge everything into one document string.
    # The [VISUAL ANALYSIS] tag is important — the LLM is instructed to
    # prioritize these blocks when answering diagram/chart questions.
    print("[3/4] Combining text and visual content...")
    full_text = ""

    for page_index in range(len(doc)):
        page_num = page_index + 1

        # Get parsed text for this page (if available)
        text_content = ""
        if page_index < len(parsed_docs):
            text_content = parsed_docs[page_index].text

        # Get visual description for this page (if available)
        visual_content = ""
        if page_num in page_visual_descriptions:
            visual_content = (
                f"\n\n[VISUAL ANALYSIS OF PAGE {page_num}]\n"
                f"{page_visual_descriptions[page_num]}\n"
                f"[END VISUAL ANALYSIS]\n"
            )

        full_text += f"\n--- PAGE {page_num} ---\n{text_content}{visual_content}\n"

    # ── STEP 4: Chunk → Embed → Store in FAISS ────────────────────────────
    # CONCEPT: Why chunk at all?
    # LLMs have a context window limit. We can't pass the entire PDF.
    # We split into overlapping chunks so no information is cut off at boundaries.
    # chunk_overlap=200 means consecutive chunks share 200 chars — preserves context.
    print("[4/4] Chunking, embedding, and storing in FAISS...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,   # Each chunk = ~1200 characters
        chunk_overlap=200  # Consecutive chunks share 200 chars (prevents boundary loss)
    )
    chunks = splitter.split_text(full_text)

    # Wrap chunks as LangChain Document objects (needed for FAISS)
    documents = [
        Document(page_content=chunk, metadata={"source": pdf_path})
        for chunk in chunks
    ]

    # CONCEPT: Embeddings
    # Each chunk of text → a list of 384 numbers (a vector).
    # Similar meaning = similar numbers = close together in vector space.
    # This is how semantic search works — "revenue" finds "income" too.
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    # CONCEPT: FAISS (Facebook AI Similarity Search)
    # Stores all vectors locally. When user asks a question,
    # we embed the question → find the closest chunk vectors → retrieve those chunks.
    vector_db = FAISS.from_documents(documents, embeddings)
    vector_db.save_local(DB_PATH)

    print(f"\n=== Ingestion Complete: {len(chunks)} chunks stored ===\n")
    return len(chunks)


def load_vectorstore():
    """Load existing FAISS vectorstore from disk."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)


def vectorstore_exists() -> bool:
    return os.path.exists(DB_PATH)