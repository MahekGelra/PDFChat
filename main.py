# main.py
# FastAPI backend — the bridge between the UI and the RAG pipeline

import os
import shutil
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from ingestor import ingest_pdf, vectorstore_exists, DB_PATH
from responder import get_answer, clear_history

app = FastAPI(title="PDFChat")

# CONCEPT: CORS Middleware
# Browsers block requests between different origins by default (security).
# Since our HTML frontend talks to this FastAPI server,
# we allow all origins so it works locally without errors.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (our index.html lives here)
app.mount("/static", StaticFiles(directory="static"), name="static")


# ── Routes ─────────────────────────────────────────────────────────────────

@app.get("/")
async def serve_ui():
    """Serve the chat interface."""
    return FileResponse("static/index.html")


@app.get("/status")
async def status():
    """
    Check if a PDF is already ingested.
    The frontend calls this on load — if True, it skips the upload screen.
    """
    return {"ready": vectorstore_exists()}


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """
    CONCEPT: File upload flow
    1. Browser sends PDF as multipart/form-data
    2. FastAPI receives it as an UploadFile object
    3. We write it to disk temporarily (LlamaParse needs a file path)
    4. Run ingestion → delete the temp file → return result
    """
    if not file.filename.lower().endswith(".pdf"):
        return {"success": False, "error": "Only PDF files are supported."}

    temp_path = f"temp_{file.filename}"
    try:
        # Write uploaded file to disk temporarily
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Clear previous conversation when new PDF is uploaded
        clear_history()

        # Run the full ingestion pipeline
        num_chunks = ingest_pdf(temp_path)
        return {"success": True, "chunks": num_chunks}

    except Exception as e:
        return {"success": False, "error": str(e)}

    finally:
        # Always delete temp file, even if ingestion fails
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/ask")
async def ask(question: str = Form(...)):
    """
    Receive a question, return an answer from the RAG pipeline.
    Form(...) means the question comes as form data, not JSON.
    """
    if not vectorstore_exists():
        return {"success": False, "answer": "Please upload a PDF first."}

    answer = get_answer(question)
    return {"success": True, "answer": answer}


@app.post("/reset")
async def reset():
    """
    Delete the vectorstore and clear history.
    Called when user wants to upload a new PDF.
    """
    clear_history()
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
    return {"success": True}