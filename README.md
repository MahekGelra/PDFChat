# PDFChat

A RAG-powered chatbot that reads PDFs — including text, tables, and charts/diagrams and answers questions about them.

## How it works
1. Upload a PDF
2. **LlamaParse** extracts text + tables as clean Markdown
3. **PyMuPDF** extracts page images → **Gemini Vision** describes charts/diagrams
4. Everything is chunked and embedded (**sentence-transformers**) into **FAISS**
5. Questions are answered using hybrid search (FAISS + BM25) + **Groq (Llama 3.3)**

## Tech Stack
- Backend: FastAPI
- LLM: Groq (llama-3.3-70b-versatile)
- Vision: Gemini 2.0 Flash
- Parsing: LlamaParse + PyMuPDF
- Vector DB: FAISS + BM25 (manual hybrid retrieval)
- Embeddings: sentence-transformers (all-MiniLM-L6-v2)
- Frontend: Vanilla HTML/CSS/JS

## How to run

```bash
cd ~/Desktop/Projects/PDFChat
source venv/bin/activate
pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Then open in browser:
http://127.0.0.1:8000

## API Keys needed (in .env, no spaces around =)
```env
GROQ_API_KEY=your_key
GEMINI_API_KEY=your_key
LLAMA_CLOUD_API_KEY=your_key
```

Get free keys from:
- Groq: https://console.groq.com
- Gemini: https://aistudio.google.com
- LlamaCloud: https://cloud.llamaindex.ai

Note: free API keys can expire or get revoked after long inactivity — regenerate if you get auth errors.

## Common gotchas
- Don't use VS Code "Go Live" — it serves on port 5500 and breaks API calls. Always run via uvicorn and open 127.0.0.1:8000.
- If uvicorn throws import errors after moving the folder, use `python -m uvicorn main:app --reload` instead of bare `uvicorn`.
- If venv breaks after moving the project folder, delete and recreate it:
```bash
  rm -rf venv
  python3 -m venv venv
  source venv/bin/activate
  pip install -r requirements.txt
```