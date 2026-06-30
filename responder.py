# responder.py
# This file handles: user question → retrieve chunks → LLM answer

import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

DB_PATH = "vectorstore/db_faiss"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

conversation_history = []


def hybrid_retrieve(query: str, vector_db, k: int = 8) -> list:
    """
    CONCEPT: Manual Hybrid Search (no EnsembleRetriever needed)
    We run FAISS and BM25 separately, merge results,
    and deduplicate by content so we don't pass the same chunk twice to the LLM.
    """
    # FAISS — semantic search
    faiss_docs = vector_db.similarity_search(query, k=k)

    # BM25 — keyword search
    all_docs = list(vector_db.docstore._dict.values())
    bm25 = BM25Retriever.from_documents(all_docs)
    bm25.k = k
    bm25_docs = bm25.invoke(query)

    # Merge and deduplicate by content
    seen = set()
    merged = []
    for doc in faiss_docs + bm25_docs:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            merged.append(doc)

    return merged


def get_answer(query: str) -> str:
    """
    Main QA function — retrieve relevant chunks then ask the LLM.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    try:
        vector_db = FAISS.load_local(
            DB_PATH, embeddings, allow_dangerous_deserialization=True
        )
    except Exception:
        return "Please upload a PDF first."

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.1,
        api_key=os.getenv("GROQ_API_KEY")
    )

    # Format last 4 exchanges as history
    recent_history = conversation_history[-4:]
    history_str = "\n".join(
        f"{msg['role']}: {msg['content']}" for msg in recent_history
    )

    # Retrieve chunks using our manual hybrid search
    retrieved_docs = hybrid_retrieve(query, vector_db)

    # Build context string from retrieved chunks
    context = "\n\n---\n\n".join(doc.page_content for doc in retrieved_docs)

    # Build prompt manually (no chain needed)
    prompt = f"""You are PDFChat — an expert document analyst.
Answer questions strictly based on the provided document context.

CONVERSATION HISTORY:
{history_str}

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{query}

RULES:
1. Answer ONLY from the context above. Never use outside knowledge.
2. If the answer is not in the context, say: "I couldn't find that in the document."
3. For DIAGRAM or FIGURE questions: look for [VISUAL ANALYSIS OF PAGE X] sections — these are authoritative.
4. For EXACT NUMBERS: quote them precisely as written.
5. For TABLE questions: read column headers carefully.
6. Keep answers clear and well structured.

ANSWER:"""

    # Call LLM directly — simpler than using chains
    response = llm.invoke(prompt)
    answer = response.content

    # Save to history
    conversation_history.append({"role": "User", "content": query})
    conversation_history.append({"role": "AI", "content": answer})

    return answer


def clear_history():
    global conversation_history
    conversation_history = []