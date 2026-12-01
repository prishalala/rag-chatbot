import os
import json
import uuid
import anthropic
import pdfplumber
import requests
import numpy as np
from flask import Flask, request, jsonify, render_template, session
from bs4 import BeautifulSoup

app = Flask(__name__)
app.secret_key = os.urandom(24)

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# In-memory vector store: { session_id: [ {text, embedding, source} ] }
vector_store = {}


# ── Helpers ──────────────────────────────────────────────

def chunk_text(text, chunk_size=400, overlap=80):
    """Split text into overlapping chunks."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


# Local sentence-embedding model (downloads ~90 MB on first run, then cached).
# all-MiniLM-L6-v2 maps text to 384-dim vectors where similar meaning => nearby vectors.
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_embed_model = None


def get_embed_model():
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def get_embeddings(texts):
    """Embed a list of texts; returns an (n, d) array of unit-length vectors."""
    return get_embed_model().encode(
        texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True
    )


def embed_chunks(chunks, source):
    vectors = get_embeddings(chunks)
    return [{"text": c, "embedding": v, "source": source} for c, v in zip(chunks, vectors)]


def retrieve(query, store, top_k=4):
    """Return the top_k chunks most similar to the query (cosine similarity)."""
    q_emb = get_embeddings([query])[0]
    matrix = np.stack([doc["embedding"] for doc in store])
    # Vectors are normalized, so the dot product is the cosine similarity.
    scores = matrix @ q_emb
    top = np.argsort(scores)[::-1][:top_k]
    return [store[i] for i in top]


def extract_pdf_text(file_obj):
    text = ""
    with pdfplumber.open(file_obj) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
    return text.strip()


def scrape_url(url):
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=10)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return " ".join(soup.get_text(separator=" ").split())


def chat_with_context(messages, context_docs):
    context = "\n\n---\n\n".join(
        f"[Source: {d['source']}]\n{d['text']}" for d in context_docs
    )
    system = f"""You are a helpful assistant that answers questions based on the provided documents.
Use ONLY the context below to answer. If the answer isn't in the context, say so clearly.

CONTEXT:
{context}"""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1000,
        system=system,
        messages=messages,
    )
    return response.content[0].text


# ── Routes ───────────────────────────────────────────────

@app.route("/")
def index():
    if "sid" not in session:
        session["sid"] = str(uuid.uuid4())
    return render_template("index.html")


@app.route("/upload-pdf", methods=["POST"])
def upload_pdf():
    sid = session.get("sid", str(uuid.uuid4()))
    session["sid"] = sid

    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if not file.filename.endswith(".pdf"):
        return jsonify({"error": "Only PDF files supported"}), 400

    try:
        text = extract_pdf_text(file)
        if not text:
            return jsonify({"error": "Could not extract text — is it a scanned PDF?"}), 400

        chunks = chunk_text(text)
        docs = embed_chunks(chunks, source=file.filename)

        if sid not in vector_store:
            vector_store[sid] = []
        vector_store[sid].extend(docs)

        return jsonify({"message": f"✓ Indexed {file.filename} ({len(chunks)} chunks)", "chunks": len(chunks)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/scrape-url", methods=["POST"])
def scrape_url_route():
    sid = session.get("sid", str(uuid.uuid4()))
    session["sid"] = sid

    data = request.get_json()
    url = data.get("url", "").strip()
    if not url:
        return jsonify({"error": "No URL provided"}), 400

    try:
        text = scrape_url(url)
        if not text:
            return jsonify({"error": "Could not extract content from URL"}), 400

        chunks = chunk_text(text)
        docs = embed_chunks(chunks, source=url)

        if sid not in vector_store:
            vector_store[sid] = []
        vector_store[sid].extend(docs)

        return jsonify({"message": f"✓ Indexed {url} ({len(chunks)} chunks)", "chunks": len(chunks)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/chat", methods=["POST"])
def chat():
    sid = session.get("sid")
    data = request.get_json()
    messages = data.get("messages", [])

    if not messages:
        return jsonify({"error": "No messages provided"}), 400

    store = vector_store.get(sid, [])
    if not store:
        return jsonify({"error": "No documents indexed yet. Upload a PDF or scrape a URL first."}), 400

    query = messages[-1]["content"]
    context_docs = retrieve(query, store)

    try:
        reply = chat_with_context(messages, context_docs)
        sources = list({d["source"] for d in context_docs})
        return jsonify({"reply": reply, "sources": sources})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/clear", methods=["POST"])
def clear():
    sid = session.get("sid")
    if sid and sid in vector_store:
        del vector_store[sid]
    return jsonify({"message": "Knowledge base cleared"})


@app.route("/status")
def status():
    sid = session.get("sid")
    count = len(vector_store.get(sid, []))
    return jsonify({"chunks": count, "ready": count > 0})


if __name__ == "__main__":
    app.run(debug=True, port=5001)
