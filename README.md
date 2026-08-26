# RAG Chatbot

An AI-powered chatbot that answers questions from your own documents — PDFs or any website URL.

## How it works
1. Upload a PDF or paste a URL → text is extracted and chunked
2. Chunks are embedded into an in-memory vector store
3. When you ask a question, the most relevant chunks are retrieved
4. Claude answers using only those chunks as context

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set your API key
```bash
# Mac/Linux
export ANTHROPIC_API_KEY=your_key_here

# Windows
set ANTHROPIC_API_KEY=your_key_here
```

### 3. Run
```bash
python app.py
```

Open http://localhost:5001

## Project structure
```
rag-chatbot/
├── app.py              # Flask backend — ingestion, retrieval, chat
├── requirements.txt
├── README.md
└── templates/
    └── index.html      # Chat UI with sidebar
```
