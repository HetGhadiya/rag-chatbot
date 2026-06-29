# 📄 PDF RAG Chatbot

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot built with LangChain, FAISS, Google Gemini, and Streamlit. Upload any PDF and ask questions about its content using AI.

---

## 🏗️ Architecture

```
PDF
 ↓
Text Extraction    → PyPDFLoader
 ↓
Chunking           → RecursiveCharacterTextSplitter
 ↓
Embeddings         → Google embedding-001
 ↓
Vector Database    → FAISS (stored locally)
 ↓
User Question
 ↓
Similarity Search  → Top-K relevant chunks
 ↓
LLM Prompt         → Context + Question
 ↓
Answer             → Gemini 2.5 Flash
```

---

## 📁 Project Structure

```
rag-chatbot/
│
├── app.py               # Streamlit UI — main entry point
├── requirements.txt     # Python dependencies
├── .env.example         # Template for environment variables
├── .gitignore
│
├── data/                # Place your PDFs here
│   └── sample.pdf
│
├── src/
│   ├── __init__.py
│   ├── loader.py        # PDF loading (PyPDFLoader)
│   ├── chunking.py      # Text splitting
│   ├── embeddings.py    # Google embedding model
│   └── retrieval.py     # FAISS vector store + similarity search
│
└── vectorstore/         # Auto-created: FAISS index files
```

---

## 🚀 Setup & Run

### 1. Clone / Download the project

```bash
cd rag-chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your Google API Key

Get a free key at → https://aistudio.google.com/app/apikey

```bash
cp .env.example .env
# Open .env and paste your key
```

Or just enter the key directly in the Streamlit sidebar — no `.env` needed!

### 5. Run the app

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## 🎯 How to Use

1. Enter your Google API key in the sidebar (or set it in `.env`)
2. Upload any PDF file
3. Adjust chunk size, overlap, and top-K if needed
4. Click **Process PDF**
5. Ask questions in the chat box!

---

## 🔑 Interview Q&A

| Question | Answer |
|---|---|
| What problem does RAG solve? | LLMs don't know private documents. RAG retrieves relevant chunks from external sources before generating an answer. |
| Why PyPDFLoader? | Extracts text per page and wraps it in LangChain Document objects. |
| Why chunk documents? | LLMs have token limits. Chunking enables precise semantic retrieval. |
| Why chunk_overlap? | Prevents losing context at chunk boundaries. |
| Why embeddings? | Convert text to vectors so semantic similarity can be computed. |
| Why FAISS? | Fast, local, serverless similarity search over dense vectors. |
| What does k=3 mean? | Retrieve the top 3 most relevant chunks. |
| Why temperature=0? | Makes LLM responses deterministic and factual (less creative/random). |

---

## 🛠️ Tech Stack

| Component | Library |
|---|---|
| PDF Loading | `langchain-community` (PyPDFLoader) |
| Text Splitting | `langchain` (RecursiveCharacterTextSplitter) |
| Embeddings | `langchain-google-genai` (embedding-001) |
| Vector Store | `faiss-cpu` |
| LLM | `langchain-google-genai` (Gemini 2.5 Flash) |
| UI | `streamlit` |
| Config | `python-dotenv` |

---

## 🔧 Configuration

| Parameter | Default | Description |
|---|---|---|
| `chunk_size` | 1000 | Characters per chunk |
| `chunk_overlap` | 200 | Shared chars between chunks |
| `top_k` | 3 | Chunks retrieved per query |
| `temperature` | 0 | LLM creativity (0 = factual) |

---

## 📦 Requirements

- Python 3.9+
- Google API Key (free at aistudio.google.com)
