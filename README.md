# Citizen Service Chatbot for Smart Governance (RAG)

An AI-powered citizen service chatbot built with FastAPI/Flask principles, optimized for Smart Governance. This project uses a Retrieval-Augmented Generation (RAG) architecture to provide factual, up-to-date, and traceable answers to citizen queries based on verified public sector knowledge bases.

![Chatbot UI Overview](https://via.placeholder.com/800x400.png?text=Citizen+Service+Chatbot+UI)

## 🚀 Key Features

*   **Offline / Local RAG Pipeline:** Fully open-source model stack capable of running locally without external API dependencies.
*   **Vector Search & Knowledge Base:** Uses **ChromaDB** to index and retrieve relevant civic or governance documents with high speed.
*   **Semantic Embeddings:** Powered by `sentence-transformers/all-MiniLM-L6-v2` for dense vector creation of document chunks.
*   **Generative Answering:** Uses Google's `flan-t5-base` model to construct concise formatting and reliable factual responses aligned precisely with the retrieved documents.
*   **Modern Responsive Chat UI:**
    *   Glassmorphism design, Neumorphic accents, and fluid transitions.
    *   Real-time model-loading status indicator and typing animations.
    *   Collapsible **"Sources Retrieved"** panels displaying exact citations and distances.
*   **Asynchronous Initialization:** Models warm up in a background thread upon server start, enabling the web app to launch instantly and safely queue early queries via status polling.

---

## 🏗️ Architecture Stack

1.  **Frontend**: HTML5, CSS3 (Custom Variables, Animations), Vanilla JS (Fetch API with asynchronous UI state handling).
2.  **Backend Framework**: Flask wrapper tailored to serve API endpoints (`/api/chat`, `/api/status`, `/health`).
3.  **Data Ingestion**: Custom pipeline translating SQuAD-v2 JSON structure into embedded text chunks.
4.  **Vector Store**: ChromaDB (Persistent local mode).
5.  **Language Models** (via HuggingFace `transformers` & PyTorch):
    *   *Embedder*: `all-MiniLM-L6-v2`
    *   *Generator*: `google/flan-t5-base`

---

## 📂 Project Structure

```text
chatbot gen ai/
│
├── app.py                # Main Flask application and API route definitions
├── rag_chatbot.py        # Core RAG engine handling document retrieval and generation
├── build_kb.py           # Script to parse datasets and compile the ChromaDB vector index
├── config.py             # Global constants, paths, and system prompts
├── requirements.txt      # Python dependencies
│
├── chroma_db/            # (Generated) Local vector database persistence directory
├── train-v2.0.json       # Example ingestion dataset (SQuAD training format)
└── dev-v2.0.json         # Example ingestion dataset (SQuAD development format)
```

---

## ⚙️ Prerequisites & Setup

Ensure you have Python 3.10+ installed and a capable development environment.

### 1. Install Dependencies

It is highly recommended to use a virtual environment:

```bash
# Create and activate virtual environment (Windows)
python -m venv .venv
.\.venv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

### 2. Build the Knowledge Base

Before running the chatbot, you must parse the datasets (e.g., scheme details, policy PDFs, FAQs in JSON form) into the local vector store.

```bash
python build_kb.py --reset
```
*Note: The `--reset` flag deletes the existing collection before creating a new one. This process will read `train-v2.0.json` and `dev-v2.0.json` and build the semantic index via SentenceTransformers. It may take some time depending on your hardware.*

### 3. Start the Web Application

Run the application server:

```bash
python app.py
```

*   The Flask server will start immediately at `http://127.0.0.1:7860`.
*   A background thread will securely load the HuggingFace models into memory. The web UI will show a **"Loading models..."** status until completion.

---

## 💻 Usage

1.  Open your browser and navigate to `http://127.0.0.1:7860`.
2.  Wait for the status indicator on the top-right to change to a green **"Ready"**.
3.  Type an inquiry in the composer—for example, asking about eligibility criteria for a specific scheme in the knowledge base.
4.  The bot will generate an answer. Click **"X sources retrieved"** under the bot's reply to inspect exactly which documents informed the answer.

---

## 🛠️ Configuration & Tuning

You can adjust hyperparameters directly in `config.py`:

*   **`EMBEDDING_MODEL_NAME`**: Change the local embedder (default: `sentence-transformers/all-MiniLM-L6-v2`).
*   **`GENERATION_MODEL_NAME`**: Switch to a more capable generator like `google/flan-t5-large` or Mistral (if hardware permits).
*   **`TOP_K`**: Number of documents retrieved per query (default: `5`).
*   **`MAX_CONTEXT_CHARS`**: Max tokens/characters fed into the generator to avoid truncation limits.
*   **`SYSTEM_PROMPT`**: The core instructions steering the AI's behavior, tone, and scope.

---

## 🚀 Moving toward Production Deployments

For a full-scale e-Governance deployment:
1.  **Corpus Expansion**: Replace the sample SQuAD datasets with verified regional datasets (e.g., taxation, housing schemas, traffic rules).
2.  **Scalability**: Migrate from the built-in Flask server to a production WSGI/ASGI server acting alongside Gunicorn or Uvicorn.
3.  **Authentication**: Secure the API endpoints to prevent abuse.
4.  **Multi-lingual Support**: Use cross-lingual embedders (like `paraphrase-multilingual-MiniLM-L12-v2`) and a multilingual LLM to support queries in a diverse range of regional languages.
