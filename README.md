# 🤖 Functional RAG Chatbot Backend & Streamlit App

This directory houses the functional python backend and user interface for the Retrieval-Augmented Generation (RAG) chatbot. It enables you to upload real files (PDF, DOCX, TXT), process them into a local vector store, and ask strict context-grounded questions.

---

## 🛠️ Tech Stack & Key Files

- **Streamlit** for the interactive dashboard and file upload interfaces.
- **ChromaDB** as the local vector store for document indexing and fast retrieval.
- **Sentence-Transformers (`all-MiniLM-L6-v2`)** for local text embedding generation.
- **Google Generative AI SDK (`gemini-2.5-flash`)** for generating responses strictly constrained to the retrieved context.

### Key Components:
- [**`app.py`**](file:///c:/Users/ADMIN/RAG/rag_chatbot/app.py): The main Streamlit entry point. Manages session state, UI sidebar file uploads, and rendering chat bubbles.
- [**`ingest.py`**](file:///c:/Users/ADMIN/RAG/rag_chatbot/ingest.py): Handles text loading, chunking, generating embeddings, and storing them in ChromaDB.
- [**`rag_pipeline.py`**](file:///c:/Users/ADMIN/RAG/rag_chatbot/rag_pipeline.py): Orchestrates context retrieval from ChromaDB, compiles the grounding prompt template, and calls the Gemini API.
- [**`utils/`**](file:///c:/Users/ADMIN/RAG/rag_chatbot/utils): Core helper scripts for reading document formats (`loader.py`), chunking text blocks (`chunker.py`), and generating embeddings (`embedder.py`).

---

## 🚀 Running the Chatbot locally

### 1. Configure the Virtual Environment
Navigate to this directory:
```bash
cd rag_chatbot
```

Activate the environment (or create it first if necessary):
* **Windows (PowerShell)**:
  ```powershell
  .\venv\Scripts\Activate.ps1
  # OR
  .\rag_env\Scripts\Activate.ps1
  ```
* **macOS/Linux**:
  ```bash
  source venv/bin/activate
  ```

### 2. Install Python Dependencies
Install all package requirements listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 3. Setup Environment Variables
Create a local `.env` file using the template:
```bash
copy .env.example .env
```
Open the newly created `.env` file and insert your Google Gemini API Key:
```env
GEMINI_API_KEY=AIzaSyD5zwrLtuWZpWplT5IMACTHR8RK3rXciy4  # Replace with your actual key
```
> [!IMPORTANT]
> You must obtain a valid API key from [Google AI Studio](https://aistudio.google.com/) for the chatbot to generate answers.

### 4. Launch the Application
Run the Streamlit application:
```bash
streamlit run app.py
```
This starts the local web server and opens the app in your default browser at `http://localhost:8501`.

---

## 🔍 How RAG Grounding Works

1. **Ingestion**: When you upload a document and click **Process Documents**, the text is extracted, chunked into blocks of 600 characters with 100 characters overlap, embedded into 384-dimensional vectors, and indexed in ChromaDB.
2. **Retrieval**: When you ask a question, the embedder translates your query into a vector. ChromaDB performs a cosine similarity search to retrieve the top 5 most relevant document chunks.
3. **Generation**: The retrieved chunks are injected into a strict prompt template that forces the Gemini model to answer *only* using the context provided. If the information isn't present, it returns exactly: `"I do not have information in the uploaded documents."`
