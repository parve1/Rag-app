# 🧠 Local RAG Assistant

A **100% offline PDF Question-Answering application** built using **Streamlit, LangChain, ChromaDB, Hugging Face Embeddings, and Ollama**.

The application allows users to upload one or multiple PDF documents, process them into searchable vector embeddings, and ask questions about their documents using a locally running Large Language Model (LLM).

---

## 🚀 Project Overview

**Local RAG Assistant** is a Retrieval-Augmented Generation (RAG) application.

Instead of sending documents or questions to an online AI service, this project performs the entire process locally:

```text
PDF Documents
      ↓
PDF Loading
      ↓
Text Extraction
      ↓
Text Chunking
      ↓
Hugging Face Embeddings
      ↓
ChromaDB Vector Database
      ↓
Similarity Search
      ↓
Relevant Context
      ↓
Ollama LLM
      ↓
Generated Answer
```

This makes the application useful when **privacy, security, and offline processing** are important.

---

## ✨ Features

* 📄 Upload multiple PDF documents
* 🔍 Extract text from PDF files
* ✂️ Split documents into smaller chunks
* 🧠 Generate embeddings using Hugging Face
* 🗄️ Store embeddings in ChromaDB
* 🔎 Perform similarity-based document retrieval
* 🤖 Ask questions using local Ollama models
* 💬 Interactive Streamlit chat interface
* 📚 Display source documents used for answers
* 🧹 Clear chat history
* 🔐 No external API required
* 🌐 Works completely offline after models/dependencies are installed

---

## 🛠️ Technologies Used

| Technology                            | Purpose                             |
| ------------------------------------- | ----------------------------------- |
| **Python**                            | Main programming language           |
| **Streamlit**                         | Web application interface           |
| **LangChain**                         | RAG application framework           |
| **PyPDFLoader**                       | PDF text extraction                 |
| **RecursiveCharacterTextSplitter**    | Text chunking                       |
| **Hugging Face Embeddings**           | Convert text into numerical vectors |
| **ChromaDB**                          | Vector database                     |
| **Ollama**                            | Run LLMs locally                    |
| **Llama 3 / Mistral / Phi-3 / Gemma** | Local language models               |

---

## 📁 Project Structure

```text
local-rag-assistant/
│
├── app.py
├── requirements.txt
├── README.md
│
└── chroma_db/
    └── Vector database files
```

> `chroma_db/` is generated automatically when PDFs are processed.

---

## ⚙️ How the Project Works

### 1. Upload PDFs

The user uploads one or more PDF documents through the Streamlit interface.

```python
uploaded = st.file_uploader(
    "PDFs",
    type=["pdf"],
    accept_multiple_files=True
)
```

---

### 2. Extract Text

The application uses `PyPDFLoader` to read the uploaded PDFs.

```python
pages = PyPDFLoader(path).load()
```

Each PDF page becomes a LangChain document containing the extracted text and metadata.

---

### 3. Split Text into Chunks

Large documents are divided into smaller pieces using:

```python
RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=60
)
```

The project uses:

* **Chunk size:** 500 characters
* **Chunk overlap:** 60 characters

The overlap helps preserve context between neighboring chunks.

---

### 4. Generate Embeddings

The project uses the Hugging Face model:

```text
all-MiniLM-L6-v2
```

The embedding model converts text into numerical vectors.

For example:

```text
"Machine learning is a branch of AI"
             ↓
      Embedding Vector
             ↓
[0.12, -0.31, 0.45, ...]
```

Texts with similar meanings produce vectors that are closer together.

---

### 5. Store Data in ChromaDB

The document chunks and their embeddings are stored in a local ChromaDB vector database.

```python
vs = Chroma.from_documents(
    all_chunks,
    load_embeddings(),
    persist_directory="./chroma_db"
)
```

This allows the application to search the documents based on semantic similarity.

---

### 6. User Asks a Question

For example:

```text
What is machine learning?
```

The question is sent to the ChromaDB retriever.

```python
retriever = vs.as_retriever(
    search_kwargs={"k": 4}
)

docs = retriever.invoke(query)
```

The system retrieves the **top 4 relevant document chunks**.

---

### 7. Build Context

The retrieved documents are combined into a context:

```python
context = "\n\n".join(
    [d.page_content for d in docs]
)
```

This context is then provided to the LLM.

---

### 8. Generate the Answer

The application uses Ollama to run a local LLM.

```python
llm = OllamaLLM(
    model=model,
    temperature=0.1
)
```

The prompt instructs the model:

```text
Use only the context below to answer.

If the answer is not found, say:
"I couldn't find that in the documents."
```

This helps reduce hallucinations by restricting the model to the retrieved document context.

---

# 🧩 RAG Architecture

The project follows a basic RAG architecture:

```text
                ┌───────────────┐
                │  Upload PDFs  │
                └───────┬───────┘
                        ↓
                ┌───────────────┐
                │ Extract Text  │
                └───────┬───────┘
                        ↓
                ┌───────────────┐
                │ Text Chunking │
                └───────┬───────┘
                        ↓
                ┌───────────────┐
                │  Embeddings   │
                └───────┬───────┘
                        ↓
                ┌───────────────┐
                │   ChromaDB    │
                └───────┬───────┘
                        │
             User Question
                        ↓
                ┌───────────────┐
                │ Vector Search │
                └───────┬───────┘
                        ↓
                ┌───────────────┐
                │ Relevant Docs │
                └───────┬───────┘
                        ↓
                ┌───────────────┐
                │ Ollama LLM    │
                └───────┬───────┘
                        ↓
                ┌───────────────┐
                │ Final Answer  │
                └───────────────┘
```

---

# 💻 Installation

## 1. Clone the Repository

```bash
git clone <your-github-repository-url>
cd local-rag-assistant
```

---

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install Dependencies

Create a `requirements.txt` file:

```text
streamlit
langchain
langchain-community
langchain-core
langchain-ollama
chromadb
sentence-transformers
pypdf
```

Then run:

```bash
pip install -r requirements.txt
```

---

# 🤖 Install Ollama

Install Ollama on your computer and download at least one supported model.

For example:

```bash
ollama pull llama3
```

Other models supported by the application include:

```text
llama3
mistral
phi3
gemma
llama3.2
```

You can download another model with:

```bash
ollama pull mistral
```

---

# ▶️ Running the Application

Start Ollama:

```bash
ollama serve
```

Open another terminal and run:

```bash
streamlit run app.py
```

Streamlit will provide a local URL such as:

```text
http://localhost:8501
```

Open it in your browser.

---

# 📖 How to Use

### Step 1

Upload one or more PDF documents.

### Step 2

Select your preferred Ollama model.

### Step 3

Click:

```text
⚡ Process PDFs
```

The application will:

```text
Read PDFs
   ↓
Split text
   ↓
Create embeddings
   ↓
Store vectors in ChromaDB
```

### Step 4

Ask a question about your documents.

For example:

```text
What is the main objective of this document?
```

or:

```text
What are the key findings?
```

or:

```text
Explain the methodology used in the research.
```

### Step 5

The system retrieves relevant content and generates an answer using the local LLM.

The application also displays the PDF files used as sources.

---

# 🔐 Privacy

One of the major advantages of this project is that it is designed for **local/offline processing**.

The workflow is:

```text
Your PDF
   ↓
Your Computer
   ↓
Local Embedding Model
   ↓
Local ChromaDB
   ↓
Local Ollama Model
   ↓
Answer
```

Your documents do not need to be uploaded to an external AI API.

> Note: initial installation/model downloads require internet access. After the required packages and models are available locally, the RAG workflow can run offline.

---

# 🎯 Example Use Cases

This project can be used for:

### 📚 Students

Upload:

* Lecture notes
* Textbooks
* Research papers
* Study material

Then ask questions about them.

### 🏢 Businesses

Upload:

* Company policies
* Reports
* SOP documents
* Internal documentation

Then query the information conversationally.

### ⚖️ Legal Documents

Upload:

* Contracts
* Agreements
* Legal documents

Then ask questions about clauses and document contents.

### 👨‍💻 Developers

Upload:

* API documentation
* Technical documentation
* Project specifications

Then use the assistant to find information quickly.

---

# ⚠️ Current Limitations

The current version has some limitations:

* Only PDF documents are supported.
* Scanned/image-only PDFs may not work without OCR.
* The vector database is recreated when PDFs are processed.
* Chat history is maintained only during the current Streamlit session.
* Retrieval is based on the top 4 chunks.
* Answer quality depends on the selected Ollama model.
* Large document collections may require additional optimization.
* The application does not currently provide page-number citations.

---

# 🚀 Future Improvements

Possible improvements include:

* 🔹 Add OCR support for scanned PDFs
* 🔹 Add DOCX, TXT and CSV support
* 🔹 Add page-number citations
* 🔹 Add conversation memory
* 🔹 Add hybrid search
* 🔹 Add reranking
* 🔹 Add document deletion
* 🔹 Support persistent multi-user databases
* 🔹 Add authentication
* 🔹 Add streaming LLM responses
* 🔹 Add metadata filtering
* 🔹 Add source-document previews
* 🔹 Improve hallucination detection
* 🔹 Deploy using Docker

---

# 📊 Project Skills Demonstrated

This project demonstrates practical knowledge of:

```text
Python
│
├── Streamlit
├── LangChain
├── RAG
├── LLMs
├── Ollama
├── Vector Databases
├── ChromaDB
├── Embeddings
├── Semantic Search
├── Prompt Engineering
├── PDF Processing
└── Retrieval Systems
```

---

# 🧠 Key Concepts

### RAG

**Retrieval-Augmented Generation** combines information retrieval with a Large Language Model.

Instead of asking the LLM to answer only from its trained knowledge, the system first retrieves relevant information from the user's documents.

### Embeddings

Embeddings convert text into numerical vectors so that semantically similar content can be identified.

### Vector Database

ChromaDB stores these vectors and allows the application to perform similarity searches.

### LLM

Ollama runs the selected language model locally and generates the final response using the retrieved context.

---

# 👨‍💻 Author

**Ahmed Parvez Khan**

Data Science | Machine Learning | NLP | Generative AI

---

# ⭐ If You Like This Project

If this project helped you understand **RAG, LangChain, Vector Databases, and Local LLMs**, consider giving the repository a ⭐.

---

## 📌 One-Line Project Description

> **A privacy-focused, fully local RAG application that allows users to upload PDFs and ask questions using ChromaDB, Hugging Face embeddings, LangChain, and Ollama-powered LLMs.**
