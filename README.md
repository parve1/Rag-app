# Local RAG Assistant

## About the Project

I built this project to create a simple **PDF-based AI assistant** that can answer questions from uploaded documents.

The main idea behind this project is **RAG (Retrieval-Augmented Generation)**. Instead of asking an AI model to answer everything from its own knowledge, the application first searches the uploaded PDFs for relevant information and then gives that information to the AI model to generate the answer.

The whole application runs locally using **Ollama**, so there is no need to use an online LLM API.

---

## What This Project Does

The application allows users to:

* Upload one or multiple PDF files
* Process the documents
* Convert the document text into smaller chunks
* Create embeddings for those chunks
* Store the embeddings in ChromaDB
* Ask questions about the uploaded PDFs
* Get answers from a local LLM
* See which PDF files were used to generate the answer
* Clear the chat and start again

---

## Technologies I Used

* **Python** – Main programming language
* **Streamlit** – Used to create the web interface
* **LangChain** – Used to build the RAG pipeline
* **PyPDFLoader** – Used to read PDF files
* **RecursiveCharacterTextSplitter** – Used to split the PDF text into chunks
* **Hugging Face Embeddings** – Used to convert text into embeddings
* **ChromaDB** – Used as the vector database
* **Ollama** – Used to run the LLM locally

---

## How the Project Works

The basic flow of the project is:

```text
Upload PDF
    ↓
Extract text from PDF
    ↓
Split text into chunks
    ↓
Create embeddings
    ↓
Store embeddings in ChromaDB
    ↓
User asks a question
    ↓
Search for relevant chunks
    ↓
Send relevant information to Ollama
    ↓
Generate the final answer
```

---

## RAG Process

### 1. Upload PDF

The user uploads one or more PDF files through the Streamlit application.

I used `st.file_uploader()` to allow multiple PDF files to be uploaded.

### 2. Read the PDF

I used `PyPDFLoader` from LangChain to extract the text from each PDF.

```python
pages = PyPDFLoader(path).load()
```

I also store the PDF filename in the document metadata so that I can show the source later.

### 3. Split the Text

Large PDF documents are not sent directly to the LLM.

I split the text into smaller chunks using:

```python
RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=60
)
```

This makes it easier to search the documents and retrieve only the relevant information.

### 4. Create Embeddings

For embeddings, I used:

```text
all-MiniLM-L6-v2
```

The embedding model converts each text chunk into a numerical vector.

These vectors are then stored in ChromaDB.

### 5. Store in ChromaDB

I used ChromaDB as the vector database.

```python
vs = Chroma.from_documents(
    all_chunks,
    load_embeddings(),
    persist_directory="./chroma_db"
)
```

ChromaDB helps the application find text that is semantically related to the user's question.

### 6. Ask a Question

After processing the PDFs, the user can ask questions such as:

```text
What is the main topic of this document?
```

or:

```text
What are the key findings?
```

or:

```text
Explain the methodology mentioned in the PDF.
```

### 7. Retrieve Relevant Information

When the user asks a question, the application searches ChromaDB and retrieves the top 4 relevant chunks.

```python
retriever = vs.as_retriever(
    search_kwargs={"k": 4}
)

docs = retriever.invoke(query)
```

### 8. Generate the Answer

The retrieved text is added to a prompt and sent to the selected Ollama model.

The prompt tells the model to use only the provided document context.

If the information is not available, the model is instructed to respond:

```text
I couldn't find that in the documents.
```

This helps reduce unnecessary answers and hallucinations.

---

## Local LLM Models

The application provides a model selection option.

Currently, I have added:

```text
llama3
mistral
phi3
gemma
llama3.2
```

These models run through **Ollama** on the local machine.

---

## User Interface

The Streamlit interface has two main sections.

### Left Side

The left panel contains:

* PDF upload
* Model selection
* Process PDFs button
* List of indexed files
* Clear Chat button

### Right Side

The right panel contains:

* Chat history
* User questions
* AI answers
* Source PDF names
* Question input box

---

## Project Structure

```text
Local-RAG/
│
├── app.py
├── requirements.txt
├── README.md
│
└── chroma_db/
```

`app.py` contains the complete Streamlit application.

The `chroma_db` folder is created when the PDFs are processed.

---

## Installation

First, create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Then install the required packages:

```bash
pip install -r requirements.txt
```

---

## Install Ollama

You also need Ollama installed on your system.

After installing Ollama, download a model. For example:

```bash
ollama pull llama3
```

You can also use other models such as:

```bash
ollama pull mistral
ollama pull phi3
ollama pull gemma
```

---

## Running the Project

First start Ollama:

```bash
ollama serve
```

Then open another terminal and run:

```bash
streamlit run app.py
```

The Streamlit application will open in the browser.

---

## Example

Suppose I upload a PDF about **Machine Learning**.

I can ask:

```text
What is supervised learning?
```

The application searches the PDF, finds the relevant sections, and sends those sections to the local LLM.

The model then generates an answer based on the retrieved content.

The application also shows the PDF used as the source.

---

## Why I Built This Project

I built this project to get practical experience with **Generative AI and RAG systems**.

While working on it, I learned how different components work together:

* How to extract information from documents
* How text chunking works
* How embeddings are created
* How vector databases work
* How semantic search retrieves information
* How an LLM can use retrieved context
* How to build an AI application using Streamlit
* How to run an LLM locally using Ollama

This project helped me understand the complete flow of a basic RAG application rather than only using an existing chatbot.

---

## Limitations

There are a few limitations in the current version:

* It currently works with PDF files.
* Scanned PDFs may need OCR.
* The vector database is recreated when new PDFs are processed.
* The application currently retrieves only 4 chunks for each question.
* Answer quality depends on the Ollama model being used.
* There is no authentication or multi-user support yet.

---

## Future Improvements

I would like to improve this project by adding:

* Support for DOCX and TXT files
* OCR for scanned PDFs
* Page number citations
* Better source references
* Chat memory
* Better document management
* Hybrid search
* Reranking
* Streaming responses
* User authentication
* Docker deployment

---

## What I Learned

The main thing I learned from this project is how a **RAG pipeline works from beginning to end**.

```text
Documents
   ↓
Chunking
   ↓
Embeddings
   ↓
Vector Database
   ↓
Similarity Search
   ↓
Relevant Context
   ↓
LLM
   ↓
Answer
```

This project gave me hands-on experience with **Python, LangChain, Streamlit, embeddings, vector databases, RAG, prompt engineering, and local LLMs**.

---

## Author

**Ahmed Parvez Khan**

Data Science | Machine Learning | NLP | Generative AI
