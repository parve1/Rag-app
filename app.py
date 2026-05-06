import streamlit as st
import os
import tempfile
import shutil

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

# ── Page Config ───────────────────────────────────────
st.set_page_config(page_title="Local RAG", page_icon="🧠", layout="wide")

# ── CSS Styling ───────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
.stApp { background: #0a0d13; color: #d0d0d0; }
.title { font-family:'IBM Plex Mono',monospace; font-size:2rem; color:#00ff88; font-weight:600; }
.sub   { font-family:'IBM Plex Mono',monospace; font-size:0.8rem; color:#444; }
.chat-user { background:#141a28; border-left:3px solid #00ff88; padding:12px 16px; border-radius:4px; margin:8px 0; }
.chat-bot  { background:#0f1320; border-left:3px solid #3399ff; padding:12px 16px; border-radius:4px; margin:8px 0; line-height:1.75; }
.src-tag   { background:#1a2035; border:1px solid #2a3560; color:#6699cc;
             font-family:'IBM Plex Mono',monospace; font-size:0.7rem;
             padding:2px 8px; border-radius:3px; margin:4px 3px 0 0; display:inline-block; }
div[data-testid="stFileUploader"] { background:#0f1320; border:1.5px dashed #1e2a44; border-radius:8px; padding:8px; }
.stButton>button { background:#00ff88 !important; color:#000 !important;
                   font-family:'IBM Plex Mono',monospace !important;
                   font-weight:600 !important; border:none !important; border-radius:4px !important; }
.stButton>button:hover { background:#00cc66 !important; }
</style>
""", unsafe_allow_html=True)

# ── Session State ─────────────────────────────────────
for key, val in [("history", []), ("vs", None), ("files", [])]:
    if key not in st.session_state:
        st.session_state[key] = val

# ── Functions ─────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def process_pdfs(files):
    all_chunks, names = [], []
    for f in files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(f.read())
            path = tmp.name
        pages = PyPDFLoader(path).load()
        os.unlink(path)
        for p in pages:
            p.metadata["source"] = f.name
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=60)
        all_chunks.extend(splitter.split_documents(pages))
        names.append(f.name)

    if os.path.exists("./chroma_db"):
        shutil.rmtree("./chroma_db")

    vs = Chroma.from_documents(all_chunks, load_embeddings(), persist_directory="./chroma_db")
    return vs, names, len(all_chunks)

# ✅ No RetrievalQA — uses manual retrieval instead
def ask_question(vs, model, query):
    llm = OllamaLLM(model=model, temperature=0.1)

    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template="""Use only the context below to answer.
If the answer is not found, say "I couldn't find that in the documents."

Context:
{context}

Question: {question}

Answer:"""
    )

    retriever = vs.as_retriever(search_kwargs={"k": 4})
    docs = retriever.invoke(query)
    context = "\n\n".join([d.page_content for d in docs])
    final_prompt = prompt_template.format(context=context, question=query)
    answer = llm.invoke(final_prompt)

    return answer, docs

# ── Layout ────────────────────────────────────────────
st.markdown('<p class="title">🧠 Local RAG Assistant</p>', unsafe_allow_html=True)
st.markdown('<p class="sub">// Ollama · ChromaDB · LangChain · 100% offline</p>', unsafe_allow_html=True)
st.divider()

left, right = st.columns([1, 2.4])

# ── Left Panel ────────────────────────────────────────
with left:
    st.markdown("### 📂 Upload PDFs")
    uploaded = st.file_uploader("PDFs", type=["pdf"],
                                accept_multiple_files=True,
                                label_visibility="collapsed")

    model = st.selectbox("🤖 Choose Model",
                         ["llama3", "mistral", "phi3", "gemma", "llama3.2"])

    if st.button("⚡ Process PDFs", use_container_width=True):
        if not uploaded:
            st.warning("Upload at least one PDF first.")
        else:
            with st.spinner("📄 Reading & chunking PDFs..."):
                vs, names, n = process_pdfs(uploaded)
            st.session_state.vs      = vs
            st.session_state.files   = names
            st.session_state.history = []
            st.success(f"✅ {len(names)} file(s) · {n} chunks indexed!")

    if st.session_state.files:
        st.markdown("**Indexed files:**")
        for fn in st.session_state.files:
            st.markdown(f'<span class="src-tag">📄 {fn}</span>', unsafe_allow_html=True)

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.history = []
        st.rerun()

    st.markdown("""
    <div style='color:#333;font-size:.72rem;font-family:IBM Plex Mono,monospace;margin-top:16px'>
    SETUP<br>
    • Terminal 1 → ollama serve<br>
    • Terminal 2 → streamlit run app.py<br>
    • Runs 100% offline
    </div>""", unsafe_allow_html=True)

# ── Right Panel ───────────────────────────────────────
with right:
    st.markdown("### 💬 Ask Questions")

    chat_box = st.container(height=460)
    with chat_box:
        if not st.session_state.history:
            st.markdown("""
            <div style='color:#2a3040;text-align:center;padding:80px 0;
            font-family:IBM Plex Mono,monospace;font-size:.85rem'>
            Upload PDFs → Click Process → Ask anything
            </div>""", unsafe_allow_html=True)

        for msg in st.session_state.history:
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-user">🧑 {msg["content"]}</div>',
                            unsafe_allow_html=True)
            else:
                srcs = "".join(f'<span class="src-tag">📄 {s}</span>'
                               for s in set(msg.get("sources", [])))
                st.markdown(
                    f'<div class="chat-bot">🤖 {msg["content"]}'
                    f'{"<br>" + srcs if srcs else ""}</div>',
                    unsafe_allow_html=True)

    with st.form("chat_form", clear_on_submit=True):
        c1, c2 = st.columns([5, 1])
        with c1:
            q = st.text_input("q", placeholder="Ask something about your PDFs…",
                              label_visibility="collapsed")
        with c2:
            go = st.form_submit_button("Send")

    if go and q:
        if not st.session_state.vs:
            st.warning("⚠️ Process your PDFs first!")
        else:
            st.session_state.history.append({"role": "user", "content": q})
            with st.spinner("🔍 Thinking…"):
                try:
                    ans, source_docs = ask_question(st.session_state.vs, model, q)
                    srcs = [d.metadata.get("source", "?") for d in source_docs]
                except Exception as e:
                    ans  = f"❌ Error: {e}\n\nMake sure ollama serve is running!"
                    srcs = []

            st.session_state.history.append(
                {"role": "assistant", "content": ans, "sources": srcs})
            st.rerun()