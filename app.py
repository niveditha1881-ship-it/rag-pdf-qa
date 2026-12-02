import os
import fitz  # PyMuPDF
import faiss
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"  # change if Google renames/retires it
TOP_K = 4


@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


def extract_text(files):
    text = ""
    for f in files:
        doc = fitz.open(stream=f.read(), filetype="pdf")
        for page in doc:
            text += page.get_text() + "\n"
    return text


def build_index(text, embedder):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_text(text)
    emb = embedder.encode(chunks, normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1])  # cosine similarity (normalized vectors)
    index.add(emb)
    return index, chunks


def retrieve(question, index, chunks, embedder):
    q = embedder.encode([question], normalize_embeddings=True).astype("float32")
    _, ids = index.search(q, TOP_K)
    return [chunks[i] for i in ids[0] if i != -1]


def answer(question, context_chunks):
    context = "\n\n---\n\n".join(context_chunks)
    prompt = f"""You are a helpful assistant. Answer ONLY using the context below.
If the answer is not in the context, say "I couldn't find this in the document."
Reply in clear bullet points or a short paragraph.

Context:
{context}

Question: {question}
"""
    return client.models.generate_content(model=MODEL, contents=prompt).text


st.set_page_config(page_title="PDF Q&A (RAG)", page_icon="📄")
st.title("📄 Ask Your PDF")

embedder = load_embedder()

with st.sidebar:
    files = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)
    if st.button("Process") and files:
        with st.spinner("Reading and indexing..."):
            text = extract_text(files)
            if not text.strip():
                st.error("No text found (scanned PDF?).")
            else:
                st.session_state.index, st.session_state.chunks = build_index(text, embedder)
                st.session_state.messages = []
                st.success(f"Indexed {len(st.session_state.chunks)} chunks")

for m in st.session_state.get("messages", []):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if q := st.chat_input("Ask a question about your PDF"):
    if "index" not in st.session_state:
        st.warning("Upload and process a PDF first.")
    else:
        st.session_state.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                ctx = retrieve(q, st.session_state.index, st.session_state.chunks, embedder)
                a = answer(q, ctx)
            st.markdown(a)
            with st.expander("Retrieved context"):
                for c in ctx:
                    st.caption(c)
        st.session_state.messages.append({"role": "assistant", "content": a})
