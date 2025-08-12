# app.py
# Minimal Streamlit QA – auto loads index on start. No settings in UI.

import os
import json
from pathlib import Path
from typing import List

import numpy as np
import streamlit as st
import faiss
from dotenv import load_dotenv
from openai import OpenAI

# -------- set these and forget --------
INDEX_DIR = "E:\job\project\Thesis QA Rag\src\data_index"                # change to absolute path if needed
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 4
MAX_CONTEXT_CHARS = 8000
TEMPERATURE = 0.2

# -------------------------------------


def load_chunks(meta_path: Path) -> List[str]:
    items = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            items.append(rec["text"])
    return items


@st.cache_resource(show_spinner=False)
def load_index_and_chunks(index_dir: str):
    idx_dir = Path(index_dir)
    index_path = idx_dir / "thesis_index.faiss"
    meta_path = idx_dir / "thesis_chunks.jsonl"
    if not index_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Index files not found in {idx_dir}. "
            f"Expected thesis_index.faiss and thesis_chunks.jsonl"
        )
    index = faiss.read_index(str(index_path))
    chunks = load_chunks(meta_path)
    return index, chunks


def embed_texts(client: OpenAI, texts: List[str], model: str) -> np.ndarray:
    resp = client.embeddings.create(model=model, input=texts)
    arr = np.array([d.embedding for d in resp.data], dtype="float32")
    return arr


def retrieve(client: OpenAI, index: faiss.Index, question: str, k: int):
    q_vec = embed_texts(client, [question], EMBED_MODEL)
    faiss.normalize_L2(q_vec)
    scores, ids = index.search(q_vec, k)
    return ids[0].tolist(), scores[0].tolist()


def make_context(chunk_ids: List[int], chunks: List[str], max_chars: int) -> str:
    parts = []
    total = 0
    for i in chunk_ids:
        piece = f"[Chunk {i}]\n{chunks[i].strip()}\n"
        if total + len(piece) > max_chars:
            break
        parts.append(piece)
        total += len(piece)
    return "\n---\n".join(parts)


def ask_gpt(client: OpenAI, question: str, context: str) -> str:
    prompt = (
        "Answer strictly from the context. "
        "If the answer is not clearly supported, say you do not know.\n\n"
        f"Question: {question}\n\nContext:\n{context}\n\n"
        "Answer concisely and cite chunk ids like [Chunk 12] when relevant."
    )
    res = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
    )
    return res.choices[0].message.content.strip()


def main():
    st.set_page_config(page_title="Thesis QA", page_icon="📘")
    st.title("Thesis QA")

    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        st.error("Set OPENAI_API_KEY in your environment or .env")
        st.stop()

    # auto load at startup
    try:
        index, chunks = load_index_and_chunks(INDEX_DIR)
    except Exception as e:
        st.error(str(e))
        st.stop()

    # st.caption(f"Index loaded from {Path(INDEX_DIR).resolve()} with {len(chunks)} chunks")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # render history
    for role, content in st.session_state.messages:
        with st.chat_message(role):
            st.markdown(content)

    q = st.chat_input("Ask a question about the thesis")
    if q:
        st.session_state.messages.append(("user", q))
        with st.chat_message("user"):
            st.markdown(q)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                client = OpenAI()
                ids, scores = retrieve(client, index, q, TOP_K)
                context = make_context(ids, chunks, MAX_CONTEXT_CHARS)
                answer = ask_gpt(client, q, context)
                st.markdown(answer)

                with st.expander("Top matches"):
                    for rank, (cid, sc) in enumerate(zip(ids, scores), start=1):
                        preview = chunks[cid][:500].replace("\n", " ")
                        st.write(f"{rank}. id {cid} score {sc:.4f}")
                        st.caption(preview + " ...")

        st.session_state.messages.append(("assistant", answer))


if __name__ == "__main__":
    main()
