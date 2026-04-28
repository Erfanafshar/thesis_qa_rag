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

from ts_forecasting_web import fetch_recent_timeseries_forecasting_papers, format_papers_for_prompt

# -------- set these and forget --------
INDEX_DIR = r"E:\job\project\Thesis QA Rag\src\data_index"               # change to absolute path if needed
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
        "Answer strictly from the context below. "
        "If the answer isn't clearly supported, say you don't know in one sentence.\n\n"
        "First, write a concise one-sentence summary answering the question based on the context.\n"
        "Then, provide exactly four bullet points highlighting key details, evidence, or supporting facts from the context relevant to your answer.\n"
        "Do not add extra explanation, and do not mention chunks unless directly relevant.\n\n"
        f"Question: {question}\n\nContext:\n{context}\n\n"
        "Answer:"
    )
    res = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
    )
    return res.choices[0].message.content.strip()


def summarize_web_ts_forecasting(client: OpenAI, paper_context: str) -> str:
    """One paragraph from recent arXiv abstracts only (no thesis chunks)."""
    prompt = (
        "You are given metadata and abstracts from very recent arXiv preprints about "
        "time series forecasting and related methods.\n\n"
        "Write exactly one paragraph (no bullet lists, no numbered lists, no line breaks that "
        "start new paragraphs). Summarize current directions and notable themes you can infer "
        "from this material only. If the excerpts are too thin to say anything concrete, say so "
        "in one sentence. You may mention arXiv in passing; do not invent paper claims beyond the text.\n\n"
        f"Source material:\n{paper_context}\n\n"
        "One paragraph:"
    )
    res = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return res.choices[0].message.content.strip()


def apply_theme():
    st.markdown(
        """
        <style>
            .stApp {
                background: radial-gradient(circle at 70% -10%, #dce9ff 0%, #f3f6ff 32%, #f9f7fb 62%, #faf9fb 100%);
            }
            .block-container {
                padding-top: 2rem;
                max-width: 980px;
            }
            section[data-testid="stSidebar"] {
                background: #ffffff;
                border-right: 1px solid #e9e9f8;
            }
            section[data-testid="stSidebar"] .block-container {
                padding-top: 1.2rem;
            }
            .app-brand {
                display: flex;
                align-items: center;
                gap: 0.6rem;
                margin-bottom: 0.8rem;
            }
            .app-brand-logo {
                width: 34px;
                height: 34px;
                border-radius: 10px;
                background: linear-gradient(135deg, #635bff 0%, #4f8cff 100%);
                color: #fff;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 18px;
                font-weight: 700;
            }
            .app-brand-title {
                font-size: 1.6rem;
                font-weight: 700;
                line-height: 1.05;
                margin: 0;
                color: #171923;
            }
            .app-brand-sub {
                margin: 0.1rem 0 0;
                font-size: 0.86rem;
                color: #5f6786;
            }
            .side-label {
                margin: 1.1rem 0 0.45rem;
                font-size: 0.76rem;
                font-weight: 700;
                letter-spacing: 0.06em;
                color: #5560d4;
            }
            .tips-card {
                border: 1px solid #e8ebff;
                border-radius: 14px;
                background: #f8f9ff;
                padding: 0.8rem 0.85rem;
                margin-top: 1rem;
                color: #4c5573;
                font-size: 0.9rem;
            }
            .hero-title {
                font-size: 3rem;
                margin: 0;
                line-height: 1.08;
                color: #12162b;
                font-weight: 750;
            }
            .hero-subtitle {
                color: #566084;
                margin: 0.25rem 0 1.15rem 0;
                font-size: 1.03rem;
            }
            div[data-testid="stChatMessage"] {
                border-radius: 16px;
                border: 1px solid #ebedf9;
                background: #ffffff;
                box-shadow: 0 4px 24px rgba(82, 99, 194, 0.06);
                margin-bottom: 0.85rem;
            }
            div[data-testid="stChatMessage"] [data-testid="chatAvatarIcon-user"] {
                background: #6b61ff !important;
            }
            div[data-testid="stChatMessage"] [data-testid="chatAvatarIcon-assistant"] {
                background: #2f87ff !important;
            }
            .top-matches-wrap {
                border-top: 1px solid #eceffd;
                margin-top: 0.75rem;
                padding-top: 0.65rem;
            }
            .top-matches-label {
                font-size: 0.9rem;
                color: #4f577c;
                margin: 0 0 0.35rem 0;
                font-weight: 600;
            }
            .stChatInput {
                background: #ffffff;
                border-radius: 999px;
                border: 2px solid #7a74ff;
                box-shadow: 0 6px 24px rgba(90, 96, 255, 0.12);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="Thesis QA", page_icon="📘")
    apply_theme()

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
    if "web_ts_paragraph" not in st.session_state:
        st.session_state.web_ts_paragraph = None

    with st.sidebar:
        st.markdown(
            """
            <div class="app-brand">
                <div class="app-brand-logo">📘</div>
                <div>
                    <p class="app-brand-title">Thesis QA</p>
                    <p class="app-brand-sub">Your research assistant</p>
                </div>
            </div>
            <p class="side-label">EXTERNAL CONTEXT</p>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🌐  Web info", use_container_width=True, help="Recent time-series forecasting notes from arXiv (one paragraph)"):
            try:
                with st.spinner("Fetching recent arXiv entries…"):
                    papers = fetch_recent_timeseries_forecasting_papers(max_results=8)
                if not papers:
                    st.session_state.web_ts_paragraph = "No arXiv results returned; try again later."
                else:
                    blob = format_papers_for_prompt(papers)
                    with st.spinner("Summarizing into one paragraph…"):
                        client = OpenAI()
                        st.session_state.web_ts_paragraph = summarize_web_ts_forecasting(client, blob)
            except Exception as e:
                st.session_state.web_ts_paragraph = f"Could not load web info: {e}"
        if st.session_state.web_ts_paragraph and st.button("Clear web info", use_container_width=True):
            st.session_state.web_ts_paragraph = None
            st.rerun()
        st.markdown(
            '<div class="tips-card"><strong>Tips</strong><br/>Ask anything related to your thesis. I\'ll find answers from your documents.</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<h1 class="hero-title">Thesis QA</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">Ask questions about your thesis and get precise answers based on your research documents.</p>',
        unsafe_allow_html=True,
    )
    if st.session_state.web_ts_paragraph:
        st.subheader("Recent advances (arXiv — one paragraph)")
        st.info(st.session_state.web_ts_paragraph)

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

                st.markdown('<div class="top-matches-wrap"><p class="top-matches-label">Top matches</p></div>', unsafe_allow_html=True)
                with st.expander("Top matches", expanded=False):
                    for rank, (cid, sc) in enumerate(zip(ids, scores), start=1):
                        preview = chunks[cid][:500].replace("\n", " ")
                        st.write(f"{rank}. id {cid} score {sc:.4f}")
                        st.caption(preview + " ...")

        st.session_state.messages.append(("assistant", answer))


if __name__ == "__main__":
    main()
