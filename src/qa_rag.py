import os
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import faiss
from dotenv import load_dotenv
from openai import OpenAI

# ---------- CONFIG ----------
CONFIG = {
    "index_dir": "data_index",                    # folder with thesis_index.faiss and thesis_chunks.jsonl
    "embed_model": "text-embedding-3-small",
    "chat_model": "gpt-4o-mini",                  # cheap + good. Change if you want.
    "k": 4,                                       # top chunks to retrieve
    "max_context_chars": 8000,                    # trim joined context to avoid super long prompts
    "question": "",                               # set a question here to run once; leave "" for interactive loop
}
# ----------------------------


def load_chunks(meta_path: Path) -> List[str]:
    chunks = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            chunks.append(rec["text"])
    return chunks


def embed_texts(client: OpenAI, texts: List[str], model: str) -> np.ndarray:
    resp = client.embeddings.create(model=model, input=texts)
    vecs = np.array([d.embedding for d in resp.data], dtype="float32")
    return vecs


def retrieve(
    client: OpenAI,
    index: faiss.Index,
    chunks: List[str],
    question: str,
    embed_model: str,
    k: int,
) -> Tuple[List[int], List[float]]:
    q_vec = embed_texts(client, [question], embed_model)
    faiss.normalize_L2(q_vec)  # index was built on normalized vectors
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


def ask_gpt(client: OpenAI, model: str, question: str, context: str) -> str:
    prompt = (
        "Answer strictly from the context below. "
        "If the answer isn't clearly supported, say you don't know in one sentence.\n\n"
        "Write exactly one short paragraph: synthesize across the whole context; "
        "do not use bullet lists, numbered lists, or multiple paragraphs; "
        "do not walk through the context chunk-by-chunk. "
        "You may end the paragraph with a brief parenthetical citing chunk ids (e.g. [Chunk 3], [Chunk 7]) only if helpful.\n\n"
        "Then on a new line by itself, add exactly one line in this form (one brief sentence inside the parentheses, grounded in the same context): "
        "(Summary of findings: <one brief sentence>)\n\n"
        f"Question: {question}\n\nContext:\n{context}\n\n"
        "Answer:"
    )
    res = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return res.choices[0].message.content.strip()


def run_once(question: str):
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        print("Missing OPENAI_API_KEY. Put it in .env or your environment.")
        return

    idx_dir = Path(CONFIG["index_dir"])
    index_path = idx_dir / "thesis_index.faiss"
    meta_path = idx_dir / "thesis_chunks.jsonl"

    if not index_path.exists() or not meta_path.exists():
        print(f"Index files not found in {idx_dir}. Build the index first.")
        return

    print("Loading index and chunks...")
    index = faiss.read_index(str(index_path))
    chunks = load_chunks(meta_path)
    client = OpenAI()

    print("Retrieving...")
    ids, scores = retrieve(
        client=client,
        index=index,
        chunks=chunks,
        question=question,
        embed_model=CONFIG["embed_model"],
        k=CONFIG["k"],
    )

    print("\nTop matches:")
    for rank, (cid, sc) in enumerate(zip(ids, scores), start=1):
        preview = chunks[cid][:250].replace("\n", " ")
        print(f"[{rank}] id={cid} score={sc:.4f} :: {preview}...")

    context = make_context(ids, chunks, CONFIG["max_context_chars"])

    print("\nAsking GPT...")
    answer = ask_gpt(
        client=client,
        model=CONFIG["chat_model"],
        question=question,
        context=context,
    )
    print("\nAnswer:\n", answer)


def main():
    q = CONFIG["question"].strip()
    if q:
        run_once(q)
        return

    # Interactive loop in PyCharm Run console
    print("Thesis QA — type your question. Empty line to exit.")
    while True:
        q = input("\nQ> ").strip()
        if not q:
            break
        run_once(q)


if __name__ == "__main__":
    main()
