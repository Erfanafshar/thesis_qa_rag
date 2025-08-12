import os
import json
from pathlib import Path
from typing import List
import numpy as np

# third party
import faiss
from dotenv import load_dotenv
import tiktoken
from PyPDF2 import PdfReader
from openai import OpenAI

# # optional GUI pickers for PyCharm runs
# try:
#     import tkinter as tk
#     from tkinter import filedialog, messagebox
#     TK_OK = True
# except Exception:
#     TK_OK = False

# ---------- CONFIG YOU CAN EDIT IN PYCHARM ----------
CONFIG = {
    "pdf_path": "E:\job\project\Thesis QA Rag\docs\Afshar_MASc_S2025.pdf",        # e.g. r"E:\path\to\thesis.pdf". Leave empty to choose via file picker.
    "outdir": "data_index",          # output folder will be created if missing
    "chunk_tokens": 800,
    "overlap_tokens": 120,
    "embed_model": "text-embedding-3-small",
    "batch_size": 64,
    "encoding_name": "cl100k_base",
}
# ----------------------------------------------------


def read_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n".join(pages)


def token_chunk(text: str, chunk_tokens: int, overlap_tokens: int, enc_name: str) -> List[str]:
    enc = tiktoken.get_encoding(enc_name)
    toks = enc.encode(text)
    chunks = []
    i = 0
    n = len(toks)
    while i < n:
        j = min(i + chunk_tokens, n)
        chunk = enc.decode(toks[i:j])
        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)
        if j == n:
            break
        i = max(0, j - overlap_tokens)
    return chunks


def embed_batches(client: OpenAI, chunks: List[str], model: str, batch_size: int) -> np.ndarray:
    vectors = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        resp = client.embeddings.create(model=model, input=batch)
        vectors.extend([d.embedding for d in resp.data])
    return np.array(vectors, dtype="float32")


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def save_index_and_meta(index: faiss.IndexFlatIP, outdir: Path, chunks: List[str], source_path: Path, embedding_model: str):
    outdir.mkdir(parents=True, exist_ok=True)
    index_path = outdir / "thesis_index.faiss"
    meta_path = outdir / "thesis_chunks.jsonl"
    info_path = outdir / "index_info.json"

    faiss.write_index(index, str(index_path))

    with meta_path.open("w", encoding="utf-8") as f:
        for i, c in enumerate(chunks):
            f.write(json.dumps({"id": i, "text": c}, ensure_ascii=False) + "\n")

    info = {
        "source_file": str(source_path),
        "num_chunks": len(chunks),
        "embedding_model": embedding_model,
        "similarity": "cosine via inner product on L2 normalized vectors",
        "index_file": str(index_path),
        "meta_file": str(meta_path),
    }
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")


# def pick_file_dialog(title: str, filetypes):
#     if not TK_OK:
#         return ""
#     root = tk.Tk()
#     root.withdraw()
#     path = filedialog.askopenfilename(title=title, filetypes=filetypes)
#     root.update()
#     root.destroy()
#     return path or ""


# def pick_dir_dialog(title: str):
#     if not TK_OK:
#         return ""
#     root = tk.Tk()
#     root.withdraw()
#     path = filedialog.askdirectory(title=title)
#     root.update()
#     root.destroy()
#     return path or ""


def main():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        msg = "Set OPENAI_API_KEY in your environment or .env"
        if TK_OK:
            try:
                messagebox.showerror("Missing key", msg)
            except Exception:
                pass
        print(msg)
        return

    pdf_path_str = CONFIG.get("pdf_path", "").strip()
    if not pdf_path_str:
        pdf_path_str = pick_file_dialog("Select thesis PDF", [("PDF files", "*.pdf")]) or ""
        if not pdf_path_str:
            print("No PDF selected")
            return

    pdf_path = Path(pdf_path_str)
    if not pdf_path.exists():
        print(f"File not found: {pdf_path}")
        return

    outdir = Path(CONFIG.get("outdir", "data_index"))
    # if not outdir.exists() and TK_OK:
    #     picked = pick_dir_dialog("Select output folder (Cancel to use default)")
    #     if picked:
    #         outdir = Path(picked)

    print("Reading PDF...")
    text = read_pdf_text(pdf_path)
    if not text.strip():
        print("Extracted text is empty. Check the PDF content.")
        return

    print("Chunking text...")
    chunks = token_chunk(
        text=text,
        chunk_tokens=CONFIG["chunk_tokens"],
        overlap_tokens=CONFIG["overlap_tokens"],
        enc_name=CONFIG["encoding_name"],
    )
    print(f"Chunks created: {len(chunks)}")

    print("Embedding chunks...")
    client = OpenAI()
    embeddings = embed_batches(
        client=client,
        chunks=chunks,
        model=CONFIG["embed_model"],
        batch_size=CONFIG["batch_size"],
    )
    print(f"Embeddings shape: {embeddings.shape}")

    print("Building FAISS index...")
    index = build_faiss_index(embeddings)

    print(f"Saving index and metadata to {outdir} ...")
    save_index_and_meta(
        index=index,
        outdir=outdir,
        chunks=chunks,
        source_path=pdf_path,
        embedding_model=CONFIG["embed_model"],
    )
    print("Done.")


if __name__ == "__main__":
    main()
