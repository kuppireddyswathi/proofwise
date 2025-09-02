# sbert_plagiarism.py
import os
import re
import numpy as np
from sentence_transformers import SentenceTransformer, util

# Try to import faiss; if not available, we'll use sklearn fallback
try:
    import faiss
    HAS_FAISS = True
except Exception:
    HAS_FAISS = False

MODEL_NAME = "all-MiniLM-L6-v2"
_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model

# --- text splitting & chunking (no NLTK) ---
def split_paragraphs(text: str, min_len: int = 20):
    parts = re.split(r'\n{2,}|\r\n{2,}', text)
    parts = [p.strip() for p in parts if len(p.strip()) >= min_len]
    return parts

def chunk_text(text: str, max_chars: int = 600):
    if len(text) <= max_chars:
        return [text.strip()]
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(start + max_chars, L)
        snippet = text[start:end]
        last_dot = max(snippet.rfind('.'), snippet.rfind('?'), snippet.rfind('!'))
        if last_dot != -1 and end < L:
            end = start + last_dot + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    return chunks

def build_embeddings(text_chunks, model=None, batch_size=64):
    if model is None:
        model = get_model()
    embs = model.encode(text_chunks, convert_to_numpy=True, show_progress_bar=False, batch_size=batch_size)
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-10
    embs = embs / norms
    return embs.astype("float32")

# Build corpus index (optional). Returns dict with embeddings & meta; saved in memory only.
def build_corpus_index(corpus_folder="corpus", use_faiss: bool = True):
    files = []
    for ext in ("*.txt", "*.pdf", "*.docx"):
        pass
    # find files
    all_files = []
    for fname in os.listdir(corpus_folder) if os.path.exists(corpus_folder) else []:
        if fname.lower().endswith((".txt", ".pdf", ".docx")):
            all_files.append(os.path.join(corpus_folder, fname))

    corpus_chunks = []
    corpus_meta = []  # each entry: {"file": filename, "paragraph_idx": idx, "text": chunk_text}
    from text_extraction import extract_text
    for fpath in all_files:
        try:
            txt = extract_text(fpath)
        except Exception:
            continue
        paras = split_paragraphs(txt, min_len=20)
        for p_i, p in enumerate(paras):
            chunks = chunk_text(p, max_chars=600)
            for c in chunks:
                corpus_chunks.append(c)
                corpus_meta.append({"file": os.path.basename(fpath), "paragraph_idx": p_i, "text": c})

    if not corpus_chunks:
        return {"embeddings": None, "meta": [], "faiss": None}

    emb = build_embeddings(corpus_chunks)
    faiss_index = None
    if HAS_FAISS and use_faiss:
        d = emb.shape[1]
        idx = faiss.IndexFlatIP(d)
        idx.add(emb)
        faiss_index = idx

    return {"embeddings": emb, "meta": corpus_meta, "faiss": faiss_index}

# Main check function:
def check_document(text: str,
                   threshold: float = 0.72,
                   max_chunk_chars: int = 600,
                   corpus_index: dict = None,
                   top_k: int = 3,
                   use_faiss: bool = True):
    """
    Analyze `text` for intra-document duplicates and (optionally) similarity vs corpus_index.
    Returns dict with originality, list of matches etc.
    """
    original_text = text
    raw_paragraphs = split_paragraphs(text, min_len=20)
    if not raw_paragraphs:
        return {"report_text": "No sufficient text found.", "originality_score": 100.0, "matches": [], "clean_text": text}

    # build chunks and maps
    chunks = []
    chunk_to_para = []
    for p_idx, p in enumerate(raw_paragraphs):
        cks = chunk_text(p, max_chars=max_chunk_chars)
        for c in cks:
            chunks.append(c)
            chunk_to_para.append(p_idx)

    if len(chunks) < 2 and (not corpus_index or not corpus_index.get("embeddings")):
        return {"report_text": "Not enough content to compare.", "originality_score": 100.0, "matches": [], "clean_text": text}

    model = get_model()
    emb_chunks = build_embeddings(chunks, model=model)

    matches = []
    total_score = 0.0
    total_comparisons = 0

    # 1) intra-document checks (O(n^2) or use faiss to get neighbors)
    n = emb_chunks.shape[0]
    if HAS_FAISS and use_faiss:
        import faiss
        d = emb_chunks.shape[1]
        idx = faiss.IndexFlatIP(d)
        idx.add(emb_chunks)
        D, I = idx.search(emb_chunks, min(n, top_k+1))
        for i in range(n):
            for r in range(1, I.shape[1]):
                j = int(I[i, r])
                if j <= i:  # avoid duplicates and self
                    continue
                score = float(D[i, r])
                total_score += score
                total_comparisons += 1
                if score >= threshold:
                    matches.append({
                        "type": "intra",
                        "chunk_i": i, "chunk_j": j,
                        "paragraph_i": chunk_to_para[i], "paragraph_j": chunk_to_para[j],
                        "text_i": chunks[i], "text_j": chunks[j],
                        "similarity": round(score, 4)
                    })
    else:
        # sklearn cosine similarity fallback
        from sklearn.metrics.pairwise import cosine_similarity
        sim = cosine_similarity(emb_chunks)
        for i in range(n):
            for j in range(i+1, n):
                score = float(sim[i, j])
                total_score += score
                total_comparisons += 1
                if score >= threshold:
                    matches.append({
                        "type": "intra",
                        "chunk_i": i, "chunk_j": j,
                        "paragraph_i": chunk_to_para[i], "paragraph_j": chunk_to_para[j],
                        "text_i": chunks[i], "text_j": chunks[j],
                        "similarity": round(score, 4)
                    })

    # 2) optional: compare each chunk vs corpus_index if provided
    if corpus_index and corpus_index.get("embeddings") is not None:
        corpus_emb = corpus_index["embeddings"]
        corpus_meta = corpus_index["meta"]
        if HAS_FAISS and corpus_index.get("faiss") is not None and use_faiss:
            idx_c = corpus_index["faiss"]
            # search top_k neighbors in corpus for each chunk
            D, I = idx_c.search(emb_chunks, min(top_k, corpus_emb.shape[0]))
            for i in range(emb_chunks.shape[0]):
                for r in range(I.shape[1]):
                    j = int(I[i, r])
                    score = float(D[i, r])
                    total_score += score
                    total_comparisons += 1
                    if score >= threshold:
                        meta = corpus_meta[j]
                        matches.append({
                            "type": "corpus",
                            "chunk_i": i,
                            "corpus_idx": j,
                            "paragraph_i": chunk_to_para[i],
                            "corpus_file": meta.get("file"),
                            "corpus_text": meta.get("text"),
                            "text_i": chunks[i],
                            "similarity": round(score, 4)
                        })
        else:
            # sklearn fallback: compute sim matrix between chunks and corpus_emb
            from sklearn.metrics.pairwise import cosine_similarity
            sim_mat = cosine_similarity(emb_chunks, corpus_emb)
            for i in range(sim_mat.shape[0]):
                for j in range(sim_mat.shape[1]):
                    score = float(sim_mat[i, j])
                    total_score += score
                    total_comparisons += 1
                    if score >= threshold:
                        meta = corpus_meta[j]
                        matches.append({
                            "type": "corpus",
                            "chunk_i": i,
                            "corpus_idx": j,
                            "paragraph_i": chunk_to_para[i],
                            "corpus_file": meta.get("file"),
                            "corpus_text": meta.get("text"),
                            "text_i": chunks[i],
                            "similarity": round(score, 4)
                        })

    avg_similarity = (total_score / total_comparisons) if total_comparisons else 0.0
    originality = round(max(0.0, 100.0 - (avg_similarity * 100)), 2)

    return {
        "report_text": f"Originality Score: {originality}%",
        "originality_score": originality,
        "matches": matches,
        "statistics": {
            "num_paragraphs": len(raw_paragraphs),
            "num_chunks": n,
            "total_comparisons": total_comparisons,
            "avg_similarity": round(avg_similarity, 4),
            "used_faiss": bool(HAS_FAISS and use_faiss)
        },
        "clean_text": original_text
    }
