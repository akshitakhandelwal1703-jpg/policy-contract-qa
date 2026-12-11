"""
Core RAG pipeline: parse PDF -> chunk -> embed (local) -> index -> retrieve -> grounded answer.
Every answer carries page number + quoted source passage, or "Not found in document".
"""
import os, re, json, pickle, hashlib
import numpy as np
from pypdf import PdfReader

INDEX_DIR = os.path.join(os.path.dirname(__file__), "index")
os.makedirs(INDEX_DIR, exist_ok=True)

# ~500 tokens ≈ 380 English words (1 token ≈ 0.75 words); overlap ≈ 15%
CHUNK_WORDS = 380
OVERLAP_WORDS = 60
TOP_K = 4
NOT_FOUND = "Not found in document"


# ---------------------------------------------------------------- 1. PARSE
def parse_pdf(path):
    """Return [(page_number, text)] (1-based page numbers)."""
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        raw = (page.extract_text() or "").strip()
        # headings/short lines without end punctuation -> add a full stop so sentence splitting works
        lines = [l.strip() for l in raw.splitlines() if l.strip()]
        lines = [l if re.search(r"[.!?:;,]$", l) or len(l.split()) > 12 else l + "." for l in lines]
        text = re.sub(r"[ \t]+", " ", " ".join(lines))
        if text:
            pages.append((i, text))
    return pages


# ---------------------------------------------------------------- 2. CHUNK
def chunk_pages(pages, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Sliding word window with overlap, applied per page so every chunk maps to exactly one
    page number (needed for precise citations). Short pages become a single chunk."""
    chunks, step = [], size - overlap
    for page, text in pages:
        words = text.split()
        i = 0
        while i < len(words):
            chunks.append({"id": len(chunks), "text": " ".join(words[i:i + size]),
                           "page": page, "page_end": page})
            if i + size >= len(words):
                break
            i += step
    return chunks


# ---------------------------------------------------------------- 3. EMBED
def _stem_tokens(text):
    out = []
    for w in re.findall(r"[a-z0-9$]+", text.lower()):
        for suf in ("ing", "ed", "es", "s"):
            if len(w) > 4 and w.endswith(suf):
                w = w[: -len(suf)]; break
        out.append(w)
    return out


class Embedder:
    """Local embeddings. MiniLM (sentence-transformers) if available, else TF-IDF."""

    def __init__(self, backend=None, vectorizer=None):
        self.backend = backend
        self.vectorizer = vectorizer
        self.model = None
        if backend is None:
            if os.environ.get("FORCE_TFIDF") != "1":
                try:
                    from sentence_transformers import SentenceTransformer
                    self.model = SentenceTransformer("all-MiniLM-L6-v2")
                    self.backend = "minilm"
                except Exception:
                    pass
            if self.backend is None:
                self.backend = "tfidf"
        elif backend == "minilm":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("all-MiniLM-L6-v2")

    @property
    def threshold(self):
        # min cosine similarity of the best chunk to even attempt an answer
        return 0.55 if self.backend == "minilm" else 0.12

    def fit(self, texts):
        if self.backend == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(tokenizer=_stem_tokens, token_pattern=None, ngram_range=(1, 1),
                                              sublinear_tf=True).fit(texts)

    def encode(self, texts):
        if self.backend == "minilm":
            return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype="float32")
        m = self.vectorizer.transform(texts).toarray().astype("float32")
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(n == 0, 1, n)


# ---------------------------------------------------------------- 4. INDEX
class Index:
    def __init__(self, name, chunks, matrix, embedder):
        self.name, self.chunks, self.matrix, self.embedder = name, chunks, matrix, embedder

    @staticmethod
    def path(name):
        return os.path.join(INDEX_DIR, hashlib.md5(name.encode()).hexdigest() + ".pkl")

    def save(self):
        with open(self.path(self.name), "wb") as f:
            pickle.dump({"name": self.name, "chunks": self.chunks, "matrix": self.matrix,
                         "backend": self.embedder.backend,
                         "vectorizer": self.embedder.vectorizer}, f)

    @classmethod
    def load(cls, name):
        with open(cls.path(name), "rb") as f:
            d = pickle.load(f)
        return cls(d["name"], d["chunks"], d["matrix"], Embedder(d["backend"], d["vectorizer"]))


def build_index(pdf_path, name=None):
    name = name or os.path.basename(pdf_path)
    pages = parse_pdf(pdf_path)
    if not pages:
        raise ValueError("No extractable text found (scanned PDF?). Try an OCR'd PDF.")
    chunks = chunk_pages(pages)
    emb = Embedder()
    emb.fit([c["text"] for c in chunks])
    idx = Index(name, chunks, emb.encode([c["text"] for c in chunks]), emb)
    idx.save()
    return idx


# ---------------------------------------------------------------- 5. RETRIEVE
GENERIC = {"acme", "corp", "employee", "employees", "document", "policy", "handbook", "company", "work",
           "minimum", "maximum", "length", "long", "number", "amount", "take", "place", "give", "get"}


def lexical_coverage(question, text):
    """Share of the question's content words (stemmed, no stop-words) found in the passage."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP
    q = {t for t in _stem_tokens(" ".join(w for w in re.findall(r"[A-Za-z0-9$]+", question)
                                          if w.lower() not in STOP and w.lower() not in GENERIC))}
    if not q:
        return 1.0
    return len(q & set(_stem_tokens(text))) / len(q)


def retrieve(idx, question, k=TOP_K):
    q = idx.embedder.encode([question])[0]
    scores = idx.matrix @ q
    order = np.argsort(-scores)[:k]
    return [(idx.chunks[i], float(scores[i])) for i in order]


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if len(s.strip()) > 30]


def best_quote(idx, question, chunk, n=1):
    """Pick the n sentences of a chunk most similar to the question (kept in original order)."""
    sents = split_sentences(chunk["text"])
    if not sents:
        return chunk["text"][:300]
    sc = idx.embedder.encode(sents) @ idx.embedder.encode([question])[0]
    top = sorted(np.argsort(-sc)[:n])
    return " ".join(sents[i] for i in top)


# ---------------------------------------------------------------- 6. GENERATE
SYSTEM_PROMPT = """You answer questions about a document using ONLY the numbered context passages provided.
Rules:
1. Use nothing outside the passages: no prior knowledge, no guessing, no inference beyond what is written.
2. If the passages do not clearly contain the answer, reply with exactly: NOT_FOUND
3. Otherwise answer concisely and end with the passage numbers you used, like [1] or [1][3].
4. Never invent numbers, names, dates, or policies."""


def _build_prompt(question, hits):
    ctx = "\n\n".join(f"[{i}] (page {c['page']}) {c['text']}" for i, (c, _) in enumerate(hits, 1))
    return f"CONTEXT PASSAGES:\n{ctx}\n\nQUESTION: {question}\n\nANSWER (or NOT_FOUND):"


def _llm_claude(prompt):
    import anthropic
    client = anthropic.Anthropic()
    r = client.messages.create(model=os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5"),
                               max_tokens=400, temperature=0, system=SYSTEM_PROMPT,
                               messages=[{"role": "user", "content": prompt}])
    return r.content[0].text.strip()


def _llm_ollama(prompt):
    import requests
    r = requests.post("http://localhost:11434/api/chat", timeout=120, json={
        "model": os.environ.get("OLLAMA_MODEL", "llama3.2"), "stream": False,
        "options": {"temperature": 0},
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": prompt}]})
    return r.json()["message"]["content"].strip()


def llm_mode():
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "claude"
    if os.environ.get("OLLAMA_MODEL"):
        return "ollama"
    return "extractive"


def best_sentence_score(idx, question, hits):
    """Similarity of the single best-matching sentence among the retrieved chunks."""
    sents = [t for c, _ in hits for t in split_sentences(c["text"])]
    if not sents:
        return 0.0
    return float((idx.embedder.encode(sents) @ idx.embedder.encode([question])[0]).max())


def answer(idx, question):
    hits = retrieve(idx, question)
    top_chunk, top_score = hits[0]
    result = {"question": question, "mode": llm_mode(), "top_score": round(top_score, 3)}

    # Gate 1: retrieval confidence. Nothing close enough -> decline without calling any LLM.
    gate_score = top_score if idx.embedder.backend == "tfidf" else best_sentence_score(idx, question, hits)
    if gate_score < idx.embedder.threshold:
        return {**result, "found": False, "answer": NOT_FOUND,
                "note": "No passage matched closely enough, so the app declines instead of guessing.",
                "sources": []}

    # Gate 1b (TF-IDF backend only, which has no notion of synonyms): the question's key terms
    # must actually appear in the best passage; otherwise a vaguely related page would be returned.
    if idx.embedder.backend == "tfidf" and lexical_coverage(question, top_chunk["text"]) < 0.6:
        return {**result, "found": False, "answer": NOT_FOUND,
                "note": "The key terms of the question do not appear in the document.", "sources": []}

    used = list(range(len(hits)))
    if result["mode"] == "extractive":
        # Zero-hallucination fallback: answer = the best-matching sentences, verbatim.
        cand = [(h, sent) for h, (c, _) in enumerate(hits) for sent in split_sentences(c["text"])]
        qv = idx.embedder.encode([question])[0]
        sc = idx.embedder.encode([t for _, t in cand]) @ qv
        order = list(np.argsort(-sc))
        best = order[0]
        pick = [best] + [j for j in order[1:3] if cand[j][0] == cand[best][0] and sc[j] >= 0.6 * sc[best]][:1]
        pick.sort()
        text = " ".join(cand[i][1] for i in pick)
        used = [cand[best][0]]
    else:
        raw = (_llm_claude if result["mode"] == "claude" else _llm_ollama)(_build_prompt(question, hits))
        # Gate 2: the model itself says the context doesn't contain the answer.
        if "NOT_FOUND" in raw.upper().replace(" ", "_")[:40]:
            return {**result, "found": False, "answer": NOT_FOUND,
                    "note": "The retrieved passages do not contain the answer.", "sources": []}
        cited = sorted({int(m) - 1 for m in re.findall(r"\[(\d+)\]", raw) if 0 < int(m) <= len(hits)})
        used = cited or [0]
        text = re.sub(r"\s*(\[\d+\])+\s*$", "", raw).strip()

    sources = []
    for i in used:
        c, s = hits[i]
        sources.append({"page": c["page"], "page_end": c["page_end"], "score": round(s, 3),
                        "quote": best_quote(idx, question, c), "passage": c["text"]})
    return {**result, "found": True, "answer": text, "sources": sources}
