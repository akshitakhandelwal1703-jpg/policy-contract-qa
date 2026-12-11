# Policy and Contract Q&A (citation-grounded RAG)

Upload a PDF -> chunk (~500 tokens, overlap) -> local embeddings -> index -> answer ONLY from retrieved
passages, with page number + quoted source, or "Not found in document".

## Run
    pip install -r requirements.txt
    python make_sample_docs.py        # creates docs/sample_employee_handbook.pdf + docs/mit_license.pdf
    python app.py                     # open http://localhost:5000
    python eval.py                    # 15-question evaluation, prints hallucination rate

## Answer modes (auto-selected)
| Setting                                  | Mode |
|------------------------------------------|------|
| `ANTHROPIC_API_KEY` set                  | Claude answers with a strict "context only, else NOT_FOUND" prompt |
| `OLLAMA_MODEL=llama3.2` set (Ollama up)  | Local LLM, same prompt |
| nothing set                              | Extractive: returns the best-matching sentences verbatim |

Embeddings: `all-MiniLM-L6-v2` (sentence-transformers, local; first run downloads ~90 MB).
If not installed, falls back to TF-IDF. Force with `FORCE_TFIDF=1`.

## Anti-hallucination design
1. Retrieval gate: best-matching sentence below the similarity threshold -> "Not found" (no LLM call).
2. Lexical gate (TF-IDF backend): question key terms must appear in the best passage.
3. Prompt gate: LLM must reply NOT_FOUND if context lacks the answer; temperature 0.
4. Every answer shows page + quoted passage; unverifiable answers cannot be shown.

## Tech stack and reasoning
- **Python**: best ecosystem for PDF parsing, embeddings and ML; the brief asks for it.
- **Flask**: only three endpoints (upload, ask, status), so a light server fits; Django/FastAPI would be overhead.
- **pypdf**: extracts text page by page so every chunk keeps an exact page number for citations.
- **Chunking (~380 words ~ 500 tokens, 60-word overlap, never across pages)**: overlap keeps context at boundaries; staying inside a page keeps citations exact.
- **Local embeddings (all-MiniLM-L6-v2)**: documents never leave the machine, important for confidential HR/legal files; free. TF-IDF fallback if the model is unavailable.
- **NumPy cosine search**: a policy
