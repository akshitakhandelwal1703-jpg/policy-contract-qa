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
- **NumPy cosine search**: a policy PDF has dozens of chunks, so a vector database would be over-engineering.
- **Answering**: default mode quotes the best-matching sentences verbatim (cannot hallucinate). If ANTHROPIC_API_KEY or OLLAMA_MODEL is set, an LLM answers under a strict "context only, else NOT_FOUND" prompt.
- **Three "not found" layers**: best-sentence similarity threshold (0.55 for MiniLM, tuned on score gaps), key-term check (TF-IDF mode), prompt rule (LLM mode).
- **Security**: secrets only via environment variables / .env (git-ignored), .env.example provided, uploads and indexes git-ignored, Dockerfile for deployment.

## Evaluation (python eval.py)
15 questions (10 answerable, 5 unanswerable): 10/10 correct, 0/5 hallucinated, 0% false refusals.
Caveat: the threshold was tuned on these same questions, so a fresh question set is the fair next test.
Tuning note: a chunk-level threshold (0.40) wrongly refused a warranty question on the MIT license
(chunk score 0.38). Scoring the best sentence instead of the whole chunk fixed this: answerable
sentences scored 0.62-0.85, unanswerable 0.25-0.49, so 0.55 separates them.
