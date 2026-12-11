try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
import os, re
from flask import Flask, request, jsonify, send_from_directory
import rag

app = Flask(__name__, static_folder="static")
UPLOADS = os.path.join(os.path.dirname(__file__), "uploads"); os.makedirs(UPLOADS, exist_ok=True)
INDEXES = {}  # filename -> Index (in memory; also persisted in ./index)

@app.get("/")
def home():
    return send_from_directory("static", "index.html")

@app.get("/api/status")
def status():
    return jsonify(mode=rag.llm_mode(), docs=[{"name": n, "chunks": len(i.chunks)} for n, i in INDEXES.items()])

@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if not f or not f.filename.lower().endswith(".pdf"):
        return jsonify(error="Please choose a PDF file."), 400
    name = re.sub(r"[^\w.\- ]", "_", f.filename)
    os.makedirs(UPLOADS, exist_ok=True); path = os.path.join(UPLOADS, name); f.save(path)
    try:
        idx = rag.build_index(path, name)
    except Exception as e:
        return jsonify(error=str(e)), 422
    INDEXES[name] = idx
    return jsonify(name=name, chunks=len(idx.chunks), pages=idx.chunks[-1]["page_end"], backend=idx.embedder.backend)

@app.post("/api/ask")
def ask():
    d = request.get_json(force=True)
    idx = INDEXES.get(d.get("doc"))
    if not idx:
        return jsonify(error="Upload a PDF first."), 400
    q = (d.get("question") or "").strip()
    if not q:
        return jsonify(error="Type a question."), 400
    try:
        return jsonify(rag.answer(idx, q))
    except Exception as e:
        return jsonify(error=f"Answer generation failed: {e}"), 500

if __name__ == "__main__":
    app.run(debug=False, port=5000)

