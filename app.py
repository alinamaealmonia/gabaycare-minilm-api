"""Public demonstration API for synthetic symptom notes only; do not use real patient data."""
from functools import lru_cache
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from classifier import MODEL_ID, get_categorizer

app = FastAPI(title="GabayCare MiniLM Demo API", version="0.2.0")

class NoteRequest(BaseModel):
    note: str = Field(min_length=5, max_length=1000)

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID, "model_loaded": get_categorizer.cache_info().currsize > 0}

@app.post("/suggest")
def suggest(request: NoteRequest):
    clean = request.note.strip()
    if len(clean) < 5:
        raise HTTPException(status_code=422, detail="Please enter at least five characters")
    try:
        results = get_categorizer().suggest(clean)
    except Exception as exc:
        print(f"MiniLM inference error: {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=503, detail="MiniLM is temporarily unavailable") from exc
    return {
        "model": MODEL_ID,
        "suggestions": results,
        "review_required": True,
        "notice": "Documentation support only; not a medical diagnosis. Similarity scores are not probabilities."
    }
