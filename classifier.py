"""MiniLM-based *suggestions* for organizing synthetic caregiver notes.

Not a diagnostic classifier. Similarity scores are not probabilities. This
reference design deliberately asks the caregiver to approve every label.
"""
from functools import lru_cache
import re
import numpy as np

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

# The set of labels MUST match src/constants/categories.js in the mobile app.
# These manually authored examples represent the intended categories, not model training data.
PROTOTYPES = {
    "pain": [
        "The patient complained of back pain.",
        "The patient experienced aching and soreness.",
        "The patient feels physical discomfort.",
        "The patient had pain when changing positions.",
    ],
    "sleep": [
        "The patient did not sleep well last night.",
        "The patient woke up many times at night.",
        "The patient had trouble falling asleep.",
        "The patient was restless and could not rest.",
    ],
    "appetite": [
        "The patient barely ate breakfast.",
        "The patient had a poor appetite.",
        "The patient ate only a few spoonfuls of food.",
        "The patient did not want to finish the meal.",
    ],
    "breathing": [
        "The patient was coughing frequently.",
        "The patient experienced difficulty breathing.",
        "The patient felt short of breath.",
        "The patient had noisy or uncomfortable breathing.",
    ],
    "movement": [
        "The patient needed help standing up from bed.",
        "The patient had difficulty walking.",
        "The patient needed help changing positions.",
        "The patient was unable to move without assistance.",
    ],
}
LABELS = {
    "pain": "Pain / discomfort",
    "sleep": "Sleep / rest",
    "appetite": "Appetite / eating",
    "breathing": "Breathing",
    "movement": "Movement / mobility",
}


def segments(note: str) -> list[str]:
    """Split common multi-symptom notes so both ideas can be ranked."""
    pieces = re.split(r"[.;!?\n]+|\s+(?:and|but)\s+", note.strip(), flags=re.I)
    clean = [part.strip() for part in pieces if len(part.strip()) >= 3]
    # Keep whole note, too, to retain context if splitting changes meaning.
    return list(dict.fromkeys([note.strip(), *clean]))


class ONNXSentenceEncoder:
    """Runs MiniLM embeddings using FastEmbed/ONNX, without loading PyTorch."""
    def __init__(self):
        from fastembed import TextEmbedding
        import os
        self.model = TextEmbedding(
            model_name=MODEL_ID,
            threads=1,
            cache_dir=os.getenv("FASTEMBED_CACHE_PATH", "./fastembed_cache"),
        )

    def encode(self, texts, normalize_embeddings=True):
        vectors = np.asarray(list(self.model.embed(list(texts))), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != 384:
            raise ValueError("Unexpected MiniLM embedding dimension")
        if normalize_embeddings:
            norms = np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            vectors = vectors / norms
        return vectors


@lru_cache(maxsize=1)
def load_model():
    return ONNXSentenceEncoder()


class NoteCategorizer:
    def __init__(self, model):
        self.model = model
        self.keys = []
        examples = []
        for key, prototype_texts in PROTOTYPES.items():
            for phrase in prototype_texts:
                self.keys.append(key)
                examples.append(phrase)
        self.prototype_embeddings = np.asarray(
            self.model.encode(examples, normalize_embeddings=True), dtype=np.float32
        )
        if len(self.prototype_embeddings) != len(examples):
            raise ValueError("Model returned unexpected number of embeddings")

    def suggest(self, note: str, min_similarity=0.43, relative_window=0.17, max_labels=3) -> list[dict]:
        """Return suggestions only; thresholds are heuristics requiring calibration.

        For each category, keep its best semantic match over all note segments
        and prototype examples. Several categories can be returned for one note.
        """
        note_embeddings = np.asarray(
            self.model.encode(segments(note), normalize_embeddings=True), dtype=np.float32
        )
        # Dot product on normalized embeddings == cosine similarity.
        similarities = note_embeddings @ self.prototype_embeddings.T
        best = {key: -1.0 for key in PROTOTYPES}
        for column, key in enumerate(self.keys):
            best[key] = max(best[key], float(similarities[:, column].max()))
        best_score = max(best.values())
        ranked = sorted(best.items(), key=lambda pair: pair[1], reverse=True)
        chosen = [
            {"id": key, "label": LABELS[key], "similarity": round(score, 3)}
            for key, score in ranked
            if score >= min_similarity and score >= best_score - relative_window
        ]
        return chosen[:max_labels]


@lru_cache(maxsize=1)
def get_categorizer():
    return NoteCategorizer(load_model())
