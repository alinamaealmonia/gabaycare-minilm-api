"""Cache the ONNX model during deployment build to avoid first-request download."""
from classifier import get_categorizer

if __name__ == "__main__":
    model = get_categorizer()
    predictions = model.suggest("Patient did not sleep well and barely ate breakfast.")
    print("MiniLM ONNX warmup successful:", predictions, flush=True)
