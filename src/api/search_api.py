import io
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import api_config as config
from src.retrieval import image_search
from src.models.siglip import SigLIPEmbedder

logger = logging.getLogger(__name__)
log_file = Path(__file__).resolve().with_name("app.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler()],
    force=True,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SigLIPEmbedder(device=device)
db_embeddings = None
db_image_paths = []



def load_uploaded_image(file_storage):
    filename = secure_filename(file_storage.filename or "")
    if not filename:
        return None, None
    try:
        image = Image.open(io.BytesIO(file_storage.read())).convert("RGB")
        return filename, image
    except Exception as e:
        logger.error("Failed to load image %s: %s", filename, e)
        return None, None


def search_similar_images(query_embedding, top_k):
    query = torch.tensor(query_embedding, dtype=torch.float32, device=db_embeddings.device).view(-1)
    query = F.normalize(query, p=2, dim=0)

    scores = torch.matmul(db_embeddings, query)
    top_indices = torch.argsort(scores, descending=True)[: top_k]

    return [
        {
            "rank": rank,
            "image_path": db_image_paths[idx],
            "similarity": float(scores[idx]),
        }
        for rank, idx in enumerate(top_indices.tolist(), start=1)
    ]


def initialize():
    global db_embeddings, db_image_paths
    logger.info("Loading SigLIP model on device: %s", device)
    model.load_model()

    logger.info("Building in-memory database from %s", config.CLEANED_CSV)
    df = pd.read_csv(str(config.CLEANED_CSV))
    df["image_path"] = df["product_image"].astype(str).apply(lambda p: str(config.IMAGES_DIR / p))
    db_embeddings, db_image_paths = image_search.build_database_embeddings(model, df, image_col="image_path")
    logger.info("In-memory database ready: %d images", len(db_image_paths))


try:
    initialize()
except Exception as exc:
    logger.exception("Startup initialization failed: %s", exc)


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify(
        {
            "status": "healthy",
            "model": model.model_name,
            "device": device,
            "database": "ready" if db_embeddings is not None else "not_loaded",
            "indexed_images": len(db_image_paths),
        }
    )


@app.route("/search", methods=["POST"])
def search():
    if db_embeddings is None:
        return jsonify({"error": "db embeddings is not loaded."}), 400

    try:
        raw = request.form.get("top_k") or request.args.get("top_k") or config.DEFAULT_TOP_K
        top_k = int(raw)
    except Exception:
        return jsonify({"error": "top_k must be an integer"}), 400

    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No 'image' field found."}), 400

    filename, image = load_uploaded_image(file)
    if image is None:
        return jsonify({"error": f"Invalid image. Supported: {', '.join(config.SUPPORTED_EXTENSIONS)}"}), 400

    try:
        query_embedding = model.get_image_embedding(image)
        results = search_similar_images(query_embedding, top_k)
        return jsonify(
            {
                "status": "success",
                "filename": filename,
                "top_k": top_k,
                "results": results,
            }
        )
    except Exception as exc:
        logger.exception("Search failed for %s", filename)
        return jsonify({"error": "Failed to process image.", "details": str(exc)}), 500



if __name__ == "__main__":
    app.run(debug=True, port=5000)
