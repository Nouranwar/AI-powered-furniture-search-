import asyncio
import io
import json
import PIL
from flask import Blueprint, jsonify, request, current_app
from PIL import Image
from werkzeug.utils import secure_filename
from src.config import api_config as config
from src.config.logs import logger
from src.retrieval.cohere_retriever import FurnitureCohereRetriever

search_route = Blueprint("search_route", __name__)

cohere_retriever = FurnitureCohereRetriever()

def load_uploaded_image(file_storage):
    filename = secure_filename(file_storage.filename or "")
    if not filename:
        return None, None
    try:
        image = Image.open(io.BytesIO(file_storage.read())).convert("RGB")
        return filename, image
    except (PIL.UnidentifiedImageError, OSError):
        logger.error("Failed to load image %s", filename)
        return None, None


@search_route.route("/health", methods=["GET"])
def health_check():
    model = current_app.config["MODEL"]
    device = current_app.config["DEVICE"]
    return jsonify(
        {
            "status": "healthy",
            "model": getattr(model, "model_name", "SigLIP"),
            "device": device,
            "qdrant": "connected",
            "sqlite": "connected",
        }
    )

def reciprocal_rank_fusion(rankings, k=60):
    scores = {}
    for system_ranking in rankings:
        for rank, doc_id in enumerate(system_ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


@search_route.route("/search", methods=["POST"])
def search():
    model = current_app.config["MODEL"]
    device = current_app.config["DEVICE"]
    crud = current_app.config["CRUD"]
    qdrant_repo = current_app.config["QDRANT_REPO"]

    try:
        raw = request.form.get("top_k") or request.args.get("top_k") or config.DEFAULT_TOP_K
        top_k = int(raw)
    except ValueError:
        return jsonify({"error": "top_k must be an integer"}), 400

    file = request.files.get("image")
    query = request.form.get("query")

    if not file and not query:
        return jsonify({"error": "Must provide either 'image', 'query', or both."}), 400

    if file:
        filename, image = load_uploaded_image(file)
        query_embedding = model.get_image_embedding(image).flatten().tolist()
        logger.info("Embedding completed on device=%s", device)
        search_results = asyncio.run(qdrant_repo.search_vectors(query_embedding, top_k))

    if query:
        top_scores = json.loads(cohere_retriever.search(query, top_k))

    if file and query:
        rank_1_ids = [point.payload.get("external_id") for point in search_results]
        rank_2_ids = [record["id"] for record in top_scores]
        fused_ids = reciprocal_rank_fusion([rank_1_ids, rank_2_ids])

    if file and not query:
        results = []
        for i, point in enumerate(search_results, start=0):
            furniture_id = point.payload.get("external_id")
            if not furniture_id:
                continue
            product = crud.get_furniture_by_id(int(furniture_id))
            if product:
                results.append({
                    "rank": i,
                    "id": product.id,
                    "name": product.name,
                    "category": product.category,
                    "material": product.material,
                    "style": product.style,
                    "price": product.price,
                    "width": product.width,
                    "height": product.height,
                    "depth": product.depth,
                    "image_path": str(config.IMAGES_DIR / product.product_image),
                    "similarity": point.score
                })
        return jsonify({
            "status": "success",
            "filename": filename,
            "top_k": top_k,
            "results": results,
        })

    if query and not file:
        return jsonify({
            "status": "success",
            "query": query,
            "top_k": top_k,
            "results": top_scores,
        })


    if file and query:
        results = []
        for i, (furniture_id, fusion_score) in enumerate(fused_ids, start=0):
            product = crud.get_furniture_by_id(int(furniture_id))
            if product:
                results.append({
                    "rank": i,
                    "id": product.id,
                    "name": product.name,
                    "category": product.category,
                    "material": product.material,
                    "style": product.style,
                    "price": product.price,
                    "width": product.width,
                    "height": product.height,
                    "depth": product.depth,
                    "image_path": str(config.IMAGES_DIR / product.product_image),
                    "similarity": fusion_score
                })
        return jsonify({
            "status": "success",
            "filename": filename,
            "query": query,
            "top_k": top_k,
            "results": results,
        })
