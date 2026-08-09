import asyncio
import logging

from flask import Blueprint, jsonify

from src.vectorization.furniture_index import run as run_indexing_pipeline

logger = logging.getLogger(__name__)
fur_index_pipeline_route = Blueprint("fur_index_pipeline_route", __name__)


@fur_index_pipeline_route.route("/pipeline/furniture-index", methods=["GET"])
def furniture_index_page():
    return """
    <html>
        <body>
            <h1>Furniture Index Pipeline</h1>

            <form action="/pipeline/furniture-index" method="post">
                <button type="submit">
                    Run Furniture Index Pipeline
                </button>
            </form>

        </body>
    </html>
    """
@fur_index_pipeline_route.route("/pipeline/furniture-index", methods=["POST"])
def trigger_furniture_index():
    try:
        result = asyncio.run(run_indexing_pipeline())
        return jsonify({"status": "success", **result}), 200
    except Exception as e:
        logger.exception("Furniture indexing pipeline failed")
        return jsonify({"status": "error", "message": str(e)}), 500