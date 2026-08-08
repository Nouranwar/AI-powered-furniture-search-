import torch
from flask import Flask
from ..config import api_config as config
from ..models.siglip import SigLIPEmbedder
from ..config.logs import logger
from ..SqliteDatabase.sqliteDatabase import furnitureCRUD
from ..database.qdrant.connection import QdrantConnection
from ..database.qdrant.qdrant_repo import QdrantRepo
from ..config.settings import settings
from ..routes.search_api import search_route
from ..routes.fur_index_pipeline import fur_index_pipeline_route
from ..routes.ingestion_and_migration import ingestion_route
from ..routes.Nour_route import nour_route


device = "cuda" if torch.cuda.is_available() else "cpu"
model = SigLIPEmbedder(device=device)

try:
    logger.info("Loading SigLIP model on device: %s", device)
    model.load_model()
    logger.info("SigLIP model loaded successfully.")
except Exception as exc:
    logger.exception("Startup initialization failed: %s", exc)

try:
    logger.info("Creating furnitureCRUD instance")
    crud = furnitureCRUD()
    logger.info("furnitureCRUD instance created successfully")
except Exception as e:
    logger.error("Error occurred while creating furnitureCRUD instance: %s", e)

try:
    qdrant_conn = QdrantConnection(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
    qdrant_client = qdrant_conn.get_client()
    COLLECTION_NAME = "furniture-test"
    qdrant_repo = QdrantRepo(qdrant_client, collection_name=COLLECTION_NAME)
    logger.info("Qdrant connection and repo initialized successfully.")
except Exception as e:
    logger.exception("Failed to initialize database connections: %s", e)

logger.info("Search API initialized successfully with SQLite and Qdrant.")
logger.info("Building in-memory database from %s", config.CLEANED_CSV)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH


app.register_blueprint(search_route)
app.register_blueprint(fur_index_pipeline_route)
app.register_blueprint(ingestion_route)
app.register_blueprint(nour_route)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
