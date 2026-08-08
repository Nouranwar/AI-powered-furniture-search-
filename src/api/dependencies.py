import torch
from src.models.siglip import SigLIPEmbedder
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
from src.database.qdrant.connection import QdrantConnection
from src.database.qdrant.qdrant_repo import QdrantRepo
from src.config.settings import settings
from src.config.logs import logger

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Siglip Model
model = SigLIPEmbedder(device=device)
try:
    logger.info("Loading SigLIP model on device: %s", device)
    model.load_model()
    logger.info("SigLIP model loaded successfully.")
except Exception as exc:
    logger.exception("Startup initialization failed: %s", exc)

# SQLite CRUD
try:
    logger.info("Creating furnitureCRUD instance")
    crud = furnitureCRUD()
    logger.info("furnitureCRUD instance created successfully")
except Exception as e:
    logger.error("Error occurred while creating furnitureCRUD instance: %s", e)
    crud = None

# Qdrant
try:
    qdrant_conn = QdrantConnection(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
    qdrant_client = qdrant_conn.get_client()
    COLLECTION_NAME = "furniture-test"
    qdrant_repo = QdrantRepo(qdrant_client, collection_name=COLLECTION_NAME)
    logger.info("Qdrant connection and repo initialized successfully.")
except Exception as e:
    logger.exception("Failed to initialize database connections: %s", e)
    qdrant_repo = None
