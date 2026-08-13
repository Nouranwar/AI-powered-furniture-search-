import torch

from src.config.logs import logger
from src.config.settings import settings
from src.database.qdrant.connection import QdrantConnection
from src.database.qdrant.qdrant_repo import QdrantRepo
from src.models.siglip import SigLIPEmbedder
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"
# Siglip Model
model = SigLIPEmbedder(device=device)
try:
    logger.info("Loading SigLIP model on device: %s", device)
    model.load_model()
    logger.info("SigLIP model loaded successfully.")
except (OSError, RuntimeError) as exc:
    logger.exception("Startup initialization failed: %s", exc)
>>>>>>> da5cb66726c44f5856c14e4378c8573de1d51c29


model = None
crud = None
qdrant_repo = None


def initialize_dependencies():
    global model
    global crud
    global qdrant_repo

    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        logger.info("Loading SigLIP model on device: %s", device)

        model = SigLIPEmbedder(device=device)
        model.load_model()

        logger.info("SigLIP model loaded successfully.")

    except (OSError, RuntimeError) as exc:
        logger.exception("Startup initialization failed: %s", exc)
        raise

    try:
        logger.info("Creating furnitureCRUD instance")

        crud = furnitureCRUD()

        logger.info("furnitureCRUD instance created successfully")

    except (OSError, ValueError) as exc:
        logger.exception(
            "Error occurred while creating furnitureCRUD: %s",
            exc
        )
        raise

    try:
        logger.info("Creating Qdrant connection")

        qdrant_conn = QdrantConnection(
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT
        )

        qdrant_client = qdrant_conn.get_client()

        qdrant_repo = QdrantRepo(
            qdrant_client,
            collection_name="furniture-test"
        )

        logger.info(
            "Qdrant connection and repo initialized successfully."
        )

    except (OSError, ValueError) as exc:
        logger.exception(
            "Failed to initialize database connections: %s",
            exc
        )
        raise