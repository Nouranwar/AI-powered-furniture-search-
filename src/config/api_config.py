from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
VECTOR_DB_DIR = BASE_DIR / "data" / "vectorDatabase"
EMBEDDINGS_PATH = VECTOR_DB_DIR / "embeddings.npy"
IMAGE_PATHS_FILE = VECTOR_DB_DIR / "image_paths.npy"
TFIDF_INDEX_PATH = VECTOR_DB_DIR / "tfidf_index.pkl"

CLEANED_CSV = BASE_DIR / "data" / "processed" / "cleaned_furniture_data.csv"
IMAGES_DIR = BASE_DIR / "data" / "raw" / "furniture data" / "database_images"


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_TOP_K = 5
MAX_TOP_K = 50

MAX_CONTENT_LENGTH = 16 * 1024 * 1024
