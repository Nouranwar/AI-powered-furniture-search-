import logging
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from src.config import api_config as config
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
from src.preprocessing.text_processing import preprocess_text

logger = logging.getLogger(__name__)


def item_to_embed(record) -> str:
    parts = [record.name, record.category, record.material, record.style]
    raw = " ".join(str(p).strip() for p in parts if p)
    return preprocess_text(raw)


def build_and_save_index():
    crud = furnitureCRUD()
    records = crud.get_all_furniture()

    if not records:
        logger.error("Nothing found in SQLite")
        return

    corpus = [item_to_embed(r) for r in records]
    ids = [r.id for r in records]

    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(corpus)

    config.VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.TFIDF_INDEX_PATH, "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "matrix": matrix, "ids": ids}, f)

    logger.info("TF-IDF index built: %d items, vocab size %d", len(ids), len(vectorizer.vocabulary_))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_and_save_index()