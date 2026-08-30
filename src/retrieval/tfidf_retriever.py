import pickle
from sklearn.metrics.pairwise import cosine_similarity
from src.config import api_config as config
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
from src.preprocessing.text_processing import preprocess_text


class FurnitureTFIDFRetriever:

    def __init__(self, index_path=None):
        index_path = index_path or config.TFIDF_INDEX_PATH
        with open(index_path, "rb") as f:
            data = pickle.load(f)

        self.vectorizer = data["vectorizer"]
        self.matrix = data["matrix"]
        self.ids = data["ids"]
        self.crud = furnitureCRUD()

    def search(self, query: str, top_k: int = 5):
        cleaned_query = preprocess_text(query)
        query_vector = self.vectorizer.transform([cleaned_query])   # transform, never fit_transform

        scores = cosine_similarity(query_vector, self.matrix).flatten()
        top_indices = scores.argsort()[::-1][:top_k]

        results = []
        for index in top_indices:
            if scores[index] <= 0:
                continue
            record = self.crud.get_furniture_by_id(self.ids[index])
            if not record:
                continue
            results.append({
                "id": record.id,
                "name": record.name,
                "category": record.category,
                "material": record.material,
                "style": record.style,
                "price": record.price,
                "tfidf_score": round(float(scores[index]), 4),
            })
        return results