from rank_bm25 import BM25Okapi
from nltk.stem import PorterStemmer
from src.config.logs import logger
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
from src.preprocessing.nlp_pipeline import FurnitureNLPPipeline

stemmer = PorterStemmer()

def tokenize(text):
    """Split on spaces and hyphens, then stem each word."""
    words = text.lower().replace("-", " ").split()
    return [stemmer.stem(w) for w in words]


class FurnitureBM25Retriever:

    TEXT_COLUMNS = ["name", "category", "material", "style"]

    def __init__(self, load_nlp: bool = False):
        self.crud = furnitureCRUD()
        if load_nlp:
            self.nlp = FurnitureNLPPipeline()
        else:
            self.nlp = None
        self.build_index()

    def record_to_string(self, record):
        parts = [
            str(record.name).lower().strip(),
            str(record.category).lower().strip(),
            str(record.material).lower().strip(),
            str(record.style).lower().strip(),
        ]
        text = " ".join(parts)
        return tokenize(text)

    def build_index(self):
        logger.info("Loading furniture from SQLite to build BM25 index")
        self.records = self.crud.get_all_furniture()
        corpus = [self.record_to_string(r) for r in self.records]
        self.bm25 = BM25Okapi(corpus)
        logger.info(f"BM25 index built with stemming for {len(self.records)} furniture items.")
        

    def search(self, query: str, top_k: int = 5):


        if self.nlp:
            pipeline_result = self.nlp.process_query(query)

            if not pipeline_result["is_relevant"]:
                logger.warning("Query is IRRELEVANT. No results returned")
                return []

            cleaned_query = pipeline_result["processed_text"]
        else:
            cleaned_query = query
        logger.info(f"BM25 searching for: '{cleaned_query}'")

        query_tokens = tokenize(cleaned_query)
        scores = self.bm25.get_scores(query_tokens)

        valid_results = []
        for record, score in zip(self.records, scores):
            if score > 0:
                valid_results.append((record, score))
                
        valid_results.sort(key=lambda x: x[1], reverse=True)
        scored = valid_results[:top_k]

        results = []
        for record, score in scored:
            results.append({
                "id": record.id,
                "name": record.name,
                "category": record.category,
                "material": record.material,
                "style": record.style,
                "price": record.price,
                "product_image": record.product_image,
                "bm25_score": round(float(score), 4),
            })

        logger.info(f"BM25 returned {len(results)} results for query: '{query}'")
        return results

