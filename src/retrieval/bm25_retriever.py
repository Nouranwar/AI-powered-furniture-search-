from rank_bm25 import BM25Okapi

from src.config.logs import logger
from src.preprocessing.nlp_pipeline import FurnitureNLPPipeline
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD


class FurnitureBM25Retriever:

    TEXT_COLUMNS = ["name", "category", "material", "style"]

    def __init__(self):
        self.crud = furnitureCRUD()
        self.nlp = FurnitureNLPPipeline()
        self.build_index()

    def record_to_string(self, record):
        
        parts = [
            str(record.name).lower().strip(),
            str(record.category).lower().strip(),
            str(record.material).lower().strip(),
            str(record.style).lower().strip(),
        ]
        furniture_text = " ".join(part for part in parts if part)
        
        furniture_tokens = furniture_text.split()
        
        return furniture_tokens

    def build_index(self):

        logger.info("Loading furniture from SQLite to build BM25 index")
        self.records = self.crud.get_all_furniture()


        corpus = [self.record_to_string(r) for r in self.records]

        self.bm25 = BM25Okapi(corpus)
        logger.info(f"BM25 index built successfully for {len(self.records)} furniture items.")
        

    def search(self, query: str, top_k: int = 5):


        pipeline_result = self.nlp.process_query(query)

        if not pipeline_result["is_relevant"]:
<<<<<<< HEAD
            logger.warning(f"Query is IRRELEVANT. No results returned")
=======
            logger.warning("Query deemed IRRELEVANT. No results returned")
>>>>>>> ef1daa91ab775a1fa4e02b4bacfdf676b89c92fa
            return []

        cleaned_query = pipeline_result["processed_text"]
        logger.info(f"BM25 searching for: '{cleaned_query}'")

        query_tokens = cleaned_query.split()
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

if __name__ == "__main__":

    print("Initializing Retriever")
    retriever = FurnitureBM25Retriever()
    
    test_query = input("Enter your query: ")
    results = retriever.search(test_query, top_k=5)
    
    if not results:
        print("No results found or query was deemed irrelevant.")
    else:
        for r in results:
            print(f"Score: {r['bm25_score']} , {r['name']} , {r['category']} , {r['price']} , {r['product_image']}")
