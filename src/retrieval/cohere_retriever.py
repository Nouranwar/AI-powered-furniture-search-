import asyncio
from src.config.logs import logger
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
from src.preprocessing.nlp_pipeline import FurnitureNLPPipeline
from src.database.qdrant.connection import QdrantConnection
from src.database.qdrant.qdrant_repo import QdrantRepo
from src.LLM.LLM_providers.cohere_provider import CohereProvider
from src.config.settings import settings

class FurnitureCohereRetriever:
    def __init__(self, load_nlp: bool = False):
        self.crud = furnitureCRUD()
        self.records = self.crud.get_all_furniture()
        self.nlp = FurnitureNLPPipeline()
     
            
        logger.info("Initializing Cohere Retriever and vector database")
        self.embedder = CohereProvider(api_key=settings.COHERE_API_KEY)
        self.connection = QdrantConnection(host="localhost", port=6333)
        self.repo = QdrantRepo(client=self.connection.get_client(), collection_name="furniture-text-vector-db")

    async def search_async(self, query: str, top_k: int):
        embedding_response = self.embedder.embed(query)
        query_embedding = embedding_response.embedding
        results = await self.repo.search_vectors(query_vector=query_embedding, top_k=top_k)
        return results

    def search(self, query: str, top_k: int = 5):

        pipeline_result = self.nlp.process_query(query)
        if not pipeline_result["is_relevant"]:
            logger.warning(f"Query is IRRELEVANT. No results returned")
            return []
        cleaned_query = pipeline_result["processed_text"]

        
        logger.info(f"Cohere searching for: '{cleaned_query}'")
        
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
        if loop.is_running():
            import nest_asyncio
            nest_asyncio.apply()
            
        search_results = loop.run_until_complete(self.search_async(cleaned_query, top_k))
        
        results = []
        for res in search_results:
            payload = res.payload
            results.append({
                "id": payload.get("id"),
                "name": payload.get("name"),
                "category": payload.get("category"),
                "material": payload.get("material"),
                "style": payload.get("style"),
                "price": payload.get("price", 0.0),
                "product_image": payload.get("product_image", ""),
                "cohere_score": round(float(res.score), 4),
            })
            
        logger.info(f"Cohere returned {len(results)} results for query: '{query}'")
        return results

if __name__ == "__main__":
    import json
    
    retriever = FurnitureCohereRetriever(load_nlp=False)
    test_query = "Scandinavian wooden chair"
    
    print(f"Testing query: '{test_query}'...\n")
    results = retriever.search(test_query, top_k=3)
    
    print("\n" + "="*40 + "\nRESULTS\n" + "="*40)
    print(json.dumps(results, indent=4))
