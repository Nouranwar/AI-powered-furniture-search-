import asyncio

from src.config.settings import settings
from src.database.qdrant.connection import QdrantConnection
from src.database.qdrant.qdrant_repo import QdrantRepo
from src.LLM.base_class import BaseLLMProvider
from src.LLM.LLM_providers.cohere_provider import CohereProvider

async def search_furniture(
    query: str,
    provider: BaseLLMProvider,
    collection_name: str,
    top_k: int = 5
):

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty")

    # Convert query to embedding
    response = provider.embed(query)

    query_embedding = response.embedding

    # Connect to Qdrant
    conn = QdrantConnection(
        host=settings.QDRANT_HOST,
        port=settings.QDRANT_PORT
    )

    client = conn.get_client()

    repo = QdrantRepo(
        client,
        collection_name
    )

    # Search similar vectors
    results = await repo.search_vectors(
        query_vector=query_embedding,
        top_k=top_k
    )

    return results


if __name__ == "__main__":

    query = input("Enter furniture search query: ")

    provider = CohereProvider(
        api_key=settings.COHERE_API_KEY
    )

    results = asyncio.run(
        search_furniture(
            query=query,
            provider=provider,
            collection_name="furniture-text-vector-db"
        )
    )

    for result in results:
        payload = result.payload

        print(
            f"Score: {result.score:.4f}\n"
            f"ID: {payload['furniture_id']}\n"
            f"Name: {payload['name']}\n"
            f"Category: {payload['category']}\n"
            f"Material: {payload['material']}\n"
            f"Style: {payload['style']}\n"
            f"Price: {payload['price']}\n"
            f"{'-' * 40}"
        )