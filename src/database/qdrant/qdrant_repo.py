import logging
import uuid

from qdrant_client.models import PointStruct
from src.database.repositories.vector_repo import VectorRepo
from qdrant_client.models import PointIdsList

logger = logging.getLogger(__name__)

class QdrantRepo(VectorRepo):
    def __init__(self, client, collection_name):
        self.client = client
        self.collection_name = collection_name

    @staticmethod
    def _to_point_id(vector_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, str(vector_id)))

    async def add_vector(self, vector_id: str, vector_data: list, payload: dict):
        point_id = self._to_point_id(vector_id)
        payload = {**payload, "external_id": vector_id}

        logger.info("adding vector id=%s (point_id=%s) to collection '%s'", vector_id, point_id, self.collection_name)

        point = PointStruct(id=point_id, vector=vector_data, payload=payload)

        try:
            await self.client.upsert(collection_name=self.collection_name, points=[point])
        except Exception:
            logger.exception("failed to add vector id=%s to collection '%s'", vector_id, self.collection_name)
            raise
        logger.info("vector id=%s added successfully", vector_id)

    async def search_vectors(self, query_vector: list, top_k: int):
        logger.info("searching top_k=%d vectors in collection '%s'", top_k, self.collection_name)
        try:
            search_result = await self.client.query_points(collection_name=self.collection_name, query=query_vector, limit=top_k)
        except Exception:
            logger.exception("FAILED TO SEARCH VECTORS ON COLLECTIONS %s", self.collection_name)
            raise
        logger.info("number of results: %d", len(search_result.points))
        return search_result.points

    async def delete_vector(self, vector_id: str):
        point_id = self._to_point_id(vector_id)
        logger.info("deleting vector id=%s from collection %s", vector_id, self.collection_name)
        try:
            await self.client.delete(collection_name=self.collection_name, points_selector=PointIdsList(points=[point_id]))
        except Exception:
            logger.exception("failed to delete vector id=%s from collection %s", vector_id, self.collection_name)
            raise
        logger.info("vector id=%s deleted successfully from collection %s", vector_id, self.collection_name)

    async def retrieve_vector(self, vector_id: str):
        point_id = self._to_point_id(vector_id)
        logger.info("retrieving vector id=%s from collection %s", vector_id, self.collection_name)
        try:
            point = await self.client.retrieve(collection_name=self.collection_name, ids=[point_id])
        except Exception:
            logger.exception("failed to retrieve vector id=%s from collection %s", vector_id, self.collection_name)
            raise
        logger.info("retrieved vector id=%s from collection %s successfully", vector_id, self.collection_name)

        if not point:
            return None

        return point[0]

    async def update_vector(self, vector_id: str, vector_data: list, payload: dict):
        point_id = self._to_point_id(vector_id)
        payload = {**payload, "external_id": vector_id}

        logger.info("updating vector id=%s in collection %s", vector_id, self.collection_name)
        point = PointStruct(id=point_id, vector=vector_data, payload=payload)
        try:
            await self.client.upsert(collection_name=self.collection_name, points=[point])
        except Exception:
            logger.exception("failed to update vector id=%s in collection %s", vector_id, self.collection_name)
            raise
        logger.info("updated vector id=%s in collection %s successfully", vector_id, self.collection_name)