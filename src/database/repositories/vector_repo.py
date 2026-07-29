from abc import abstractmethod ,ABC
from xmlrpc import client


class VectorRepo(ABC):

    #Add a new vector to the specified collection
    @abstractmethod
    async def add_vector(self, vector_id: str, vector_data: list, payload: dict):
        pass

    @abstractmethod
    async def search_vectors(self, query_vector: list, top_k: int):
        pass

    
    #Create a new collection in the vector database
    @abstractmethod
    async def create_collection(self, collection_name: str, vector_size: int):
        pass

   