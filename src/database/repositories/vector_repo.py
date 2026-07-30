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

    @abstractmethod
    async def update_vector(self, vector_id: str, vector_data: list, payload: dict):
        pass    

    @abstractmethod
    async def delete_vector(self, vector_id: str):
        pass

    @abstractmethod
    async def retrieve_vector(self, vector_id: str):
        pass   

   