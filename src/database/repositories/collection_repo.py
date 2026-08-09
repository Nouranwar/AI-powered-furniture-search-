from abc import ABC, abstractmethod


class CollectionRepo(ABC):

    @abstractmethod
    async def create_collection(self, collection_name: str):
        pass

    @abstractmethod
    async def delete_collection(self, collection_name: str):
        pass

    @abstractmethod
    async def list_collections(self):
        pass

    @abstractmethod
    async def get_collection_info(self, collection_name: str):
        pass

    @abstractmethod
    async def collection_exists(self, collection_name: str):
        pass