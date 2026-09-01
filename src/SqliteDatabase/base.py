#Connection to the database
import os
from abc import ABC, abstractmethod

from sqlalchemy import Boolean, Column, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from ..config.logs import logger

#Getting database Folder 
curr_dir_data = os.path.dirname(os.path.abspath(__file__))
src_dir_data = os.path.dirname(curr_dir_data)
main_dir = os.path.dirname(src_dir_data)
data_dir = os.path.join(main_dir, 'data')
db_dir = os.path.join(data_dir, 'database')




try:
    logger.info("Engine is created successfully")
    engine = create_engine(f'sqlite:///{db_dir}/furniture.db', echo=False) #used to create the database engine
except Exception as e:
    logger.error("Error occurred while creating the engine: %s", e)
try:
    logger.info("Session is created successfully")
    Session = sessionmaker(bind=engine) #used to create a session for interacting with the database
    session = Session() #used to interact with the database
except Exception as e:
    logger.error("Error occurred while creating the session: %s", e)

try:
    logger.info("Base is created successfully")
    Base = declarative_base() #used to create the database tables
except Exception as e:
    logger.error("Error occurred while creating the base: %s", e)


try:
    logger.info("Database tables are created successfully")  
    class furniture(Base): #used to create the furniture table
        __tablename__ = 'furniture'
        id = Column(Integer, primary_key=True , autoincrement=True)
        name = Column(String , nullable=False)
        category = Column(String , nullable=False)
        width= Column(Float, nullable=False)
        height = Column(Float, nullable=False)
        depth = Column(Float, nullable=False)
        material = Column(String , nullable=False)
        price = Column(Float, nullable=False)
        style = Column(String , nullable=False)
        processed = Column(Boolean, nullable=False , default=False)  #is used to indicate whether the product has been processed or not
        product_image= Column(String , nullable=False) #is the path to the image of the product
        normalized_material = Column(String , nullable=False)
        normalized_category = Column(String , nullable=False)
except Exception as e:
    logger.error("Error occurred while creating the furniture table: %s", e)

Base.metadata.create_all(engine) #used to create the database tables

#create a class for CRUD operations on the furniture table without implementing the methods
try:
    logger.info("furnitureCRUD class is created successfully")
    class furnitureCRUD(ABC):
        
        @abstractmethod
        def create_furniture(self, name, category, width, height, depth, material, price, style, product_image,normalized_material ):
            pass

        @abstractmethod
        def create_normalized_material(self,normalized_material ):
            pass
        @abstractmethod
        def get_all_furniture(self):
            pass

        @abstractmethod
        def update_furniture(self, furniture_id, **kwargs):
            pass

        @abstractmethod
        def delete_furniture(self, furniture_id):
            pass

        @abstractmethod
        def get_unprocessed_furniture(self):
            pass

        @abstractmethod
        def mark_as_processed(self, furniture_id):
            pass

        @abstractmethod
        def update_processed_status(self, furniture_id, status):
            pass

        
except Exception as e:
    logger.error("Error occurred while creating the FurnitureCRUD functions: %s", e)