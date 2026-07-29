#Connection to the database
from sqlalchemy import create_engine ,Column, Integer, String, Float, Boolean
from sqlalchemy.orm import sessionmaker , declarative_base

engine = create_engine('sqlite:///furniture.db', echo=True) #used to create the database engine
Session = sessionmaker(bind=engine) #used to create a session for interacting with the database
session = Session() #used to interact with the database
Base = declarative_base() #used to create the database tables

#database model for furniture table
class furniture(Base):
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
    processed = Column(Boolean, nullable=False)  #is used to indicate whether the product has been processed or not
    product_image= Column(String , nullable=False) #is the path to the image of the product

Base.metadata.create_all(engine) #used to create the database tables

#create a class for CRUD operations on the furniture table without implementing the methods
class furnitureCRUD:
    
    def create_furniture(self, name, category, width, height, depth, material, price, style, processed, product_image):
        pass

    def get_all_furniture(self):
        pass

    def update_furniture(self, furniture_id, **kwargs):
       pass

    def delete_furniture(self, furniture_id):
        pass