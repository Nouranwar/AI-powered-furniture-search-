from .sqliteDatabase import furnitureCRUD
crud = furnitureCRUD()

crud.delete_furniture(furniture_id=4)