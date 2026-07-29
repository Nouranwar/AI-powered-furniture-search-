from sqliteDatabase import furnitureCRUD
crud = furnitureCRUD()

crud.create_furniture(name="Modern Sofa", category="Living Room", width=80, height=35, depth=30, material="Leather", price=999.99, style="Modern", processed=True, product_image="modern_sofa.jpg")
