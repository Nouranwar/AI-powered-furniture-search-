from sqliteDatabase import furnitureCRUD


# Initialize the database and create the furniture table
def init_db():
    # Create an instance of the furnitureCRUD class
    furniture_crud = furnitureCRUD()

    # Example: Create a new furniture item
    new_furniture = furniture_crud.create_furniture(
        name="Modern Sofa",
        category="Living Room",
        width=80.0,
        height=35.0,
        depth=30.0,
        material="Leather",
        price=499.99,
        style="Modern",
        processed=True,
        product_image="images/modern_sofa.jpg"
    )
    print(f"Created new furniture: {new_furniture.name}")

    # Example: Retrieve all furniture items
    all_furniture = furniture_crud.get_all_furniture()
    print("All furniture items:")
    for furniture in all_furniture:
        print(f"- {furniture.name} ({furniture.category})")