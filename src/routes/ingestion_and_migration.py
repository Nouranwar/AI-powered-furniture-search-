import csv
from ..SqliteDatabase.sqliteDatabase import furnitureCRUD
from flask import Flask, request
from ..config.logs import logger
from ..SqliteDatabase.get_csvFiles_and_existing_data import get_csv_files, get_exising_furniture


try:
    logger.info("Flask app is created successfully")
    app = Flask(__name__)
except Exception as e:
    logger.error("Error occurred while creating Flask app: %s", e)

try:
    logger.info("furnitureCRUD instance is created successfully")
    crud = furnitureCRUD()
except Exception as e:
    logger.error("Error occurred while creating furnitureCRUD instance: %s", e)


try:
    logger.info("Ingest route is defined successfully")
    files = get_csv_files()
    existing_furniture = get_exising_furniture()

    @app.route("/migrate", methods=["POST"])
    #migrate function to read the csv files and insert the data into the database
    def migrate():

        inserted = 0
        duplicated = 0

        for file in files:

            with open(file, encoding="utf-8") as f:

                reader = csv.DictReader(f)

                for row in reader:

                    furniture_key = (
                        row["furniture_name"].lower().strip(),
                        row["category"].lower().strip(),
                        row["material"].lower().strip(),
                        row["style"].lower().strip(),
                        row["product_image"].lower().strip(),
                        float(row["width"]),
                        float(row["height"]),
                        float(row["depth"]),
                        float(row["price"])
                    )
                    #check if the furniture already exists in the database, if it does, skip it
                    if furniture_key in existing_furniture:
                        duplicated += 1
                        continue

                    crud.create_furniture(
                        name=row["furniture_name"],
                        category=row["category"],
                        width=row["width"],
                        height=row["height"],
                        depth=row["depth"],
                        material=row["material"],
                        price=row["price"],
                        style=row["style"],
                        product_image=row["product_image"]
                    )
                    #add new furniture to the existing furniture set to avoid duplicates in the same ingestion process
                    existing_furniture.add(furniture_key)
                    inserted += 1
                

        return {
            "message": "Finished importing",
            "inserted in the database": inserted,
            "duplicated": duplicated
        }, 200
except Exception as e:
    logger.error("Error occurred while defining migrate route: %s", e)

try:
    logger.info("Ingest furniture route is defined successfully")
    #check types "Validation"
    #return message describes the problem 
    
    @app.route("/ingestFurniture", methods=["POST"])

    def ingest_furniture():
        data = request.get_json()
        crud.create_furniture(
            name=data["name"],
            category=data["category"],
            width=data["width"],
            height=data["height"],
            depth=data["depth"],
            material=data["material"],
            price=data["price"],
            style=data["style"],
            product_image=data["product_image"]
        )
        return {"message": "Furniture added successfully"}, 201
except Exception as e:
    logger.error("Error occurred while defining ingestFurniture route: %s", e)
#run server
try:
    logger.info("Flask app is running successfully")
    if __name__ == "__main__":
        app.run(debug=True)
except Exception as e:
    logger.error("Error occurred while running Flask app: %s", e)


