import asyncio
import io
import os

from dotenv import load_dotenv
from flask import Blueprint, current_app, jsonify, request
from PIL import Image, UnidentifiedImageError

load_dotenv()


update_and_delete_route = Blueprint("update_and_delete_route",__name__)


# Folder where the actual product images live
# Resolves to:
# <project_root>/data/raw/furniture data/database_images
_PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

STORAGE_DIR = os.path.join(
    _PROJECT_ROOT,
    "data",
    "raw",
    "furniture data",
    "database_images",
)

os.makedirs(STORAGE_DIR, exist_ok=True)


ALLOWED_EXTENSIONS = {"png","jpg","jpeg","webp","bmp","jfif"}


def allowed_file(filename: str) -> bool:
    return ("." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS )


def save_uploaded_file(file, image_bytes: bytes) -> str:
    """Saves the image to disk and returns the filename."""
    saved_path = os.path.join(STORAGE_DIR,file.filename)

    with open(saved_path, "wb") as f:
        f.write(image_bytes)

    return file.filename


def parse_float(value):
    if value in (None, ""):
        return None

    try:
        return float(value)

    except ValueError:
        return None


def item_to_dict(item):
    return {
        "id": item.id,
        "name": item.name,
        "category": item.category,
        "width": item.width,
        "height": item.height,
        "depth": item.depth,
        "material": item.material,
        "price": item.price,
        "style": item.style,
        "processed": item.processed,
        "product_image": item.product_image,
    }


# GET ALL ITEMS

@update_and_delete_route.route("/items",methods=["GET"])
def get_all_items():

    crud = current_app.config["CRUD"]

    items = crud.get_all_furniture()

    return jsonify({
        "items": [item_to_dict(item) for item in items]
    })


# GET ITEM

@update_and_delete_route.route("/items/<int:item_id>",methods=["GET"])
def get_item(item_id):

    crud = current_app.config["CRUD"]

    item = crud.get_furniture_by_id(item_id)

    if item is None:
        return jsonify({
            "error": "Item not found"
        })

    return jsonify({
        "item": item_to_dict(item)
    })


# UPDATE ITEM DATA

@update_and_delete_route.route("/items/<int:item_id>/data",methods=["PATCH"])
def update_item_data(item_id):

    crud = current_app.config["CRUD"]

    fields = {
        "name": request.form.get("name"),
        "category": request.form.get("category"),
        "material": request.form.get("material"),
        "style": request.form.get("style"),
        "width": parse_float(
            request.form.get("width")
        ),
        "height": parse_float(
            request.form.get("height")
        ),
        "depth": parse_float(
            request.form.get("depth")
        ),
        "price": parse_float(
            request.form.get("price")
        ),
    }

    fields = {
        key: value for key, value in fields.items() if value is not None
    }

    item = crud.update_furniture(item_id,**fields,)

    if item is None:
        return jsonify({
            "error": "Item not found"
        })

    return jsonify({
        "message": "Data updated successfully",
        "item": item_to_dict(item),
    })


# UPDATE ITEM IMAGE

@update_and_delete_route.route("/items/<int:item_id>/image",methods=["PUT"])
def update_item_image(item_id):

    crud = current_app.config["CRUD"]
    embedder = current_app.config["MODEL"]
    vector_repo = current_app.config["QDRANT_REPO"]

    if "file" not in request.files:
        return jsonify({
            "error": "No file provided"
        })

    file = request.files["file"]

    image_bytes = file.read()

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    except (UnidentifiedImageError, OSError):
        return jsonify({
            "error": "Invalid image file"
        })

    # Check if the item exists
    item = crud.get_furniture_by_id(item_id)

    if item is None:
        return jsonify({
            "error": "Item not found"
        })

    # Save the new image
    saved_filename = save_uploaded_file(file,image_bytes)

    try:
        # Compute the embedding
        embedding = embedder.get_image_embedding(image)

        # Update SQLite
        crud.update_furniture(item_id,product_image=saved_filename,processed=False)

        # Update the vector in Qdrant
        asyncio.run(
            vector_repo.update_vector(str(item_id),embedding.tolist(),{"name": item.name})
        )

        # Mark the item as processed
        updated_item = crud.update_furniture(item_id,processed=True)

        return jsonify({
            "message": (
                "Image and embedding "
                "updated successfully"
            ),
            "item": item_to_dict(updated_item),
        })

    except Exception as exc:  # noqa: BLE001
        return jsonify({
            "error": str(exc)
        })


# DELETE ITEM

@update_and_delete_route.route("/items/<int:item_id>",methods=["DELETE"])
def delete_item(item_id):

    crud = current_app.config["CRUD"]
    vector_repo = current_app.config["QDRANT_REPO"]

    # Retrieve the item from SQLite
    item = crud.get_furniture_by_id(item_id)

    if item is None:
        return jsonify({
            "error": "Item not found"
        })

    # Delete the vector from Qdrant
    try:
        asyncio.run(
            vector_repo.delete_vector(
                str(item_id)
            )
        )

    except Exception as exc:  # noqa: BLE001
        return jsonify({
            "error": (
                "Failed to delete vector: "
                f"{exc}"
            )
        })

    # Delete the item from SQLite
    if not crud.delete_furniture(item_id):
        return jsonify({
            "error": (
                "Failed to delete item "
                "from the database"
            )
        })

    return jsonify({
        "message": "Item deleted successfully"
    })