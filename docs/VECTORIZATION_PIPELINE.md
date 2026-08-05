# Furniture Vectorization Pipeline

Embeds furniture product images and stores them in Qdrant so the application can perform image similarity search. For a deeper technical explanation of SigLIP, embeddings, and Qdrant, see `PIPELINE.md`.

---

# What it does

The pipeline performs the following steps:

1. Reads all furniture items from `data/database/furniture.db`.
2. Processes only rows where `processed = False`.
3. Loads the corresponding product image from disk.
4. Generates a 768-dimensional image embedding using SigLIP.
5. Stores the embedding and payload metadata in a Qdrant collection.
6. Marks the furniture item as processed so it is skipped on future runs.

---

# Prerequisites

## 1. Install Docker Desktop

Download and install Docker Desktop.

After installation, verify Docker is working:

```bash
docker --version
```

---

## 2. Start a local Qdrant server

### Option A (Recommended): Docker Compose

Create a `docker-compose.yml` file:

```yaml
version: "3.9"

services:
  qdrant:
    image: qdrant/qdrant
    container_name: qdrant
    restart: unless-stopped
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - qdrant_storage:/qdrant/storage

volumes:
  qdrant_storage:
```

Start Qdrant:

```bash
docker compose up -d
```

---

### Option B: Docker Run

```bash
docker run -d \
  --name qdrant \
  -p 6333:6333 \
  -p 6334:6334 \
  -v qdrant_storage:/qdrant/storage \
  qdrant/qdrant
```

The Docker volume (`qdrant_storage`) stores all indexed vectors. Without it, deleting the container also deletes all indexed data.

---

## 3. Verify Qdrant is running

Open your browser:

```
http://localhost:6333/dashboard
```

You should see the Qdrant dashboard.

You can also verify the server is reachable:

```
http://localhost:6333
```

---

## 4. Install Python dependencies

```bash
pip install torch transformers sentencepiece pillow qdrant-client sqlalchemy
```

---

## 5. Product images

Product images must exist under:

```
data/raw/furniture data/database_images/
```

The filename stored in each row's `product_image` column must exactly match the image filename.

---

# Running the pipeline

From the project root:

```bash
python -m src.vectorization.furniture_index
```

The pipeline is safe to run multiple times.

Only furniture items whose `processed` field is `False` will be indexed.

---

## Force a complete re-index

If you:

- switch embedding models
- modify the payload
- delete the Qdrant collection

reset all rows first:

```python
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD

crud = furnitureCRUD()

for item in crud.get_all_furniture():
    crud.update_processed_status(item.id, False)
```

Then run the pipeline again.

---

# API Endpoint

The indexing pipeline can also be triggered through the Flask API.

Run the API:

```bash
python -m src.api.fur_index_pipeline_api
```

Then send a POST request:

```
POST http://localhost:5000/pipeline/furniture-index
```

This endpoint starts the indexing pipeline and returns a JSON response indicating whether indexing completed successfully.

---

# Classes used

| Class | File | Purpose | Key fields / methods |
|------|------|------|------|
| `furnitureCRUD` | `src/SqliteDatabase/sqliteDatabase.py` | Reads and updates SQLite furniture records | `get_all_furniture()`, `get_unprocessed_furniture()`, `get_furniture_by_id()`, `update_processed_status()`, `mark_as_processed()` |
| `furniture` | `src/SqliteDatabase/base.py` | SQLAlchemy ORM model representing the furniture table | `id`, `name`, `category`, `width`, `height`, `depth`, `material`, `price`, `style`, `processed`, `product_image` |
| `SigLIPEmbedder` | `src/models/siglip.py` | Generates image embeddings | `model`, `processor`, `device`, `model_name` |
| `QdrantConnection` | `src/database/qdrant/connection.py` | Creates the connection to Qdrant | `client`, `host`, `port` |
| `CollectionManager` | `src/database/qdrant/collection_manager.py` | Creates and manages collections | `create_collection()`, `collection_exists()`, `get_collection_info()` |
| `QdrantRepo` | `src/database/qdrant/qdrant_repo.py` | Stores and retrieves vectors | `add_vector()`, `retrieve_vector()`, `search_vectors()`, `_to_point_id()` |

---

# Payload

The payload is metadata stored alongside every vector in Qdrant.

Example:

```python
payload = {
    "name": item.name,
    "category": item.category,
    "width": item.width,
    "height": item.height,
    "depth": item.depth,
    "material": item.material,
    "price": item.price,
    "style": item.style,
    "product_image": item.product_image,
}
```

`QdrantRepo.add_vector()` automatically adds:

```python
"external_id": vector_id
```

which stores the original furniture ID.

The payload allows search results to immediately display information such as:

- furniture name
- category
- price
- dimensions
- material
- image filename

without querying SQLite again.

---

## Modifying the payload

Simply edit the `payload` dictionary in `furniture_index.py`.

Example:

```python
payload["processed"] = item.processed
```

No changes are required inside Qdrant because payloads are schemaless.

Changing the payload **does not require recreating the collection.**

If an item has already been indexed, mark it as unprocessed before running the pipeline again.

---

# Model input and output

## Input

The model receives only one input:

A PIL image:

```python
Image.open(path).convert("RGB")
```

No SQL fields such as name, category, price, or material are passed into the model.

---

## Processing

Inside `get_image_embedding()`:

1. The processor resizes the image to **224×224**.
2. Pixel values are normalized.
3. SigLIP generates image features.

---

## Output

The output is always:

```
768 floating-point numbers
```

represented as

```python
numpy.ndarray
```

with shape:

```python
(768,)
```

This vector is stored inside Qdrant.

---

# Pipeline architecture

```
SQLite Database
        │
        ▼
Furniture Index Pipeline
        │
        ▼
Load Product Image
        │
        ▼
SigLIP Embedding Model
        │
        ▼
768-Dimensional Vector
        │
        ▼
Qdrant Collection
        │
        ▼
Image Similarity Search
```

---

# Viewing indexed vectors

Open:

```
http://localhost:6333/dashboard
```

Select the collection:

```
furniture-test
```

You can inspect:

- total vectors
- payload
- vector IDs
- collection configuration
- indexing status

This is the easiest way to verify that the indexing pipeline completed successfully.

---

# Team workflow

The Qdrant database itself is **not committed to GitHub**.

Only the source code is version-controlled.

Each developer runs their own local Qdrant instance using Docker.

After cloning the repository:

1. Install Docker Desktop.
2. Start the Qdrant container.
3. Install Python dependencies.
4. Run the indexing pipeline.

The pipeline recreates all embeddings from:

- the SQLite database
- the product images

Since embeddings are deterministic, every developer will generate the same vector database.

In production, the application can instead connect to a shared remote Qdrant server simply by changing the connection configuration.

---

# Verifying the pipeline

You can verify indexing in two ways.

## Option 1 — Qdrant Dashboard

Open:

```
http://localhost:6333/dashboard
```

Open the `furniture-test` collection.

Confirm:

- vectors exist
- payload fields exist
- point count matches the indexed furniture

---

## Option 2 — Python

```python
info = await collection_manager.get_collection_info("furniture-test")
print(info.points_count)
```

The printed point count should equal the number of processed furniture items stored in Qdrant.