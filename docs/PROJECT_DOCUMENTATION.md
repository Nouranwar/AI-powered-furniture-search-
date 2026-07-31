# AI-Powered Furniture Search

## Project Overview

This repository implements an image-based furniture search system with the following capabilities:

- converting furniture images into dense vector embeddings using **CLIP** and **SigLIP**
- storing and querying metadata in a local SQLite database
- interfacing with a Qdrant vector database for semantic vector search
- supporting experimentation through Jupyter notebooks

The current codebase is organized to separate preprocessing, database handling, retrieval, and model inference logic.

## Architecture

### Core Components

1. `src/SqliteDatabase/`
   - `init_db.py`: defines a SQLAlchemy-backed `furniture` model and creates the local SQLite database.
   - `sqliteDatabase.py`: provides CRUD operations for furniture records.
   - `furniture.db`: the local SQLite database file created by running `init_db.py`.

2. `src/database/qdrant/`
   - `connection.py`: creates an asynchronous Qdrant client using `AsyncQdrantClient`.
   - `collection_manager.py`: manages collection lifecycle operations such as creation, deletion, and inspection.
   - `qdrant_repo.py`: implements the vector repository pattern for adding, searching, updating, retrieving, and deleting vectors.

3. `config/settings.py`
   - loads Qdrant configuration from environment variables via `pydantic-settings`.
   - expects a `.env` file with `QDRANT_URL` and `QDRANT_API_KEY`.

4. `notebooks/`
   - `data_preprocessing.ipynb`: main exploration notebook for image preprocessing, embedding extraction, and similarity evaluation.
   - `Embedding extractor.py`: helper notebook for embedding extraction utilities.
   - `image_similarity_search.py`: notebook that demonstrates similarity search logic.
   - `test_similarity.py`: notebooks for validating embedding extraction and similarity results.

## File Structure

```text
src/
  SqliteDatabase/
    base.py
    init_db.py
    sqliteDatabase.py
    furniture.db
  database/
    qdrant/
      connection.py
      collection_manager.py
      qdrant_repo.py
      __init__.py
    repositories/
      vector_repo.py
  api/                # placeholder for future API endpoints
  inference/          # placeholder for inference logic
  models/             # placeholder for model definitions
  preprocessing/      # placeholder for preprocessing utilities
  retrieval/          # placeholder for retrieval utilities
  training/           # placeholder for training-related code
  utils/              # placeholder for utility helpers
config/
  settings.py
notebooks/
  data_preprocessing.ipynb
  Embedding extractor.py
  image_similarity_search.py
  test_similarity.py
``` 

## Setup

### Dependencies

Install the Python requirements:

```bash
pip install -r requirements.txt
```

### Environment configuration

Create a `.env` file in the repository root with your Qdrant connection details:

```text
QDRANT_URL=<your-qdrant-url>
QDRANT_API_KEY=<your-qdrant-api-key>
```

### Recommended Python version

Use Python 3.10 or newer for compatibility with the notebook and package versions.

## Using the Project

### Running the notebook workflow

Open `notebooks/data_preprocessing.ipynb` in Jupyter Notebook or JupyterLab. This notebook:

- describes the dataset and goal
- defines an abstract image embedding interface
- implements CLIP and SigLIP embedding extractors
- compares embeddings and similarity results
- saves embedding outputs for later use

### Initializing the SQLite database

The SQLite schema is created when `src/SqliteDatabase/init_db.py` runs.

```bash
python src/SqliteDatabase/init_db.py
```

This creates `src/SqliteDatabase/furniture.db` and defines the `furniture` table.

### Managing furniture records

Use `src/SqliteDatabase/sqliteDatabase.py` to add, read, update, and delete furniture metadata.

Example:

```python
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD

crud = furnitureCRUD()
new_item = crud.create_furniture(
    name="Modern Sofa",
    category="Living Room",
    width=80,
    height=35,
    depth=30,
    material="Leather",
    price=999.99,
    style="Modern",
    processed=True,
    product_image="modern_sofa.jpg"
)
print(new_item.id, new_item.name)
```

### Qdrant vector search

The Qdrant integration is built for vector storage and search:

- `QdrantConnection` builds a client
- `CollectionManager` creates and inspects collections
- `QdrantRepo` adds vectors, queries nearest neighbors, updates vectors, and deletes them

Example:

```python
from src.database.qdrant.connection import QdrantConnection
from src.database.qdrant.collection_manager import CollectionManager
from src.database.qdrant.qdrant_repo import QdrantRepo

conn = QdrantConnection(url="<your-url>", api_key="<your-key>")
client = conn.get_client()
manager = CollectionManager(client)
repo = QdrantRepo(client, collection_name="furniture_vectors")
```

### Creating a Qdrant collection

```python
await manager.create_collection("furniture_vectors", vector_size=512)
```

### Adding a vector

```python
await repo.add_vector(
    vector_id="item-123",
    vector_data=[0.1, 0.2, ...],
    payload={"name": "Modern Sofa", "category": "Living Room"}
)
```

### Searching vectors

```python
results = await repo.search_vectors(query_vector=[...], top_k=5)
```

## Extension Points

### Add API endpoints

The `src/api/` folder is available for future REST or GraphQL endpoints. You can add a FastAPI application here to expose furniture search and retrieval.

### Add preprocessing utilities

`src/preprocessing/` and `src/retrieval/` are ready for dataset cleaning, feature extraction, and search pipeline logic.

### Add model or training code

`src/models/` and `src/training/` can be used to centralize model loading, fine-tuning, or custom architecture code.

## Notes

- The SQLite implementation currently assumes the `furniture` table and uses SQLAlchemy for ORM operations.
- The Qdrant integration uses async client methods and should run in an async environment.
- The repository currently relies on notebooks for the main embedding workflow.

## Recommended Next Steps

1. improve `src/api/` with a search endpoint
2. add unit tests under `tests/` for database and vector operations
3. create a reusable embedding pipeline in `src/inference/`
4. add a script or CLI for batch vector loading into Qdrant

---

For a more detailed architecture diagram or deployment instructions, add a `docs/ARCHITECTURE.md` file and expand the notebooks with reproducible scripts.