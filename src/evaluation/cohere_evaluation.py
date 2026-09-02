import asyncio
import numpy as np

from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
from src.LLM.LLM_providers.cohere_provider import CohereProvider
from src.config.settings import settings
from src.database.qdrant.connection import QdrantConnection
from src.database.qdrant.qdrant_repo import QdrantRepo

from src.Embeddings.normalize_material_column import (
    normalize_material,
    materials_match,
    normalize_category,
)

# ============================================================
# Configuration
# ============================================================

COLLECTION_NAME = "furniture-text-vector-db"

K_VALUES = [1, 3, 5, 10]

OUTPUT_FILE = "cohere_evaluation_results.txt"

DEBUG = False  # Disable terminal output


# ============================================================
# Test Queries
# ============================================================

TEST_QUERIES = [
    {
        "query": "Scandinavian wooden chair",
        "category": "chairs",
        "style": "Scandinavian",
        "material": "wood",
    },
    {
        "query": "Modern leather office chair",
        "category": "office-chairs",
        "style": "Modern",
        "material": "leather",
    },
    {
        "query": "Classic wooden dining table",
        "category": "dining-tables",
        "style": "Classic",
        "material": "wood",
    },
    {
        "query": "Modern wooden staff desk",
        "category": "staff-desk",
        "style": "Modern",
        "material": "wood",
    },
    {
        "query": "Industrial steel table",
        "category": "table",
        "style": "Industrial",
        "material": "steel",
    },
    {
        "query": "Modern wooden bed",
        "category": "beds",
        "style": "Modern",
        "material": "wood",
    },
    {
        "query": "Scandinavian wooden wardrobe",
        "category": "wardrobes-bedroom",
        "style": "Scandinavian",
        "material": "wood",
    },
    {
        "query": "Modern wooden office desk",
        "category": "office desks",
        "style": "Modern",
        "material": "wood",
    },
]


# ============================================================
# Basic Text Normalization
# ============================================================

def normalize_text(value):
    if value is None:
        return ""
    return str(value).lower().strip()


def normalize_style(value):
    if value is None:
        return ""
    return str(value).lower().strip().replace("-", " ").replace("_", " ")


# ============================================================
# Query Material Normalization
# ============================================================

def resolve_query_material(material):
    if not material:
        return ""
    normalized = normalize_material(material)
    return normalize_text(normalized)


# ============================================================
# Query Category Normalization
# ============================================================

def resolve_query_category(category):
    if not category:
        return ""
    return normalize_text(normalize_category(category))


# ============================================================
# Replace Material in Query
# ============================================================

def replace_material_in_query(query, requested_material, normalized_material):
    if not query or not requested_material or not normalized_material:
        return query

    import re
    pattern = re.compile(re.escape(requested_material), re.IGNORECASE)
    return pattern.sub(normalized_material, query, count=1)


# ============================================================
# Feature Matching
# ============================================================

def compare_retrieved_item_to_query(
    payload,
    wanted_category,
    wanted_style,
    wanted_material,
):
    retrieved_category = payload.get("normalized_category")
    if not retrieved_category:
        retrieved_category = payload.get("category", "")

    retrieved_style = payload.get("style", "")

    retrieved_material = payload.get("normalized_material")
    if not retrieved_material:
        retrieved_material = payload.get("material", "")

    query_category = resolve_query_category(wanted_category)
    query_style = normalize_style(wanted_style)
    query_material = resolve_query_material(wanted_material)

    item_category = resolve_query_category(retrieved_category)
    item_style = normalize_style(retrieved_style)

    category_requested = bool(query_category)
    if category_requested:
        category_match = (item_category == query_category)
    else:
        category_match = True

    style_requested = bool(query_style)
    if style_requested:
        style_match = (item_style == query_style)
    else:
        style_match = True

    material_requested = bool(query_material)
    if material_requested:
        material_match = materials_match(query_material, retrieved_material)
    else:
        material_match = True

    requested_feature_count = sum([
        category_requested,
        style_requested,
        material_requested,
    ])

    if requested_feature_count == 0:
        feature_score = 0.0
    else:
        matched_features = sum([
            category_match if category_requested else False,
            style_match if style_requested else False,
            material_match if material_requested else False,
        ])
        feature_score = matched_features / requested_feature_count

    return {
        "category_match": category_match,
        "style_match": style_match,
        "material_match": material_match,
        "matched_features": (
            int(category_match) if category_requested else 0
        ) + (
            int(style_match) if style_requested else 0
        ) + (
            int(material_match) if material_requested else 0
        ),
        "requested_features": requested_feature_count,
        "feature_score": feature_score,
        "query_category": query_category,
        "query_style": query_style,
        "query_material": query_material,
        "retrieved_category": item_category,
        "retrieved_style": item_style,
        "retrieved_material": retrieved_material,
    }


# ============================================================
# Feature Metrics
# ============================================================

def feature_precision_at_k(results, wanted_category, wanted_style, wanted_material, k):
    retrieved_at_k = results[:k]
    if not retrieved_at_k:
        return 0.0

    scores = []
    for result in retrieved_at_k:
        comparison = compare_retrieved_item_to_query(
            result.payload,
            wanted_category,
            wanted_style,
            wanted_material,
        )
        scores.append(comparison["feature_score"])

    return float(np.mean(scores))


def count_fully_relevant_database_items(
    furniture_items,
    wanted_category,
    wanted_style,
    wanted_material,
):
    count = 0
    for item in furniture_items:
        payload = {
            "category": getattr(item, "category", ""),
            "normalized_category": getattr(item, "normalized_category", ""),
            "style": getattr(item, "style", ""),
            "material": getattr(item, "material", ""),
            "normalized_material": getattr(item, "normalized_material", ""),
        }
        comparison = compare_retrieved_item_to_query(
            payload,
            wanted_category,
            wanted_style,
            wanted_material,
        )
        if comparison["feature_score"] == 1.0:
            count += 1
    return count


def feature_recall_at_k(
    results,
    furniture_items,
    wanted_category,
    wanted_style,
    wanted_material,
    k,
):
    total_relevant = count_fully_relevant_database_items(
        furniture_items,
        wanted_category,
        wanted_style,
        wanted_material,
    )

    if total_relevant == 0:
        return 0.0

    retrieved_at_k = results[:k]
    fully_relevant_retrieved = 0

    for result in retrieved_at_k:
        comparison = compare_retrieved_item_to_query(
            result.payload,
            wanted_category,
            wanted_style,
            wanted_material,
        )
        if comparison["feature_score"] == 1.0:
            fully_relevant_retrieved += 1

    return fully_relevant_retrieved / total_relevant


def feature_hit_at_k(results, wanted_category, wanted_style, wanted_material, k):
    retrieved_at_k = results[:k]
    for result in retrieved_at_k:
        comparison = compare_retrieved_item_to_query(
            result.payload,
            wanted_category,
            wanted_style,
            wanted_material,
        )
        if comparison["feature_score"] == 1.0:
            return 1.0
    return 0.0


# ============================================================
# Search Function
# ============================================================

async def search_query(query, embedder, repo, top_k):
    embedding_response = embedder.embed(query)
    query_embedding = embedding_response.embedding

    results = await repo.search_vectors(
        query_vector=query_embedding,
        top_k=top_k,
    )

    return results


# ============================================================
# Evaluate One Query
# ============================================================

async def evaluate_query(
    test_case,
    furniture_items,
    embedder,
    repo,
    file,
    all_precision,
    all_recall,
    all_hit,
    test_number,
):
    original_query = test_case["query"]
    wanted_category = test_case.get("category", "")
    wanted_style = test_case.get("style", "")
    wanted_material = test_case.get("material", "")

    normalized_category = resolve_query_category(wanted_category)
    normalized_style = normalize_style(wanted_style)
    normalized_material = resolve_query_material(wanted_material)

    search_query_text = original_query
    if wanted_material and normalized_material:
        search_query_text = replace_material_in_query(
            original_query,
            wanted_material,
            normalized_material,
        )

    # Write to file only
    file.write("\n" + "=" * 90 + "\n")
    file.write(f"TEST CASE {test_number}\n")
    file.write("=" * 90 + "\n")
    file.write(f"Original Query: {original_query}\n")
    file.write(f"Query Category: {wanted_category or 'None'}\n")
    file.write(f"Normalized Category: {normalized_category or 'None'}\n")
    file.write(f"Query Style: {wanted_style or 'None'}\n")
    file.write(f"Normalized Style: {normalized_style or 'None'}\n")
    file.write(f"Query Material: {wanted_material or 'None'}\n")
    file.write(f"Normalized Material: {normalized_material or 'None'}\n")
    file.write(f"Search Query: {search_query_text}\n")

    results = await search_query(
        query=search_query_text,
        embedder=embedder,
        repo=repo,
        top_k=max(K_VALUES),
    )

    file.write("\n" + "-" * 90 + "\n")
    file.write("FEATURE-BASED METRICS\n")
    file.write("-" * 90 + "\n")

    for k in K_VALUES:
        precision = feature_precision_at_k(
            results,
            wanted_category,
            wanted_style,
            wanted_material,
            k,
        )
        recall = feature_recall_at_k(
            results,
            furniture_items,
            wanted_category,
            wanted_style,
            wanted_material,
            k,
        )
        hit = feature_hit_at_k(
            results,
            wanted_category,
            wanted_style,
            wanted_material,
            k,
        )

        all_precision[k].append(precision)
        all_recall[k].append(recall)
        all_hit[k].append(hit)

        file.write(f"\nK = {k}\n")
        file.write(f"Feature Precision@{k}: {precision:.4f}\n")
        file.write(f"Feature Recall@{k}:    {recall:.4f}\n")
        file.write(f"Feature Hit@{k}:       {hit:.4f}\n")

    file.write("\n" + "-" * 90 + "\n")
    file.write("TOP RETRIEVED RESULTS\n")
    file.write("-" * 90 + "\n")

    for rank, result in enumerate(results, start=1):
        payload = result.payload

        comparison = compare_retrieved_item_to_query(
            payload,
            wanted_category,
            wanted_style,
            wanted_material,
        )

        item_id = payload.get("id", "N/A")
        name = payload.get("name", "N/A")
        category = payload.get("category", "N/A")
        normalized_category_item = payload.get("normalized_category", "")
        if not normalized_category_item:
            normalized_category_item = resolve_query_category(category)

        style = payload.get("style", "N/A")
        material = payload.get("material", "N/A")
        normalized_material_item = payload.get("normalized_material", "")
        if not normalized_material_item:
            normalized_material_item = resolve_query_material(material)

        score = comparison["feature_score"]
        fully_relevant = (score == 1.0)

        file.write(f"\nRank: {rank}\n")
        file.write(f"ID: {item_id}\n")
        file.write(f"Name: {name}\n")
        file.write(f"Category: {category}\n")
        file.write(f"Normalized Category: {normalized_category_item}\n")
        file.write(f"Style: {style}\n")
        file.write(f"Material: {material}\n")
        file.write(f"Normalized Material: {normalized_material_item}\n")
        file.write(f"Cosine Similarity: {result.score:.6f}\n")
        file.write(f"Category Match: {comparison['category_match']}\n")
        file.write(f"Style Match: {comparison['style_match']}\n")
        file.write(f"Material Match: {comparison['material_match']}\n")
        file.write(f"Matched Features: {comparison['matched_features']}/{comparison['requested_features']}\n")
        file.write(f"Feature Relevance Score: {score:.4f}\n")
        file.write(f"Fully Relevant: {fully_relevant}\n")


# ============================================================
# Main Evaluation
# ============================================================

async def evaluate():
    print("Loading furniture from SQLite...")
    crud = furnitureCRUD()
    furniture_items = crud.get_all_furniture()
    print(f"Loaded {len(furniture_items)} furniture items.")

    print("Connecting to Qdrant...")
    connection = QdrantConnection(host="localhost", port=6333)
    repo = QdrantRepo(client=connection.get_client(), collection_name=COLLECTION_NAME)
    print(f"Connected to collection: {COLLECTION_NAME}")

    print("Loading Cohere...")
    embedder = CohereProvider(api_key=settings.COHERE_API_KEY)
    print("Cohere loaded successfully.")

    all_precision = {k: [] for k in K_VALUES}
    all_recall = {k: [] for k in K_VALUES}
    all_hit = {k: [] for k in K_VALUES}

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        file.write("COHERE FEATURE-BASED FURNITURE SEARCH EVALUATION\n")
        file.write("=" * 90 + "\n\n")
        file.write(f"Collection: {COLLECTION_NAME}\n")
        file.write(f"K Values: {K_VALUES}\n")
        file.write(f"Number of Test Cases: {len(TEST_QUERIES)}\n")
        file.write(f"Total Furniture Items: {len(furniture_items)}\n\n")
        file.write("IMPORTANT:\n")
        file.write("Precision is calculated from the features of each retrieved item.\n")
        file.write("No relevant-ID list is used for Precision.\n\n")

        for test_number, test_case in enumerate(TEST_QUERIES, start=1):
            await evaluate_query(
                test_case=test_case,
                furniture_items=furniture_items,
                embedder=embedder,
                repo=repo,
                file=file,
                all_precision=all_precision,
                all_recall=all_recall,
                all_hit=all_hit,
                test_number=test_number,
            )

        file.write("\n\n" + "=" * 90 + "\n")
        file.write("FINAL COHERE EVALUATION\n")
        file.write("=" * 90 + "\n")

        for k in K_VALUES:
            avg_precision = float(np.mean(all_precision[k]))
            avg_recall = float(np.mean(all_recall[k]))
            avg_hit = float(np.mean(all_hit[k]))

            file.write("\n" + "-" * 90 + "\n")
            file.write(f"K = {k}\n")
            file.write(f"Average Feature Precision@{k}: {avg_precision:.4f}\n")
            file.write(f"Average Feature Recall@{k}: {avg_recall:.4f}\n")
            file.write(f"Average Feature Hit@{k}: {avg_hit:.4f}\n")

        file.write("\n" + "=" * 90 + "\n")
        file.write("END OF EVALUATION\n")
        file.write("=" * 90 + "\n")

    print(f"\nEvaluation completed.")
    print(f"Results saved to: {OUTPUT_FILE}")


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    asyncio.run(evaluate())