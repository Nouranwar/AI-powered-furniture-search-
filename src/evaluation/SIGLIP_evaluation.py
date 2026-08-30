import asyncio
import numpy as np

from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
from src.models.siglip import SigLIPEmbedder
from src.database.qdrant.connection import QdrantConnection
from src.database.qdrant.qdrant_repo import QdrantRepo


# ============================================================
# Configuration
# ============================================================

COLLECTION_NAME = "SIGLIP embeddings"

K_VALUES = [1, 3, 5, 10]

OUTPUT_FILE = "siglip_evaluation_results.txt"


# ============================================================
# Test Queries
# ============================================================
# Instead of hand-typing relevant_ids for every query (slow, and
# goes stale the moment the catalog changes), each query just
# states which category / style / normalized_material it expects.
# build_ground_truth() below scans the live SQLite table and
# computes the actual relevant_ids fresh on every run, using the
# normalized_material column you already built.
#
# Leave a field as None/omit it to not filter on it (e.g. "Modern
# office desk" doesn't care about material).

TEST_QUERIES = [
    {
        "query": "Scandinavian wooden chair",
        "category": "chair",
        "style": "scandinavian",
        "material": "wood",
    },
    {
        "query": "Minimalist wooden office desk",
        "category": "desk",
        "style": "minimalist",
        "material": "wood",
    },
    {
        "query": "Industrial metal chair",
        "category": "chair",
        "style": "industrial",
        "material": "metal",
    },
    {
        "query": "Modern metal coffee table",
        "category": "coffee table",
        "style": "modern",
        "material": "metal",
    },
    {
        "query": "Modern wooden coffee table",
        "category": "coffee table",
        "style": "modern",
        "material": "wood",
    },
    {
        "query": "Scandinavian wooden coffee table",
        "category": "coffee table",
        "style": "scandinavian",
        "material": "wood",
    },
    {
        "query": "Minimalist leather sofa",
        "category": "sofa",
        "style": "minimalist",
        "material": "leather",
    },
    {
        "query": "Modern office desk",
        "category": "desk",
        "style": "modern",
        "material": None,
    },
    {
        "query": "Classic dining table",
        "category": "dining table",
        "style": "classic",
        "material": None,
    },
    {
        "query": "Scandinavian office chair",
        "category": "chair",
        "style": "scandinavian",
        "material": None,
    },
]


# ============================================================
# Ground Truth Builder
# ============================================================

def build_ground_truth(furniture_items, test_queries):
    """
    For each test query, walk the full furniture table once and
    collect every item whose category / style / normalized_material
    match what the query expects.

    - category / style: case-insensitive substring match, so
      "coffee table" matches a category field of "Coffee Table".
    - material: exact match against one of the comma-separated
      tokens in normalized_material (e.g. "wood" matches
      "wood, metal" but not "leather").

    Returns a list of {"query": ..., "relevant_ids": set(...)} in
    the same order as test_queries, ready to feed into evaluate().
    """

    ground_truth = []

    for test in test_queries:

        wanted_category = (test.get("category") or "").lower().strip()
        wanted_style = (test.get("style") or "").lower().strip()
        wanted_material = (test.get("material") or "").lower().strip()

        relevant_ids = set()

        for item in furniture_items:

            category = (item.category or "").lower()
            style = (item.style or "").lower()
            normalized_material = (item.normalized_material or "").lower()
            material_tokens = [
                token.strip()
                for token in normalized_material.split(",")
            ]

            if wanted_category and wanted_category not in category:
                continue

            if wanted_style and wanted_style not in style:
                continue

            if wanted_material and wanted_material not in material_tokens:
                continue

            relevant_ids.add(str(item.id))

        ground_truth.append({
            "query": test["query"],
            "relevant_ids": relevant_ids,
        })

    return ground_truth


# ============================================================
# Search Function
# ============================================================

async def search_query(
    query: str,
    embedder: SigLIPEmbedder,
    repo: QdrantRepo,
    top_k: int
):
    """
    Convert the query into a SigLIP text embedding
    and search for the most similar furniture vectors
    in Qdrant.
    """

    query_embedding = embedder.get_text_embedding(query)

    results = await repo.search_vectors(
        query_vector=query_embedding,
        top_k=top_k
    )

    return results


# ============================================================
# Precision@K
# ============================================================

def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int
) -> float:

    retrieved_at_k = retrieved_ids[:k]

    if not retrieved_at_k:
        return 0.0

    relevant_count = sum(
        item_id in relevant_ids
        for item_id in retrieved_at_k
    )

    return relevant_count / len(retrieved_at_k)


# ============================================================
# Recall@K
# ============================================================

def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int
) -> float:

    if not relevant_ids:
        return 0.0

    retrieved_at_k = retrieved_ids[:k]

    relevant_count = sum(
        item_id in relevant_ids
        for item_id in retrieved_at_k
    )

    return relevant_count / len(relevant_ids)


# ============================================================
# Hit@K
# ============================================================

def hit_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int
) -> float:

    retrieved_at_k = retrieved_ids[:k]

    return float(
        any(
            item_id in relevant_ids
            for item_id in retrieved_at_k
        )
    )


# ============================================================
# Main Evaluation
# ============================================================

async def evaluate():

    # --------------------------------------------------------
    # Load furniture from SQLite and build ground truth
    # --------------------------------------------------------

    crud = furnitureCRUD()
    furniture_items = crud.get_all_furniture()

    ground_truth = build_ground_truth(
        furniture_items,
        TEST_QUERIES
    )

    for test_case in ground_truth:
        if not test_case["relevant_ids"]:
            print(
                f"WARNING: query '{test_case['query']}' matched "
                f"0 items in the database -- check the category/"
                f"style/material filters for that query."
            )

    # --------------------------------------------------------
    # Connect to Qdrant
    # --------------------------------------------------------

    connection = QdrantConnection(
        host="localhost",
        port=6333
    )

    repo = QdrantRepo(
        client=connection.get_client(),
        collection_name=COLLECTION_NAME
    )

    # --------------------------------------------------------
    # Load SigLIP
    # --------------------------------------------------------

    embedder = SigLIPEmbedder()

    # --------------------------------------------------------
    # Store metrics for all test cases
    # --------------------------------------------------------

    all_precision = {
        k: []
        for k in K_VALUES
    }

    all_recall = {
        k: []
        for k in K_VALUES
    }

    all_hit = {
        k: []
        for k in K_VALUES
    }

    # --------------------------------------------------------
    # Open output file
    # --------------------------------------------------------

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "SIGLIP FURNITURE SEARCH EVALUATION\n"
        )

        file.write(
            "=" * 70 + "\n\n"
        )

        file.write(
            f"Collection: {COLLECTION_NAME}\n"
        )

        file.write(
            f"K Values: {K_VALUES}\n"
        )

        file.write(
            f"Number of Test Cases: "
            f"{len(ground_truth)}\n\n"
        )

        # ====================================================
        # Run Test Cases
        # ====================================================

        for test_number, test_case in enumerate(
            ground_truth,
            start=1
        ):

            query = test_case["query"]
            relevant_ids = test_case["relevant_ids"]

            # ------------------------------------------------
            # Test Case Header
            # ------------------------------------------------

            file.write(
                "\n"
                + "=" * 70
                + "\n"
            )

            file.write(
                f"TEST CASE {test_number}\n"
            )

            file.write(
                "=" * 70
                + "\n"
            )

            file.write(
                f"Query: {query}\n"
            )

            file.write(
                f"Relevant IDs in DB ({len(relevant_ids)} total): "
                f"{sorted(relevant_ids)}\n"
            )

            # ------------------------------------------------
            # Search
            # ------------------------------------------------

            max_k = max(K_VALUES)

            results = await search_query(
                query=query,
                embedder=embedder,
                repo=repo,
                top_k=max_k
            )

            retrieved_ids = [
                str(result.payload["id"])
                for result in results
            ]

            file.write(
                f"\nRetrieved IDs:\n"
                f"{retrieved_ids}\n"
            )

            # ------------------------------------------------
            # Metrics
            # ------------------------------------------------

            file.write(
                "\n"
                + "-" * 70
                + "\n"
            )

            file.write(
                "METRICS\n"
            )

            file.write(
                "-" * 70
                + "\n"
            )

            for k in K_VALUES:

                precision = precision_at_k(
                    retrieved_ids,
                    relevant_ids,
                    k
                )

                recall = recall_at_k(
                    retrieved_ids,
                    relevant_ids,
                    k
                )

                hit = hit_at_k(
                    retrieved_ids,
                    relevant_ids,
                    k
                )

                # Store metrics
                all_precision[k].append(
                    precision
                )

                all_recall[k].append(
                    recall
                )

                all_hit[k].append(
                    hit
                )

                # Find relevant results
                retrieved_at_k = retrieved_ids[:k]

                relevant_retrieved = [
                    item_id
                    for item_id in retrieved_at_k
                    if item_id in relevant_ids
                ]

                file.write(
                    f"\nK = {k}\n"
                )

                file.write(
                    f"Precision@{k}: "
                    f"{precision:.4f}\n"
                )

                file.write(
                    f"Recall@{k}:    "
                    f"{recall:.4f}\n"
                )

                file.write(
                    f"Hit@{k}:       "
                    f"{hit:.4f}\n"
                )

                file.write(
                    f"Items returned that were relevant "
                    f"({len(relevant_retrieved)} of "
                    f"{len(retrieved_at_k)} retrieved): "
                    f"{relevant_retrieved}\n"
                )

            # ------------------------------------------------
            # Detailed Results
            # ------------------------------------------------

            file.write(
                "\n"
                + "-" * 70
                + "\n"
            )

            file.write(
                "TOP RETRIEVED RESULTS\n"
            )

            file.write(
                "-" * 70
                + "\n"
            )

            for rank, result in enumerate(
                results,
                start=1
            ):

                payload = result.payload

                item_id = str(
                    payload["id"]
                )

                is_relevant = (
                    item_id in relevant_ids
                )

                file.write(
                    f"\nRank: {rank}\n"
                )

                file.write(
                    f"ID: {payload['id']}\n"
                )

                file.write(
                    f"Name: {payload['name']}\n"
                )

                file.write(
                    f"Category: "
                    f"{payload['category']}\n"
                )

                file.write(
                    f"Style: "
                    f"{payload['style']}\n"
                )

                file.write(
                    f"Material: "
                    f"{payload['material']}\n"
                )

                file.write(
                    f"Price: "
                    f"{payload.get('price', 'N/A')}\n"
                )

                file.write(
                    f"Similarity Score: "
                    f"{result.score:.4f}\n"
                )

                file.write(
                    f"Relevant: "
                    f"{is_relevant}\n"
                )

        # ====================================================
        # Final Evaluation
        # ====================================================

        file.write(
            "\n\n"
            + "=" * 70
            + "\n"
        )

        file.write(
            "FINAL SIGLIP EVALUATION\n"
        )

        file.write(
            "=" * 70
            + "\n"
        )

        file.write(
            f"\nTotal Test Cases: "
            f"{len(ground_truth)}\n"
        )

        # ----------------------------------------------------
        # Overall metrics
        # ----------------------------------------------------

        for k in K_VALUES:

            avg_precision = np.mean(
                all_precision[k]
            )

            avg_recall = np.mean(
                all_recall[k]
            )

            avg_hit = np.mean(
                all_hit[k]
            )

            file.write(
                "\n"
                + "-" * 70
                + "\n"
            )

            file.write(
                f"K = {k}\n"
            )

            file.write(
                f"Average Precision@{k}: "
                f"{avg_precision:.4f}\n"
            )

            file.write(
                f"Average Recall@{k}:    "
                f"{avg_recall:.4f}\n"
            )

            file.write(
                f"Average Hit@{k}:       "
                f"{avg_hit:.4f}\n"
            )

        file.write(
            "\n"
            + "=" * 70
            + "\n"
        )

        file.write(
            "END OF EVALUATION\n"
        )

        file.write(
            "=" * 70
            + "\n"
        )

    # --------------------------------------------------------
    # Only print this to terminal
    # --------------------------------------------------------

    print(
        "\nEvaluation completed successfully."
    )

    print(
        f"Results saved to: {OUTPUT_FILE}"
    )


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    asyncio.run(evaluate())