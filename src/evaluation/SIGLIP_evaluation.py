import asyncio
import numpy as np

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
# Test Cases
# ============================================================
# IMPORTANT:
# relevant_ids must be the IDs that are actually relevant
# to each query in your database.

TEST_CASES = [
    {
        "query": "Scandinavian wooden chair",
        "relevant_ids": ["922", "923", "926", "929", "937"]
    },
    {
        "query": "minimalist wooden office desk",
        "relevant_ids": ["12", "13"]
    },
    {
        "query": "industrial metal chair",
        "relevant_ids": ["1014", "1016"]
    },
    {
        "query": "modern wooden coffee table",
        "relevant_ids": ["839", "845", "852", "854", "908"]
    },
    {
        "query": "modern metal coffee table",
        "relevant_ids": ["676", "678", "745", "796", "804"]
    },
    {
        "query": "minimalist wooden bed",
        "relevant_ids": ["225", "240", "241", "242", "243"]
    },
    {
        "query": "Scandinavian wooden coffee table",
        "relevant_ids": ["631", "632", "633", "636", "640"]
    },
    {
        "query": "minimalist leather sofa",
        "relevant_ids": ["1281"]
    },
    {
        "query": "modern office desk",
        "relevant_ids": ["1", "2", "3", "4", "5"]
    },
    {
        "query": "classic dining table",
        "relevant_ids": ["1052", "1059", "1723", "1729", "1734"]
    }
]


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
            f"{len(TEST_CASES)}\n\n"
        )

        # ====================================================
        # Run Test Cases
        # ====================================================

        for test_number, test_case in enumerate(
            TEST_CASES,
            start=1
        ):

            query = test_case["query"]

            relevant_ids = {
                str(item_id)
                for item_id in test_case["relevant_ids"]
            }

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
                f"Relevant IDs: "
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
                    f"Relevant Retrieved: "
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
            f"{len(TEST_CASES)}\n"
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