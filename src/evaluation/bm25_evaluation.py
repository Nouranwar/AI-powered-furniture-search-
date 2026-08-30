import numpy as np

from src.retrieval.bm25_retriever import FurnitureBM25Retriever


# ============================================================
# Configuration
# ============================================================

K_VALUES = [1, 3, 5, 10]

OUTPUT_FILE = "bm25_evaluation_results.txt"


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

def raw_search(
    retriever: FurnitureBM25Retriever,
    query: str,
    top_k: int
) -> list[dict]:
    """
    Search BM25 directly, bypassing the NLP pipeline / zero-shot
    classifier. Safe to use for evaluation because all test-case
    queries are known-relevant furniture queries.

    Tokenisation mirrors record_to_string(): lowercase + whitespace
    split only — NO stemming, because the corpus was built the same
    way and BM25 requires exact token matches.
    """

    query_tokens = query.lower().split()

    scores = retriever.bm25.get_scores(query_tokens)

    valid_results = [
        (record, score)
        for record, score in zip(retriever.records, scores)
        if score > 0
    ]

    valid_results.sort(key=lambda x: x[1], reverse=True)
    top = valid_results[:top_k]

    return [
        {
            "id": record.id,
            "name": record.name,
            "category": record.category,
            "material": record.material,
            "style": record.style,
            "price": record.price,
            "bm25_score": round(float(score), 4),
        }
        for record, score in top
    ]


def evaluate():

    # --------------------------------------------------------
    # Build BM25 index  (no NLP pipeline / classifier loaded)
    # --------------------------------------------------------

    retriever = FurnitureBM25Retriever.__new__(FurnitureBM25Retriever)
    from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
    retriever.crud = furnitureCRUD()
    retriever.build_index()

    print(f"[INFO] BM25 index built: {len(retriever.records)} furniture records loaded.")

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
            "BM25 FURNITURE SEARCH EVALUATION\n"
        )

        file.write(
            "=" * 70 + "\n\n"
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

            results = raw_search(
                retriever=retriever,
                query=query,
                top_k=max_k
            )

            retrieved_ids = [
                str(result["id"])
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

                item_id = str(result["id"])

                is_relevant = (
                    item_id in relevant_ids
                )

                file.write(
                    f"\nRank: {rank}\n"
                )

                file.write(
                    f"ID: {result['id']}\n"
                )

                file.write(
                    f"Name: {result['name']}\n"
                )

                file.write(
                    f"Category: "
                    f"{result['category']}\n"
                )

                file.write(
                    f"Style: "
                    f"{result['style']}\n"
                )

                file.write(
                    f"Material: "
                    f"{result['material']}\n"
                )

                file.write(
                    f"Price: "
                    f"{result.get('price', 'N/A')}\n"
                )

                file.write(
                    f"BM25 Score: "
                    f"{result['bm25_score']:.4f}\n"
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
            "FINAL BM25 EVALUATION\n"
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
    evaluate()
