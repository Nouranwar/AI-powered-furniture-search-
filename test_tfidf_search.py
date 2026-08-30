import random
from collections import defaultdict

from src.retrieval.tfidf_retriever import FurnitureTFIDFRetriever
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD


K_VALUES = [1, 3, 5, 10]
N_PER_BUCKET = 4
MIN_GROUP_SIZE = 3
SEED = 42
OUTPUT_FILE = "tfidf_evaluation_results.txt"


# ============================================================
# Data loading
# ============================================================

def load_furniture():
    crud = furnitureCRUD()
    records = crud.get_all_furniture()
    return [
        (r.id, r.name, r.category, r.material, r.style)
        for r in records
        if r.category is not None and r.material is not None and r.style is not None
    ]


# ============================================================
# Stratified test case construction
# ============================================================

def build_stratified_test_cases(rows, n_per_bucket=N_PER_BUCKET, min_group_size=MIN_GROUP_SIZE, seed=SEED):
    groups = defaultdict(list)
    furniture_by_id = {}

    for item_id, name, category, material, style in rows:
        item_id = str(item_id)
        category, material, style = category.strip(), material.strip(), style.strip()
        key = (category.lower(), material.lower(), style.lower())
        groups[key].append(item_id)
        furniture_by_id[item_id] = {"name": name, "category": category, "material": material, "style": style}

    valid = [(k, v) for k, v in groups.items() if len(v) >= min_group_size]
    valid.sort(key=lambda kv: len(kv[1]))
    n = len(valid)

    buckets = {
        "small": valid[: n // 3],
        "medium": valid[n // 3: 2 * n // 3],
        "large": valid[2 * n // 3:],
    }

    rng = random.Random(seed)
    test_cases = []
    for bucket_name, bucket in buckets.items():
        sample = rng.sample(bucket, min(n_per_bucket, len(bucket)))
        for (category, material, style), ids in sample:
            test_cases.append({
                "bucket": bucket_name,
                "category": category, "material": material, "style": style,
                "relevant_ids": ids,
                "variants": build_query_variants(category, material, style),
            })
    return test_cases, furniture_by_id


def build_query_variants(category, material, style):
    return {
        "exact_metadata": f"{style} {material} {category}",
        "reworded": f"{style} {category} made of {material}",
        "sparse": f"a {style} {category}",
        "category_led": f"{category} in {style} style",
    }


# ============================================================
# Metrics
# ============================================================

def precision_at_k(retrieved_ids, relevant_ids, k):
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    return sum(i in relevant_ids for i in top) / len(top)


def recall_at_k(retrieved_ids, relevant_ids, k):
    if not relevant_ids:
        return 0.0
    top = retrieved_ids[:k]
    return sum(i in relevant_ids for i in top) / len(relevant_ids)


def hit_at_k(retrieved_ids, relevant_ids, k):
    top = retrieved_ids[:k]
    return float(any(i in relevant_ids for i in top))


def reciprocal_rank(retrieved_ids, relevant_ids):
    for rank, item_id in enumerate(retrieved_ids, start=1):
        if item_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def random_baseline_hit_rate(all_ids, test_cases, k_values, seed=SEED):
    rng = random.Random(seed)
    results = {k: [] for k in k_values}
    for case in test_cases:
        relevant = set(case["relevant_ids"])
        for k in k_values:
            sampled = rng.sample(all_ids, min(k, len(all_ids)))
            results[k].append(float(any(i in relevant for i in sampled)))
    return {k: sum(v) / len(v) for k, v in results.items()}


# ============================================================
# Evaluation
# ============================================================

def evaluate(retriever, rows, k_values=K_VALUES, output_file=OUTPUT_FILE):
    test_cases, furniture_by_id = build_stratified_test_cases(rows)
    all_ids = [str(r[0]) for r in rows]
    max_k = max(k_values)

    per_variant = defaultdict(lambda: {k: {"p": [], "r": [], "h": []} for k in k_values})
    mrr_per_variant = defaultdict(list)

    with open(output_file, "w", encoding="utf-8") as file:
        file.write("TF-IDF FURNITURE SEARCH EVALUATION\n")
        file.write("=" * 70 + "\n\n")
        file.write(f"Database Records: {len(rows)}\n")
        file.write(f"Test Cases: {len(test_cases)} (stratified: small/medium/large groups)\n")
        file.write(f"K Values: {k_values}\n")
        file.write("Relevance Definition: same category + material + style\n")

        for case_num, case in enumerate(test_cases, start=1):
            relevant_ids = set(case["relevant_ids"])
            file.write("\n\n" + "=" * 70 + f"\nTEST CASE {case_num} [{case['bucket']} group, {len(relevant_ids)} relevant]\n" + "=" * 70 + "\n")
            file.write(f"Category: {case['category']} | Material: {case['material']} | Style: {case['style']}\n")

            for variant_name, query in case["variants"].items():
                results = retriever.search(query, top_k=max_k)
                retrieved_ids = [str(r["id"]) for r in results]

                file.write(f"\n--- Variant: {variant_name} ---\n")
                file.write(f"Query: {query}\n")
                file.write(f"Retrieved: {retrieved_ids}\n")

                rr = reciprocal_rank(retrieved_ids, relevant_ids)
                mrr_per_variant[variant_name].append(rr)

                for k in k_values:
                    p = precision_at_k(retrieved_ids, relevant_ids, k)
                    r = recall_at_k(retrieved_ids, relevant_ids, k)
                    h = hit_at_k(retrieved_ids, relevant_ids, k)
                    per_variant[variant_name][k]["p"].append(p)
                    per_variant[variant_name][k]["r"].append(r)
                    per_variant[variant_name][k]["h"].append(h)
                    file.write(f"K={k}  Precision={p:.4f}  Recall={r:.4f}  Hit={h:.4f}\n")
                file.write(f"Reciprocal Rank: {rr:.4f}\n")

        baseline = random_baseline_hit_rate(all_ids, test_cases, k_values)

        file.write("\n\n" + "=" * 70 + "\nFINAL SUMMARY (by query phrasing)\n" + "=" * 70 + "\n")
        summary = {}
        for variant_name, k_data in per_variant.items():
            file.write(f"\n--- {variant_name} ---\n")
            file.write(f"MRR: {sum(mrr_per_variant[variant_name]) / len(mrr_per_variant[variant_name]):.4f}\n")
            summary[variant_name] = {}
            for k in k_values:
                avg_p = sum(k_data[k]["p"]) / len(k_data[k]["p"])
                avg_r = sum(k_data[k]["r"]) / len(k_data[k]["r"])
                avg_h = sum(k_data[k]["h"]) / len(k_data[k]["h"])
                summary[variant_name][k] = {"precision": avg_p, "recall": avg_r, "hit": avg_h}
                file.write(f"K={k}  Precision={avg_p:.4f}  Recall={avg_r:.4f}  Hit={avg_h:.4f}  (random baseline Hit={baseline[k]:.4f})\n")

        file.write("\n" + "=" * 70 + "\nEND OF EVALUATION\n" + "=" * 70 + "\n")

    return summary, baseline


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    retriever = FurnitureTFIDFRetriever()
    mode = input("Type 'search' for interactive queries, or 'eval' to run metrics: ").strip().lower()

    if mode == "eval":
        print("Loading furniture database...")
        rows = load_furniture()
        print(f"Loaded {len(rows)} furniture records.")
        summary, baseline = evaluate(retriever, rows)
        print(f"\nEvaluation completed. Results saved to: {OUTPUT_FILE}")
        for variant_name, k_data in summary.items():
            print(f"\n{variant_name}:")
            for k, m in k_data.items():
                print(f"  K={k}  Precision={m['precision']:.4f}  Recall={m['recall']:.4f}  Hit={m['hit']:.4f}  (baseline={baseline[k]:.4f})")
    else:
        while True:
            query = input("\nEnter furniture search query (or 'q' to quit): ")
            if query.lower() == "q":
                break
            results = retriever.search(query, top_k=10)
            if not results:
                print("No results.")
                continue
            for r in results:
                print(f"{r['tfidf_score']:.4f}  {r['name']} | {r['category']} | {r['material']} | {r['style']}")



# from src.retrieval.tfidf_retriever import FurnitureTFIDFRetriever
# from src.retrieval.text_evaluation import evaluate_text_retrieval
# from src.SqliteDatabase.sqliteDatabase import furnitureCRUD

# if __name__ == "__main__":
#     retriever = FurnitureTFIDFRetriever()

#     user_input = input("try 'search' for queries or 'eval' to display metrics: ").strip().lower()

#     if user_input == "eval":
#         crud = furnitureCRUD()
#         records = crud.get_all_furniture()
#         evaluate_text_retrieval(retriever, records, k_vals=[10])
#     else:
#         while True:
#             query = input("\ntry furniture search (or 'q' to quit): ")
#             if query.lower() == "q":
#                 break
#             results = retriever.search(query, top_k=10)
#             if not results:
#                 print("No results.")
#                 continue
#             for r in results:
#                 print(f"{r['tfidf_score']:.4f}  {r['name']} | {r['category']} | {r['material']} | {r['style']}")

# # from collections import defaultdict

# # from src.retrieval.tfidf_retriever import FurnitureTFIDFRetriever
# # from src.SqliteDatabase.sqliteDatabase import furnitureCRUD


# # # ============================================================
# # # Configuration
# # # ============================================================

# # OUTPUT_FILE = "tfidf_evaluation_results.txt"
# # NUMBER_OF_TEST_CASES = 10
# # K_VALUES = [1, 3, 5, 10]


# # # ============================================================
# # # Load Database
# # # ============================================================

# # def load_furniture():
# #     crud = furnitureCRUD()
# #     records = crud.get_all_furniture()

# #     rows = []

# #     for record in records:
# #         if (
# #             record.category is not None
# #             and record.material is not None
# #             and record.style is not None
# #         ):
# #             rows.append(
# #                 (
# #                     record.id,
# #                     record.name,
# #                     record.category,
# #                     record.material,
# #                     record.style,
# #                 )
# #             )

# #     return rows


# # # ============================================================
# # # Build Test Cases
# # # ============================================================

# # def build_test_cases(rows):
# #     groups = defaultdict(list)
# #     furniture_by_id = {}

# #     for row in rows:
# #         item_id, name, category, material, style = row

# #         item_id = str(item_id)
# #         category = category.strip()
# #         material = material.strip()
# #         style = style.strip()

# #         groups[
# #             (category.lower(), material.lower(), style.lower())
# #         ].append(item_id)

# #         furniture_by_id[item_id] = {
# #             "name": name,
# #             "category": category,
# #             "material": material,
# #             "style": style,
# #         }

# #     # Prefer groups with enough items to make Recall@10 meaningful.
# #     candidates = [
# #         key
# #         for key, ids in groups.items()
# #         if len(ids) >= 3
# #     ]

# #     # Sort by number of matching items so results are deterministic.
# #     candidates.sort(
# #         key=lambda key: len(groups[key]),
# #         reverse=True,
# #     )

# #     test_cases = []

# #     for category, material, style in candidates:
# #         relevant_ids = groups[
# #             (category, material, style)
# #         ]

# #         query = f"{style} {material} {category}"

# #         test_cases.append(
# #             {
# #                 "query": query,
# #                 "category": category,
# #                 "material": material,
# #                 "style": style,
# #                 "relevant_ids": relevant_ids,
# #             }
# #         )

# #         if len(test_cases) >= NUMBER_OF_TEST_CASES:
# #             break

# #     return test_cases, furniture_by_id


# # # ============================================================
# # # Metrics
# # # ============================================================

# # def precision_at_k(retrieved_ids, relevant_ids, k):
# #     retrieved_at_k = retrieved_ids[:k]

# #     if not retrieved_at_k:
# #         return 0.0

# #     relevant_count = sum(
# #         item_id in relevant_ids
# #         for item_id in retrieved_at_k
# #     )

# #     return relevant_count / len(retrieved_at_k)


# # def recall_at_k(retrieved_ids, relevant_ids, k):
# #     if not relevant_ids:
# #         return 0.0

# #     retrieved_at_k = retrieved_ids[:k]

# #     relevant_count = sum(
# #         item_id in relevant_ids
# #         for item_id in retrieved_at_k
# #     )

# #     return relevant_count / len(relevant_ids)


# # def hit_at_k(retrieved_ids, relevant_ids, k):
# #     retrieved_at_k = retrieved_ids[:k]

# #     return float(
# #         any(
# #             item_id in relevant_ids
# #             for item_id in retrieved_at_k
# #         )
# #     )


# # # ============================================================
# # # Main Evaluation
# # # ============================================================

# # def evaluate():
# #     print("Loading furniture database...")

# #     rows = load_furniture()

# #     print(f"Loaded {len(rows)} furniture records.")

# #     test_cases, furniture_by_id = build_test_cases(rows)

# #     print(f"Generated {len(test_cases)} test cases.")

# #     retriever = FurnitureTFIDFRetriever()

# #     all_precision = {
# #         k: []
# #         for k in K_VALUES
# #     }

# #     all_recall = {
# #         k: []
# #         for k in K_VALUES
# #     }

# #     all_hit = {
# #         k: []
# #         for k in K_VALUES
# #     }

# #     with open(
# #         OUTPUT_FILE,
# #         "w",
# #         encoding="utf-8",
# #     ) as file:

# #         file.write(
# #             "TF-IDF FURNITURE SEARCH EVALUATION\n"
# #         )

# #         file.write(
# #             "=" * 70 + "\n\n"
# #         )

# #         file.write(
# #             f"Database Records: {len(rows)}\n"
# #         )

# #         file.write(
# #             f"Test Cases: {len(test_cases)}\n"
# #         )

# #         file.write(
# #             f"K Values: {K_VALUES}\n"
# #         )

# #         file.write(
# #             "\nRelevance Definition:\n"
# #         )

# #         file.write(
# #             "Same category + same material + same style\n"
# #         )

# #         # ====================================================
# #         # Test Cases
# #         # ====================================================

# #         for test_number, test_case in enumerate(
# #             test_cases,
# #             start=1,
# #         ):
# #             query = test_case["query"]

# #             relevant_ids = set(
# #                 test_case["relevant_ids"]
# #             )

# #             file.write(
# #                 "\n\n"
# #                 + "=" * 70
# #                 + "\n"
# #             )

# #             file.write(
# #                 f"TEST CASE {test_number}\n"
# #             )

# #             file.write(
# #                 "=" * 70
# #                 + "\n"
# #             )

# #             file.write(
# #                 f"Query: {query}\n"
# #             )

# #             file.write(
# #                 f"Category: {test_case['category']}\n"
# #             )

# #             file.write(
# #                 f"Material: {test_case['material']}\n"
# #             )

# #             file.write(
# #                 f"Style: {test_case['style']}\n"
# #             )

# #             file.write(
# #                 f"Number of Relevant Items: "
# #                 f"{len(relevant_ids)}\n"
# #             )

# #             file.write(
# #                 f"Relevant IDs: "
# #                 f"{sorted(relevant_ids)}\n"
# #             )

# #             # ------------------------------------------------
# #             # Search
# #             # ------------------------------------------------

# #             max_k = max(K_VALUES)

# #             results = retriever.search(
# #                 query,
# #                 top_k=max_k,
# #             )

# #             retrieved_ids = [
# #                 str(result["id"])
# #                 for result in results
# #             ]

# #             file.write(
# #                 "\nRetrieved IDs:\n"
# #             )

# #             file.write(
# #                 f"{retrieved_ids}\n"
# #             )

# #             # ------------------------------------------------
# #             # Metrics
# #             # ------------------------------------------------

# #             file.write(
# #                 "\n"
# #                 + "-" * 70
# #                 + "\n"
# #             )

# #             file.write(
# #                 "METRICS\n"
# #             )

# #             file.write(
# #                 "-" * 70
# #                 + "\n"
# #             )

# #             for k in K_VALUES:
# #                 precision = precision_at_k(
# #                     retrieved_ids,
# #                     relevant_ids,
# #                     k,
# #                 )

# #                 recall = recall_at_k(
# #                     retrieved_ids,
# #                     relevant_ids,
# #                     k,
# #                 )

# #                 hit = hit_at_k(
# #                     retrieved_ids,
# #                     relevant_ids,
# #                     k,
# #                 )

# #                 all_precision[k].append(precision)
# #                 all_recall[k].append(recall)
# #                 all_hit[k].append(hit)

# #                 relevant_retrieved = [
# #                     item_id
# #                     for item_id in retrieved_ids[:k]
# #                     if item_id in relevant_ids
# #                 ]

# #                 file.write(
# #                     f"\nK = {k}\n"
# #                 )

# #                 file.write(
# #                     f"Precision@{k}: {precision:.4f}\n"
# #                 )

# #                 file.write(
# #                     f"Recall@{k}:    {recall:.4f}\n"
# #                 )

# #                 file.write(
# #                     f"Hit@{k}:       {hit:.4f}\n"
# #                 )

# #                 file.write(
# #                     f"Relevant Retrieved: "
# #                     f"{relevant_retrieved}\n"
# #                 )

# #             # ------------------------------------------------
# #             # Detailed Results
# #             # ------------------------------------------------

# #             file.write(
# #                 "\n"
# #                 + "-" * 70
# #                 + "\n"
# #             )

# #             file.write(
# #                 "TOP RETRIEVED RESULTS\n"
# #             )

# #             file.write(
# #                 "-" * 70
# #                 + "\n"
# #             )

# #             for rank, result in enumerate(
# #                 results,
# #                 start=1,
# #             ):
# #                 item_id = str(result["id"])

# #                 database_item = furniture_by_id.get(
# #                     item_id,
# #                     {},
# #                 )

# #                 is_relevant = (
# #                     item_id in relevant_ids
# #                 )

# #                 file.write(
# #                     f"\nRank: {rank}\n"
# #                 )

# #                 file.write(
# #                     f"ID: {item_id}\n"
# #                 )

# #                 file.write(
# #                     f"Name: "
# #                     f"{database_item.get('name', 'N/A')}\n"
# #                 )

# #                 file.write(
# #                     f"Category: "
# #                     f"{database_item.get('category', 'N/A')}\n"
# #                 )

# #                 file.write(
# #                     f"Material: "
# #                     f"{database_item.get('material', 'N/A')}\n"
# #                 )

# #                 file.write(
# #                     f"Style: "
# #                     f"{database_item.get('style', 'N/A')}\n"
# #                 )

# #                 file.write(
# #                     f"TF-IDF Score: "
# #                     f"{result.get('tfidf_score', 0.0):.4f}\n"
# #                 )

# #                 file.write(
# #                     f"Relevant: "
# #                     f"{is_relevant}\n"
# #                 )

# #         # ====================================================
# #         # Final Evaluation
# #         # ====================================================

# #         file.write(
# #             "\n\n"
# #             + "=" * 70
# #             + "\n"
# #         )

# #         file.write(
# #             "FINAL TF-IDF EVALUATION\n"
# #         )

# #         file.write(
# #             "=" * 70
# #             + "\n"
# #         )

# #         for k in K_VALUES:
# #             avg_precision = (
# #                 sum(all_precision[k])
# #                 / len(all_precision[k])
# #             )

# #             avg_recall = (
# #                 sum(all_recall[k])
# #                 / len(all_recall[k])
# #             )

# #             avg_hit = (
# #                 sum(all_hit[k])
# #                 / len(all_hit[k])
# #             )

# #             file.write(
# #                 "\n"
# #                 + "-" * 70
# #                 + "\n"
# #             )

# #             file.write(
# #                 f"K = {k}\n"
# #             )

# #             file.write(
# #                 f"Average Precision@{k}: "
# #                 f"{avg_precision:.4f}\n"
# #             )

# #             file.write(
# #                 f"Average Recall@{k}:    "
# #                 f"{avg_recall:.4f}\n"
# #             )

# #             file.write(
# #                 f"Average Hit@{k}:       "
# #                 f"{avg_hit:.4f}\n"
# #             )

# #         file.write(
# #             "\n"
# #             + "=" * 70
# #             + "\n"
# #         )

# #         file.write(
# #             "END OF EVALUATION\n"
# #         )

# #         file.write(
# #             "=" * 70
# #             + "\n"
# #         )

# #     print("\nEvaluation completed successfully.")
# #     print(f"Results saved to: {OUTPUT_FILE}")


# # if __name__ == "__main__":
# #     evaluate()