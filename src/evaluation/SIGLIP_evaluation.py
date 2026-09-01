import asyncio
import numpy as np

from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
from src.models.siglip import SigLIPEmbedder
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

COLLECTION_NAME = "SIGLIP embeddings"

K_VALUES = [1, 3, 5, 10]

OUTPUT_FILE = "siglip_evaluation_results.txt"

DEBUG = True


# ============================================================
# Test Queries
# ============================================================
#
# The query contains the features that we want to evaluate:
#
#   category
#   style
#   material
#
# IMPORTANT:
# These are NOT relevant IDs.
# Precision is calculated by comparing every retrieved item's
# features with these requested features.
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
    """
    Normalize style only for comparison.
    """

    if value is None:
        return ""

    return (
        str(value)
        .lower()
        .strip()
        .replace("-", " ")
        .replace("_", " ")
    )


# ============================================================
# Query Material Normalization
# ============================================================

def resolve_query_material(material):
    """
    Convert the material requested by the user/test case into
    its canonical material group.

    Examples:

        steel -> metal
        iron  -> metal
        oak   -> wood
        MDF   -> wood
    """

    if not material:
        return ""

    normalized = normalize_material(material)

    return normalize_text(normalized)


# ============================================================
# Query Category Normalization
# ============================================================

def resolve_query_category(category):
    """
    Convert the requested category into its canonical group.

    Examples:

        chairs          -> chair
        office-chairs   -> chair
        sofa-and-armchair -> sofa
        office desks    -> desk
    """

    if not category:
        return ""

    return normalize_text(
        normalize_category(category)
    )


# ============================================================
# Replace Material in Query
# ============================================================

def replace_material_in_query(
    query,
    requested_material,
    normalized_material,
):
    """
    Replace the material phrase in the query with its
    normalized material group.

    Example:

        Modern steel table
        ->
        Modern metal table
    """

    if not query:
        return query

    if not requested_material:
        return query

    if not normalized_material:
        return query

    import re

    pattern = re.compile(
        re.escape(requested_material),
        re.IGNORECASE
    )

    return pattern.sub(
        normalized_material,
        query,
        count=1
    )


# ============================================================
# Feature Matching
# ============================================================

def compare_retrieved_item_to_query(
    payload,
    wanted_category,
    wanted_style,
    wanted_material,
):
    """
    Compare ONE retrieved furniture item against the requested
    query features.

    No ID is used.

    Every requested feature contributes equally.

    Example:

        Query:
            classic wood chair

        Retrieved item:
            category = chair
            style    = classic
            material = wood

        Result:

            category_match = 1
            style_match    = 1
            material_match = 1

            feature_score = 3 / 3 = 1.0

    Another example:

        Retrieved:
            category = chair
            style    = modern
            material = wood

            feature_score = 2 / 3 = 0.6667
    """

    # --------------------------------------------------------
    # Retrieved features
    # --------------------------------------------------------

    retrieved_category = payload.get(
        "normalized_category"
    )

    if not retrieved_category:
        retrieved_category = payload.get(
            "category",
            ""
        )

    retrieved_style = payload.get(
        "style",
        ""
    )

    retrieved_material = payload.get(
        "normalized_material"
    )

    if not retrieved_material:
        retrieved_material = payload.get(
            "material",
            ""
        )

    # --------------------------------------------------------
    # Normalize query features
    # --------------------------------------------------------

    query_category = resolve_query_category(
        wanted_category
    )

    query_style = normalize_style(
        wanted_style
    )

    query_material = resolve_query_material(
        wanted_material
    )

    # --------------------------------------------------------
    # Normalize retrieved features
    # --------------------------------------------------------

    item_category = resolve_query_category(
        retrieved_category
    )

    item_style = normalize_style(
        retrieved_style
    )

    # --------------------------------------------------------
    # Compare category
    # --------------------------------------------------------

    category_requested = bool(
        query_category
    )

    if category_requested:

        category_match = (
            item_category == query_category
        )

    else:

        category_match = True

    # --------------------------------------------------------
    # Compare style
    # --------------------------------------------------------

    style_requested = bool(
        query_style
    )

    if style_requested:

        style_match = (
            item_style == query_style
        )

    else:

        style_match = True

    # --------------------------------------------------------
    # Compare material
    # --------------------------------------------------------

    material_requested = bool(
        query_material
    )

    if material_requested:

        material_match = materials_match(
            query_material,
            retrieved_material
        )

    else:

        material_match = True

    # --------------------------------------------------------
    # Requested feature count
    # --------------------------------------------------------

    requested_feature_count = sum(
        [
            category_requested,
            style_requested,
            material_requested,
        ]
    )

    # If the query has no structured features,
    # there is nothing to compare.
    if requested_feature_count == 0:

        feature_score = 0.0

    else:

        matched_features = sum(
            [
                category_match
                if category_requested
                else False,

                style_match
                if style_requested
                else False,

                material_match
                if material_requested
                else False,
            ]
        )

        feature_score = (
            matched_features
            /
            requested_feature_count
        )

    return {
        "category_match": category_match,
        "style_match": style_match,
        "material_match": material_match,
        "matched_features": (
            int(category_match)
            if category_requested
            else 0
        )
        + (
            int(style_match)
            if style_requested
            else 0
        )
        + (
            int(material_match)
            if material_requested
            else 0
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
# Feature Precision@K
# ============================================================

def feature_precision_at_k(
    results,
    wanted_category,
    wanted_style,
    wanted_material,
    k,
):
    """
    FEATURE-BASED PRECISION@K.

    This is NOT ID-based precision.

    For every retrieved item:

        feature_score =
            matching requested features
            ---------------------------
            requested features

    Then:

        Feature Precision@K =
            average feature score
            of top K retrieved items

    Example:

        top 5 scores:

            1.00
            0.67
            1.00
            0.33
            0.67

        Feature Precision@5 =
            (1 + .67 + 1 + .33 + .67) / 5
            = 0.734
    """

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

        scores.append(
            comparison["feature_score"]
        )

    return float(
        np.mean(scores)
    )


# ============================================================
# Count Fully Relevant Database Items
# ============================================================

def count_fully_relevant_database_items(
    furniture_items,
    wanted_category,
    wanted_style,
    wanted_material,
):
    """
    Count database items that match ALL requested features.

    IDs are NOT used for the matching decision.

    This is used only to calculate a conventional
    feature-based Recall@K.
    """

    count = 0

    for item in furniture_items:

        payload = {
            "category": getattr(
                item,
                "category",
                ""
            ),

            "normalized_category": getattr(
                item,
                "normalized_category",
                ""
            ),

            "style": getattr(
                item,
                "style",
                ""
            ),

            "material": getattr(
                item,
                "material",
                ""
            ),

            "normalized_material": getattr(
                item,
                "normalized_material",
                ""
            ),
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


# ============================================================
# Feature Recall@K
# ============================================================

def feature_recall_at_k(
    results,
    furniture_items,
    wanted_category,
    wanted_style,
    wanted_material,
    k,
):
    """
    Feature-based Recall@K.

    Numerator:
        Number of top-K retrieved items matching ALL
        requested features.

    Denominator:
        Number of database items matching ALL requested
        features.

    No IDs are used to determine whether an item is relevant.
    """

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

    return (
        fully_relevant_retrieved
        /
        total_relevant
    )


# ============================================================
# Feature Hit@K
# ============================================================

def feature_hit_at_k(
    results,
    wanted_category,
    wanted_style,
    wanted_material,
    k,
):
    """
    Hit@K = 1 if at least one retrieved item matches ALL
    requested features.
    """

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

async def search_query(
    query,
    embedder,
    repo,
    top_k,
):
    """
    Create the SigLIP text embedding and search Qdrant.
    """

    query_embedding = embedder.get_text_embedding(
        query
    )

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
    """
    Evaluate one test query.
    """

    original_query = test_case["query"]

    wanted_category = test_case.get(
        "category",
        ""
    )

    wanted_style = test_case.get(
        "style",
        ""
    )

    wanted_material = test_case.get(
        "material",
        ""
    )

    # --------------------------------------------------------
    # Normalize query features
    # --------------------------------------------------------

    normalized_category = resolve_query_category(
        wanted_category
    )

    normalized_style = normalize_style(
        wanted_style
    )

    normalized_material = resolve_query_material(
        wanted_material
    )

    # --------------------------------------------------------
    # Normalize material inside the actual SigLIP query
    # --------------------------------------------------------

    search_query_text = original_query

    if (
        wanted_material
        and normalized_material
    ):

        search_query_text = (
            replace_material_in_query(
                original_query,
                wanted_material,
                normalized_material,
            )
        )

    # --------------------------------------------------------
    # Print query information
    # --------------------------------------------------------

    print()
    print("=" * 90)
    print(
        f"TEST CASE {test_number}"
    )
    print("=" * 90)

    print(
        f"Original Query: {original_query}"
    )

    print(
        f"Query Category: {wanted_category or 'None'}"
    )

    print(
        f"Normalized Category: "
        f"{normalized_category or 'None'}"
    )

    print(
        f"Query Style: {wanted_style or 'None'}"
    )

    print(
        f"Normalized Style: "
        f"{normalized_style or 'None'}"
    )

    print(
        f"Query Material: "
        f"{wanted_material or 'None'}"
    )

    print(
        f"Normalized Material: "
        f"{normalized_material or 'None'}"
    )

    print(
        f"Search Query: {search_query_text}"
    )

    # --------------------------------------------------------
    # Write query information
    # --------------------------------------------------------

    file.write(
        "\n"
        + "=" * 90
        + "\n"
    )

    file.write(
        f"TEST CASE {test_number}\n"
    )

    file.write(
        "=" * 90
        + "\n"
    )

    file.write(
        f"Original Query: {original_query}\n"
    )

    file.write(
        f"Query Category: "
        f"{wanted_category or 'None'}\n"
    )

    file.write(
        f"Normalized Category: "
        f"{normalized_category or 'None'}\n"
    )

    file.write(
        f"Query Style: "
        f"{wanted_style or 'None'}\n"
    )

    file.write(
        f"Normalized Style: "
        f"{normalized_style or 'None'}\n"
    )

    file.write(
        f"Query Material: "
        f"{wanted_material or 'None'}\n"
    )

    file.write(
        f"Normalized Material: "
        f"{normalized_material or 'None'}\n"
    )

    file.write(
        f"Search Query: "
        f"{search_query_text}\n"
    )

    # --------------------------------------------------------
    # Search
    # --------------------------------------------------------

    results = await search_query(
        query=search_query_text,
        embedder=embedder,
        repo=repo,
        top_k=max(K_VALUES),
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    file.write(
        "\n"
        + "-" * 90
        + "\n"
    )

    file.write(
        "FEATURE-BASED METRICS\n"
    )

    file.write(
        "-" * 90
        + "\n"
    )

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

        all_precision[k].append(
            precision
        )

        all_recall[k].append(
            recall
        )

        all_hit[k].append(
            hit
        )

        file.write(
            f"\nK = {k}\n"
        )

        file.write(
            f"Feature Precision@{k}: "
            f"{precision:.4f}\n"
        )

        file.write(
            f"Feature Recall@{k}:    "
            f"{recall:.4f}\n"
        )

        file.write(
            f"Feature Hit@{k}:       "
            f"{hit:.4f}\n"
        )

        print()
        print(
            f"K = {k}"
        )

        print(
            f"Feature Precision@{k}: "
            f"{precision:.4f}"
        )

        print(
            f"Feature Recall@{k}:    "
            f"{recall:.4f}"
        )

        print(
            f"Feature Hit@{k}:       "
            f"{hit:.4f}"
        )

    # --------------------------------------------------------
    # Detailed retrieved results
    # --------------------------------------------------------

    file.write(
        "\n"
        + "-" * 90
        + "\n"
    )

    file.write(
        "TOP RETRIEVED RESULTS\n"
    )

    file.write(
        "-" * 90
        + "\n"
    )

    print()
    print(
        "-" * 90
    )
    print(
        "TOP RETRIEVED RESULTS"
    )
    print(
        "-" * 90
    )

    for rank, result in enumerate(
        results,
        start=1,
    ):

        payload = result.payload

        comparison = compare_retrieved_item_to_query(
            payload,
            wanted_category,
            wanted_style,
            wanted_material,
        )

        item_id = payload.get(
            "id",
            "N/A"
        )

        name = payload.get(
            "name",
            "N/A"
        )

        category = payload.get(
            "category",
            "N/A"
        )

        normalized_category_item = payload.get(
            "normalized_category",
            ""
        )

        if not normalized_category_item:
            normalized_category_item = (
                resolve_query_category(category)
            )

        style = payload.get(
            "style",
            "N/A"
        )

        material = payload.get(
            "material",
            "N/A"
        )

        normalized_material_item = payload.get(
            "normalized_material",
            ""
        )

        if not normalized_material_item:
            normalized_material_item = (
                resolve_query_material(material)
            )

        score = comparison["feature_score"]

        fully_relevant = (
            score == 1.0
        )

        file.write(
            f"\nRank: {rank}\n"
        )

        file.write(
            f"ID: {item_id}\n"
        )

        file.write(
            f"Name: {name}\n"
        )

        file.write(
            f"Category: {category}\n"
        )

        file.write(
            f"Normalized Category: "
            f"{normalized_category_item}\n"
        )

        file.write(
            f"Style: {style}\n"
        )

        file.write(
            f"Material: {material}\n"
        )

        file.write(
            f"Normalized Material: "
            f"{normalized_material_item}\n"
        )

        file.write(
            f"Similarity Score: "
            f"{result.score:.4f}\n"
        )

        file.write(
            f"Category Match: "
            f"{comparison['category_match']}\n"
        )

        file.write(
            f"Style Match: "
            f"{comparison['style_match']}\n"
        )

        file.write(
            f"Material Match: "
            f"{comparison['material_match']}\n"
        )

        file.write(
            f"Matched Features: "
            f"{comparison['matched_features']}/"
            f"{comparison['requested_features']}\n"
        )

        file.write(
            f"Feature Relevance Score: "
            f"{score:.4f}\n"
        )

        file.write(
            f"Fully Relevant: "
            f"{fully_relevant}\n"
        )

        # ----------------------------------------------------
        # Terminal output
        # ----------------------------------------------------

        if DEBUG:

            print(
                f"\nRank {rank}"
            )

            print(
                f"ID: {item_id}"
            )

            print(
                f"Name: {name}"
            )

            print(
                f"Category: {category}"
            )

            print(
                f"Normalized Category: "
                f"{normalized_category_item}"
            )

            print(
                f"Style: {style}"
            )

            print(
                f"Material: {material}"
            )

            print(
                f"Normalized Material: "
                f"{normalized_material_item}"
            )

            print(
                f"Similarity: "
                f"{result.score:.4f}"
            )

            print(
                f"Category Match: "
                f"{comparison['category_match']}"
            )

            print(
                f"Style Match: "
                f"{comparison['style_match']}"
            )

            print(
                f"Material Match: "
                f"{comparison['material_match']}"
            )

            print(
                f"Feature Score: "
                f"{score:.4f} "
                f"({comparison['matched_features']}/"
                f"{comparison['requested_features']})"
            )

            print(
                f"Fully Relevant: "
                f"{fully_relevant}"
            )


# ============================================================
# Main Evaluation
# ============================================================

async def evaluate():

    # ========================================================
    # Load Furniture
    # ========================================================

    print(
        "\nLoading furniture from SQLite..."
    )

    crud = furnitureCRUD()

    furniture_items = (
        crud.get_all_furniture()
    )

    print(
        f"Loaded {len(furniture_items)} furniture items."
    )

    # ========================================================
    # Connect to Qdrant
    # ========================================================

    print(
        "\nConnecting to Qdrant..."
    )

    connection = QdrantConnection(
        host="localhost",
        port=6333,
    )

    repo = QdrantRepo(
        client=connection.get_client(),
        collection_name=COLLECTION_NAME,
    )

    print(
        f"Connected to collection: "
        f"{COLLECTION_NAME}"
    )

    # ========================================================
    # Load SigLIP
    # ========================================================

    print(
        "\nLoading SigLIP..."
    )

    embedder = SigLIPEmbedder()

    print(
        "SigLIP loaded successfully."
    )

    # ========================================================
    # Metric Storage
    # ========================================================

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

    # ========================================================
    # Output File
    # ========================================================

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "SIGLIP FEATURE-BASED "
            "FURNITURE SEARCH EVALUATION\n"
        )

        file.write(
            "=" * 90
            + "\n\n"
        )

        file.write(
            f"Collection: "
            f"{COLLECTION_NAME}\n"
        )

        file.write(
            f"K Values: "
            f"{K_VALUES}\n"
        )

        file.write(
            f"Number of Test Cases: "
            f"{len(TEST_QUERIES)}\n"
        )

        file.write(
            f"Total Furniture Items: "
            f"{len(furniture_items)}\n\n"
        )

        file.write(
            "IMPORTANT:\n"
        )

        file.write(
            "Precision is calculated from the "
            "features of each retrieved item.\n"
        )

        file.write(
            "No relevant-ID list is used for Precision.\n\n"
        )

        # ====================================================
        # Evaluate every test case
        # ====================================================

        for test_number, test_case in enumerate(
            TEST_QUERIES,
            start=1,
        ):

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

        # ====================================================
        # Final Evaluation
        # ====================================================

        file.write(
            "\n\n"
            + "=" * 90
            + "\n"
        )

        file.write(
            "FINAL SIGLIP EVALUATION\n"
        )

        file.write(
            "=" * 90
            + "\n"
        )

        # ====================================================
        # Overall Metrics
        # ====================================================

        for k in K_VALUES:

            avg_precision = float(
                np.mean(
                    all_precision[k]
                )
            )

            avg_recall = float(
                np.mean(
                    all_recall[k]
                )
            )

            avg_hit = float(
                np.mean(
                    all_hit[k]
                )
            )

            file.write(
                "\n"
                + "-" * 90
                + "\n"
            )

            file.write(
                f"K = {k}\n"
            )

            file.write(
                f"Average Feature Precision@{k}: "
                f"{avg_precision:.4f}\n"
            )

            file.write(
                f"Average Feature Recall@{k}: "
                f"{avg_recall:.4f}\n"
            )

            file.write(
                f"Average Feature Hit@{k}: "
                f"{avg_hit:.4f}\n"
            )

        file.write(
            "\n"
            + "=" * 90
            + "\n"
        )

        file.write(
            "END OF EVALUATION\n"
        )

        file.write(
            "=" * 90
            + "\n"
        )

    # ========================================================
    # Final Terminal Results
    # ========================================================

    print()
    print("=" * 90)
    print(
        "FINAL FEATURE-BASED RESULTS"
    )
    print("=" * 90)

    for k in K_VALUES:

        avg_precision = float(
            np.mean(
                all_precision[k]
            )
        )

        avg_recall = float(
            np.mean(
                all_recall[k]
            )
        )

        avg_hit = float(
            np.mean(
                all_hit[k]
            )
        )

        print(
            f"\nK = {k}"
        )

        print(
            f"Average Feature Precision@{k}: "
            f"{avg_precision:.4f}"
        )

        print(
            f"Average Feature Recall@{k}: "
            f"{avg_recall:.4f}"
        )

        print(
            f"Average Feature Hit@{k}: "
            f"{avg_hit:.4f}"
        )

    print()
    print(
        f"Evaluation completed."
    )

    print(
        f"Results saved to: "
        f"{OUTPUT_FILE}"
    )


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    asyncio.run(
        evaluate()
    )
