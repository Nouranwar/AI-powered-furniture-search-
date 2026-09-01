import sqlite3
import re
import os


# ============================================================
# Database Path
# ============================================================

curr_dir_data = os.path.dirname(
    os.path.abspath(__file__)
)

src_dir_data = os.path.dirname(
    curr_dir_data
)

main_dir = os.path.dirname(
    src_dir_data
)

data_dir = os.path.join(
    main_dir,
    "data"
)

db = os.path.join(
    data_dir,
    "database"
)

DATABASE_PATH = os.path.join(
    db,
    "furniture.db"
)


# ============================================================
# Normalize Material
# ============================================================

def normalize_material(material):
    """
    Normalize furniture materials into canonical categories.

    Examples:

        MDF                  -> wood
        MDF wood             -> wood
        Beechwood            -> wood
        Natural beech wood   -> wood
        Steel                -> metal
        Iron                 -> metal

    Composite materials:

        Iron + MDF wood      -> metal, wood
        Glass + MDF          -> glass, wood
    """

    if not material:
        return ""

    text = str(material).lower().strip()

    # --------------------------------------------------------
    # Normalize separators
    # --------------------------------------------------------

    text = text.replace("-", " ")
    text = text.replace("_", " ")
    text = text.replace("/", " ")
    text = text.replace("\\", " ")

    # --------------------------------------------------------
    # Remove duplicate spaces
    # --------------------------------------------------------

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    normalized = set()

    # ========================================================
    # WOOD
    # ========================================================

    wood_terms = [
        "mdf wood",
        "spanish mdf wood",
        "spanish mdf",
        "mdf",

        "wooden",
        "wood",

        "beechwood",
        "beech wood",
        "beech",

        "natural beechwood",
        "natural beech",
        "natural wood",

        "red beech wood",
        "red beech",

        "pinewood",
        "pine wood",

        "teak",

        "plywood",
        "korean plywood",

        "chipboard",
        "particle board",
        "compressed wood",

        "blockboard",

        "swedish wood",

        "oak",
        "oakwood",
        "walnut",
        "mahogany",
        "cedar",
        "birch",
        "maple",
        "rubberwood",
        "acacia",
        "rattan",
        "bamboo",
        "cane",
    ]

    # ========================================================
    # METAL
    # ========================================================

    metal_terms = [
        "stainless steel",
        "carbon steel",
        "steel",
        "iron",
        "metal",
        "metallic",
        "aluminum",
        "aluminium",
    ]

    # ========================================================
    # LEATHER
    # ========================================================

    leather_terms = [
        "artificial leather",
        "genuine leather",
        "pu leather",
        "leather",
    ]

    # ========================================================
    # GLASS
    # ========================================================

    glass_terms = [
        "glass",
    ]

    # ========================================================
    # FABRIC
    # ========================================================

    fabric_terms = [
        "fabric",
        "velvet",
        "velour",
        "linen",
        "textile",
        "sponge",
        "mesh",
    ]

    # ========================================================
    # PLASTIC
    # ========================================================

    plastic_terms = [
        "plastic",
    ]

    # ========================================================
    # Material Groups
    # ========================================================

    groups = [
        (wood_terms, "wood"),
        (metal_terms, "metal"),
        (leather_terms, "leather"),
        (glass_terms, "glass"),
        (fabric_terms, "fabric"),
        (plastic_terms, "plastic"),
    ]

    # ========================================================
    # Check groups
    # ========================================================

    for terms, canonical_name in groups:

        for term in sorted(
            terms,
            key=len,
            reverse=True
        ):

            pattern = (
                r"\b"
                + re.escape(term)
                + r"\b"
            )

            if re.search(
                pattern,
                text
            ):
                normalized.add(
                    canonical_name
                )

    # ========================================================
    # Unknown Material
    # ========================================================

    if not normalized:
        return text

    # ========================================================
    # Consistent Order
    # ========================================================

    order = [
        "wood",
        "metal",
        "glass",
        "leather",
        "fabric",
        "plastic",
    ]

    return ", ".join(
        material
        for material in order
        if material in normalized
    )


# ============================================================
# Normalize Category
# ============================================================

def normalize_category(category):
    """
    Normalize furniture categories into canonical categories.

    Examples:

        chairs
            -> chair

        office-chairs
            -> chair

        office chair
            -> chair

        sofa-and-armchair
            -> sofa

        sofas
            -> sofa

        dining-tables
            -> table

        coffee-tables
            -> table

        office desks
            -> desk

        staff-desk
            -> desk

        beds
            -> bed

        wardrobes-bedroom
            -> wardrobe
    """

    if not category:
        return ""

    text = str(category).lower().strip()

    # --------------------------------------------------------
    # Normalize separators
    # --------------------------------------------------------

    text = text.replace("-", " ")
    text = text.replace("_", " ")
    text = text.replace("/", " ")
    text = text.replace("\\", " ")

    # --------------------------------------------------------
    # Remove duplicate spaces
    # --------------------------------------------------------

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # ========================================================
    # IMPORTANT:
    #
    # More specific categories MUST come before general
    # categories.
    #
    # For example:
    #
    # "sofa bed"
    #
    # must be checked before:
    #
    # "sofa"
    # ========================================================

    category_groups = [

        # ----------------------------------------------------
        # Sofa Bed
        # ----------------------------------------------------

        (
            [
                "sofa beds",
                "sofa bed",
                "sleeper sofas",
                "sleeper sofa",
            ],
            "sofa bed"
        ),

        # ----------------------------------------------------
        # Sofa
        # ----------------------------------------------------

        (
            [
                "sofa and armchair",
                "sofa and armchairs",
                "sofa and chair",

                "sectional sofas",
                "sectional sofa",

                "corner sofas",
                "corner sofa",

                "l shaped sofa",
                "l shape sofa",

                "sofas",
                "sofa",

                "couches",
                "couch",
            ],
            "sofa"
        ),

        # ----------------------------------------------------
        # Chair
        # ----------------------------------------------------

        (
            [
                "office chairs",
                "office chair",

                "dining chairs",
                "dining chair",

                "side chairs",
                "side chair",

                "arm chairs",
                "arm chair",

                "armchairs",
                "armchair",

                "chairs",
                "chair",
            ],
            "chair"
        ),

        # ----------------------------------------------------
        # Table
        # ----------------------------------------------------

        (
            [
                "dining tables",
                "dining table",

                "coffee tables",
                "coffee table",

                "side tables",
                "side table",

                "meeting tables",
                "meeting table",

                "conference tables",
                "conference table",

                "console tables",
                "console table",

                "end tables",
                "end table",

                "tables",
                "table",
            ],
            "table"
        ),

        # ----------------------------------------------------
        # Desk
        # ----------------------------------------------------

        (
            [
                "office desks",
                "office desk",

                "staff desks",
                "staff desk",

                "manager desks",
                "manager desk",

                "executive desks",
                "executive desk",

                "work desks",
                "work desk",

                "computer desks",
                "computer desk",

                "study desks",
                "study desk",

                "writing desks",
                "writing desk",

                "desks",
                "desk",
            ],
            "desk"
        ),

        # ----------------------------------------------------
        # Bed
        # ----------------------------------------------------

        (
            [
                "bedroom beds",
                "bedroom bed",

                "double beds",
                "double bed",

                "single beds",
                "single bed",

                "king beds",
                "king bed",

                "queen beds",
                "queen bed",

                "beds",
                "bed",
            ],
            "bed"
        ),

        # ----------------------------------------------------
        # Wardrobe
        # ----------------------------------------------------

        (
            [
                "wardrobes bedroom",
                "wardrobe bedroom",

                "bedroom wardrobes",
                "bedroom wardrobe",

                "closets",
                "closet",

                "wardrobes",
                "wardrobe",
            ],
            "wardrobe"
        ),

        # ----------------------------------------------------
        # Cabinet
        # ----------------------------------------------------

        (
            [
                "office cabinets",
                "office cabinet",

                "storage cabinets",
                "storage cabinet",

                "filing cabinets",
                "filing cabinet",

                "cabinets",
                "cabinet",
            ],
            "cabinet"
        ),

        # ----------------------------------------------------
        # Bookshelf
        # ----------------------------------------------------

        (
            [
                "book shelves",
                "book shelf",

                "bookshelves",
                "bookshelf",

                "bookcases",
                "bookcase",
            ],
            "bookshelf"
        ),

        # ----------------------------------------------------
        # Stool
        # ----------------------------------------------------

        (
            [
                "bar stools",
                "bar stool",

                "stools",
                "stool",
            ],
            "stool"
        ),

        # ----------------------------------------------------
        # Bench
        # ----------------------------------------------------

        (
            [
                "benches",
                "bench",
            ],
            "bench"
        ),

        # ----------------------------------------------------
        # TV Unit
        # ----------------------------------------------------

        (
            [
                "tv units",
                "tv unit",

                "television units",
                "television unit",

                "tv stands",
                "tv stand",
            ],
            "tv unit"
        ),

        # ----------------------------------------------------
        # Nightstand
        # ----------------------------------------------------

        (
            [
                "bedside tables",
                "bedside table",

                "night stands",
                "night stand",

                "nightstands",
                "nightstand",
            ],
            "nightstand"
        ),
    ]

    # ========================================================
    # Exact Matching
    # ========================================================

    for terms, canonical_name in category_groups:

        for term in sorted(
            terms,
            key=len,
            reverse=True
        ):

            if text == term:
                return canonical_name

    # ========================================================
    # Partial Matching
    # ========================================================

    for terms, canonical_name in category_groups:

        for term in sorted(
            terms,
            key=len,
            reverse=True
        ):

            pattern = (
                r"\b"
                + re.escape(term)
                + r"\b"
            )

            if re.search(
                pattern,
                text
            ):
                return canonical_name

    # ========================================================
    # Unknown Category
    # ========================================================

    return text


# ============================================================
# Compare Materials
# ============================================================

def materials_match(
    material_a,
    material_b
):
    """
    Check whether two materials belong to the same
    normalized material group.

    Examples:

        steel vs metal
            -> True

        oak vs wood
            -> True

        oak vs leather
            -> False

        Iron + MDF wood vs wood
            -> True
    """

    categories_a = set(
        category.strip()
        for category in normalize_material(
            material_a
        ).split(",")
        if category.strip()
    )

    categories_b = set(
        category.strip()
        for category in normalize_material(
            material_b
        ).split(",")
        if category.strip()
    )

    return bool(
        categories_a & categories_b
    )


# ============================================================
# Update Database
# ============================================================

def update_database():

    print(
        "\n========================================"
    )

    print(
        "DATABASE NORMALIZATION"
    )

    print(
        "========================================"
    )

    print(
        f"\nDatabase path:\n{DATABASE_PATH}"
    )

    # --------------------------------------------------------
    # Check database
    # --------------------------------------------------------

    if not os.path.exists(
        DATABASE_PATH
    ):

        print(
            "\nERROR: Database not found."
        )

        print(
            f"Expected:\n{DATABASE_PATH}"
        )

        return

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    cursor = connection.cursor()

    # ========================================================
    # Check furniture table
    # ========================================================

    tables = cursor.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type='table'
        """
    ).fetchall()

    table_names = [
        table[0]
        for table in tables
    ]

    if "furniture" not in table_names:

        print(
            "\nERROR: furniture table not found."
        )

        print(
            f"Available tables: {table_names}"
        )

        connection.close()

        return

    # ========================================================
    # Get existing columns
    # ========================================================

    columns = cursor.execute(
        "PRAGMA table_info(furniture)"
    ).fetchall()

    column_names = [
        column[1]
        for column in columns
    ]

    # ========================================================
    # Create normalized_material
    # ========================================================

    if "normalized_material" not in column_names:

        cursor.execute(
            """
            ALTER TABLE furniture
            ADD COLUMN normalized_material VARCHAR
            """
        )

        print(
            "\nCreated column: normalized_material"
        )

    else:

        print(
            "\nColumn already exists: "
            "normalized_material"
        )

    # ========================================================
    # Create normalized_category
    # ========================================================

    if "normalized_category" not in column_names:

        cursor.execute(
            """
            ALTER TABLE furniture
            ADD COLUMN normalized_category VARCHAR
            """
        )

        print(
            "Created column: normalized_category"
        )

    else:

        print(
            "Column already exists: "
            "normalized_category"
        )

    # ========================================================
    # Read all furniture
    # ========================================================

    rows = cursor.execute(
        """
        SELECT
            id,
            category,
            material

        FROM furniture
        """
    ).fetchall()

    print(
        f"\nProcessing {len(rows)} furniture items..."
    )

    # ========================================================
    # Normalize every row
    # ========================================================

    for (
        item_id,
        category,
        material
    ) in rows:

        # ----------------------------------------------------
        # Normalize Category
        # ----------------------------------------------------

        normalized_category = normalize_category(
            category
        )

        # ----------------------------------------------------
        # Normalize Material
        # ----------------------------------------------------

        normalized_material = normalize_material(
            material
        )

        # ----------------------------------------------------
        # Update
        # ----------------------------------------------------

        cursor.execute(
            """
            UPDATE furniture

            SET
                normalized_category = ?,
                normalized_material = ?

            WHERE id = ?
            """,
            (
                normalized_category,
                normalized_material,
                item_id
            )
        )

    # ========================================================
    # Commit
    # ========================================================

    connection.commit()

    print(
        "\nDatabase updated successfully."
    )

    # ========================================================
    # Display Examples
    # ========================================================

    print(
        "\n"
        + "=" * 90
    )

    print(
        "NORMALIZATION EXAMPLES"
    )

    print(
        "=" * 90
    )

    examples = cursor.execute(
        """
        SELECT
            id,
            category,
            normalized_category,
            material,
            normalized_material

        FROM furniture

        LIMIT 50
        """
    ).fetchall()

    for row in examples:

        print(
            f"\nID: {row[0]}"
        )

        print(
            f"Original Category:   {row[1]}"
        )

        print(
            f"Normalized Category: {row[2]}"
        )

        print(
            f"Original Material:   {row[3]}"
        )

        print(
            f"Normalized Material: {row[4]}"
        )

        print(
            "-" * 90
        )

    # ========================================================
    # Category Statistics
    # ========================================================

    print(
        "\n"
        + "=" * 90
    )

    print(
        "NORMALIZED CATEGORY STATISTICS"
    )

    print(
        "=" * 90
    )

    category_counts = cursor.execute(
        """
        SELECT
            normalized_category,
            COUNT(*) as count

        FROM furniture

        GROUP BY normalized_category

        ORDER BY count DESC
        """
    ).fetchall()

    for category, count in category_counts:

        print(
            f"{category:<30} {count}"
        )

    # ========================================================
    # Material Statistics
    # ========================================================

    print(
        "\n"
        + "=" * 90
    )

    print(
        "NORMALIZED MATERIAL STATISTICS"
    )

    print(
        "=" * 90
    )

    material_counts = cursor.execute(
        """
        SELECT
            normalized_material,
            COUNT(*) as count

        FROM furniture

        GROUP BY normalized_material

        ORDER BY count DESC
        """
    ).fetchall()

    for material, count in material_counts:

        print(
            f"{material:<30} {count}"
        )

    # ========================================================
    # Close
    # ========================================================

    connection.close()

    print(
        "\n"
        + "=" * 90
    )

    print(
        "NORMALIZATION COMPLETED"
    )

    print(
        "=" * 90
    )


# ============================================================
# Search By Material
# ============================================================

def search_by_material(
    query,
    database_path=DATABASE_PATH
):
    """
    Search using normalized material.

    Example:

        steel

    becomes:

        metal

    and searches normalized_material for metal.
    """

    normalized_query = normalize_material(
        query
    )

    connection = sqlite3.connect(
        database_path
    )

    cursor = connection.cursor()

    if not normalized_query:

        rows = cursor.execute(
            """
            SELECT
                id,
                name,
                material,
                normalized_material

            FROM furniture

            WHERE material LIKE ?
            """,
            (
                f"%{query}%",
            )
        ).fetchall()

    else:

        categories = [
            category.strip()
            for category
            in normalized_query.split(",")
            if category.strip()
        ]

        conditions = " OR ".join(
            [
                "normalized_material LIKE ?"
            ]
            * len(categories)
        )

        params = [
            f"%{category}%"
            for category
            in categories
        ]

        rows = cursor.execute(
            f"""
            SELECT
                id,
                name,
                material,
                normalized_material

            FROM furniture

            WHERE {conditions}
            """,
            params
        ).fetchall()

    connection.close()

    return rows


# ============================================================
# Search By Category
# ============================================================

def search_by_category(
    query,
    database_path=DATABASE_PATH
):
    """
    Search using normalized category.

    Examples:

        office chair
            -> chair

        office-chairs
            -> chair

        sofas
            -> sofa

        dining table
            -> table

        staff desk
            -> desk
    """

    normalized_query = normalize_category(
        query
    )

    connection = sqlite3.connect(
        database_path
    )

    cursor = connection.cursor()

    rows = cursor.execute(
        """
        SELECT
            id,
            name,
            category,
            normalized_category,
            material,
            normalized_material

        FROM furniture

        WHERE normalized_category = ?
        """,
        (
            normalized_query,
        )
    ).fetchall()

    connection.close()

    return rows


# ============================================================
# Search By Category + Material
# ============================================================

def search_by_category_and_material(
    category,
    material,
    database_path=DATABASE_PATH
):
    """
    Search using BOTH normalized category and normalized
    material.

    Example:

        category = "office chair"
        material = "steel"

    becomes:

        normalized_category = chair
        normalized_material = metal
    """

    normalized_category = normalize_category(
        category
    )

    normalized_material = normalize_material(
        material
    )

    connection = sqlite3.connect(
        database_path
    )

    cursor = connection.cursor()

    material_categories = [
        item.strip()
        for item in normalized_material.split(",")
        if item.strip()
    ]

    if not material_categories:

        rows = cursor.execute(
            """
            SELECT
                id,
                name,
                category,
                normalized_category,
                material,
                normalized_material

            FROM furniture

            WHERE normalized_category = ?
            """,
            (
                normalized_category,
            )
        ).fetchall()

    else:

        material_conditions = " OR ".join(
            [
                "normalized_material LIKE ?"
            ]
            * len(material_categories)
        )

        params = [
            normalized_category
        ]

        params.extend(
            f"%{material}%"
            for material
            in material_categories
        )

        rows = cursor.execute(
            f"""
            SELECT
                id,
                name,
                category,
                normalized_category,
                material,
                normalized_material

            FROM furniture

            WHERE
                normalized_category = ?
                AND ({material_conditions})
            """,
            params
        ).fetchall()

    connection.close()

    return rows


# ============================================================
# Test Normalization
# ============================================================

def test_normalization():

    print(
        "\n"
        + "=" * 90
    )

    print(
        "TESTING NORMALIZATION"
    )

    print(
        "=" * 90
    )

    # --------------------------------------------------------
    # Material tests
    # --------------------------------------------------------

    material_tests = [
        "steel",
        "stainless steel",
        "iron",
        "metal",
        "oak",
        "beech wood",
        "MDF",
        "red beech wood",
        "leather",
        "genuine leather",
        "glass",
        "velvet",
        "plastic",
        "Iron + MDF wood",
    ]

    print(
        "\nMATERIAL TESTS:"
    )

    print(
        "-" * 90
    )

    for material in material_tests:

        print(
            f"{material:<35} -> "
            f"{normalize_material(material)}"
        )

    # --------------------------------------------------------
    # Category tests
    # --------------------------------------------------------

    category_tests = [
        "chairs",
        "chair",
        "office-chairs",
        "office chair",
        "sofa",
        "sofas",
        "sofa-and-armchair",
        "coffee-tables",
        "coffee table",
        "dining-tables",
        "dining table",
        "office desks",
        "staff-desk",
        "manager desk",
        "beds",
        "bedroom beds",
        "wardrobes-bedroom",
        "wardrobe",
        "bookshelves",
        "bar stools",
    ]

    print(
        "\nCATEGORY TESTS:"
    )

    print(
        "-" * 90
    )

    for category in category_tests:

        print(
            f"{category:<35} -> "
            f"{normalize_category(category)}"
        )


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Update database
    # --------------------------------------------------------

    update_database()

    # --------------------------------------------------------
    # Test normalization
    # --------------------------------------------------------

    test_normalization()

    # --------------------------------------------------------
    # Example:
    #
    # steel -> metal
    # --------------------------------------------------------

    print(
        "\n"
        + "=" * 90
    )

    print(
        "EXAMPLE MATERIAL SEARCH: steel"
    )

    print(
        "=" * 90
    )

    results = search_by_material(
        "steel"
    )

    print(
        f"Found {len(results)} items."
    )

    for row in results[:10]:

        print(
            row
        )

    # --------------------------------------------------------
    # Example:
    #
    # office chair -> chair
    # --------------------------------------------------------

    print(
        "\n"
        + "=" * 90
    )

    print(
        "EXAMPLE CATEGORY SEARCH: office chair"
    )

    print(
        "=" * 90
    )

    results = search_by_category(
        "office chair"
    )

    print(
        f"Found {len(results)} items."
    )

    for row in results[:10]:

        print(
            row
        )

    # --------------------------------------------------------
    # Example:
    #
    # office chair + steel
    #
    # -> chair + metal
    # --------------------------------------------------------

    print(
        "\n"
        + "=" * 90
    )

    print(
        "EXAMPLE CATEGORY + MATERIAL SEARCH"
    )

    print(
        "office chair + steel"
    )

    print(
        "=" * 90
    )

    results = search_by_category_and_material(
        "office chair",
        "steel"
    )

    print(
        f"Found {len(results)} items."
    )

    for row in results[:10]:

        print(
            row
        )