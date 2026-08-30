import sqlite3
import re
import os

#Getting database Folder 
curr_dir_data = os.path.dirname(os.path.abspath(__file__))
src_dir_data = os.path.dirname(curr_dir_data)
main_dir = os.path.dirname(src_dir_data)
data_dir = os.path.join(main_dir, 'data')
db = os.path.join(data_dir, 'database')
DATABASE_PATH = db = os.path.join(db, 'furniture.db')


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

    Composite materials keep multiple categories:

        Iron + MDF wood      -> metal, wood
        Glass + MDF          -> glass, wood
    """

    if not material:
        return ""

    text = str(material).lower().strip()

    # Normalize separators
    text = text.replace("-", " ")
    text = text.replace("_", " ")
    text = text.replace("/", " ")
    text = text.replace("\\", " ")

    # Remove duplicate spaces
    text = re.sub(r"\s+", " ", text)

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
    ]

    # ========================================================
    # PLASTIC
    # ========================================================

    plastic_terms = [
        "plastic",
    ]

    # ========================================================
    # Check groups
    # ========================================================

    groups = [
        (wood_terms, "wood"),
        (metal_terms, "metal"),
        (leather_terms, "leather"),
        (glass_terms, "glass"),
        (fabric_terms, "fabric"),
        (plastic_terms, "plastic"),
    ]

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

            if re.search(pattern, text):
                normalized.add(canonical_name)

    # ========================================================
    # Unknown material
    # ========================================================

    if not normalized:
        return text

    # Keep consistent order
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
# Update Database
# ============================================================

def update_database():

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    cursor = connection.cursor()

    # --------------------------------------------------------
    # Check whether column already exists
    # --------------------------------------------------------

    columns = cursor.execute(
        "PRAGMA table_info(furniture)"
    ).fetchall()

    column_names = [
        column[1]
        for column in columns
    ]

    # --------------------------------------------------------
    # Create new column
    # --------------------------------------------------------

    if "normalized_material" not in column_names:

        cursor.execute("""
            ALTER TABLE furniture
            ADD COLUMN normalized_material VARCHAR
        """)

        print(
            "Created column: normalized_material"
        )

    else:

        print(
            "Column normalized_material already exists."
        )

    # --------------------------------------------------------
    # Read materials
    # --------------------------------------------------------

    rows = cursor.execute("""
        SELECT id, material
        FROM furniture
    """).fetchall()

    print(
        f"Processing {len(rows)} furniture items..."
    )

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    for item_id, material in rows:

        normalized = normalize_material(
            material
        )

        cursor.execute("""
            UPDATE furniture
            SET normalized_material = ?
            WHERE id = ?
        """, (
            normalized,
            item_id
        ))

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    connection.commit()

    # --------------------------------------------------------
    # Display examples
    # --------------------------------------------------------

    print("\nExamples:")
    print("-" * 70)

    examples = cursor.execute("""
        SELECT
            id,
            material,
            normalized_material
        FROM furniture
        LIMIT 30
    """).fetchall()

    for row in examples:

        print(
            f"ID: {row[0]}"
        )

        print(
            f"Original:   {row[1]}"
        )

        print(
            f"Normalized: {row[2]}"
        )

        print("-" * 70)

    connection.close()

    print(
        "\nDatabase normalization completed successfully."
    )


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    update_database()