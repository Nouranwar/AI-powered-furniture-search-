def validate_furniture(data):
    required_fields = [
        "name",
        "category",
        "width",
        "height",
        "depth",
        "material",
        "price",
        "style",
        "product_image"
    ]

    # Check that all required fields exist
    missing_fields = [
        field for field in required_fields
        if field not in data
    ]

    if missing_fields:
        return f"Missing required fields: {', '.join(missing_fields)}"

    # Check string fields
    string_fields = [
        "name",
        "category",
        "material",
        "style",
        "product_image"
    ]

    for field in string_fields:
        if not isinstance(data[field], str):
            return f"'{field}' must be a string"

        if not data[field].strip():
            return f"'{field}' cannot be empty"

    # Check numeric fields
    numeric_fields = [
        "width",
        "height",
        "depth",
        "price"
    ]

    for field in numeric_fields:
        if not isinstance(data[field], (int, float)):
            return f"'{field}' must be a number"

        if data[field] <= 0:
            return f"'{field}' must be greater than 0"

    return None