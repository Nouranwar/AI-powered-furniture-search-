import os

import pandas as pd

from ..config.logs import logger
from .get_csvFiles_and_existing_data import get_csv_paths

#get datasets patha
_, ro2yahome_file_path , manzzeli_file_path = get_csv_paths()

# Read CSV

try:
    df = pd.read_csv(manzzeli_file_path)
    logger.info("CSV file 'manzzeli_clean.csv' read successfully.")
except Exception as e:
    logger.error("Error occurred while reading CSV file 'manzzeli_clean.csv': %s", e)

# Drop the specified columns if they exist in the DataFrame
try:
    columns_to_drop = ["dimensions", "condition", "brand", "market_region"]
    df.drop(columns=columns_to_drop, inplace=True)
    logger.info("Specified columns dropped successfully.")
except Exception as e:
    logger.error("Error occurred while dropping columns: %s", e)

# Fill missing values in numerical columns with the column mean
try:
    numeric_columns = ["width", "height", "depth", "price"]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col].fillna(df[col].mean(), inplace=True)
    logger.info("Missing values filled successfully.")
except Exception as e:
    logger.error("Error occurred while filling missing values: %s", e)

# Save the preprocessed DataFrame to a new CSV file

try:
    output_file = os.path.join(os.path.dirname(manzzeli_file_path), "preprocessed_manzzeli.csv")
    df.to_csv(output_file, index=False)
    logger.info("Preprocessed data saved to 'preprocessed_manzzeli.csv' successfully.")
except Exception as e:
    logger.error("Error occurred while saving preprocessed data: %s", e)


