import os

from ..config.logs import logger
from .sqliteDatabase import furnitureCRUD

try:
    logger.info("csv paths are created successfully")

    def get_csv_paths():
        curr_dir = os.path.dirname(os.path.abspath(__file__))
        src_dir = os.path.dirname(curr_dir)
        base_dir = os.path.dirname(src_dir)
        data_dir = os.path.join(base_dir, 'data')
        raw_data_dir = os.path.join(data_dir, 'raw')
        manzzeli_file_path = os.path.join(raw_data_dir, 'manzzeli_clean.csv')
        pre_manzzeli_file_path = os.path.join(raw_data_dir, 'preprocessed_manzzeli.csv')
        ro2yahome_file_path = os.path.join(raw_data_dir, 'ro2yahome_clean_with_no_nans.csv')
        return pre_manzzeli_file_path, ro2yahome_file_path , manzzeli_file_path
except Exception as e:
    logger.error("Error occurred while creating csv paths: %s", e)

try:
    logger.info("furnitureCRUD instance is created successfully")
    crud = furnitureCRUD()
except Exception as e:
    logger.error("Error occurred while creating furnitureCRUD instance: %s", e)
# Load existing furniture once
try:
    logger.info("Loading existing furniture from the database.")
    def get_exising_furniture():

        existing_furniture = {
            (
                item.name.lower().strip(),
                item.category.lower().strip(),
                item.material.lower().strip(),
                item.style.lower().strip(),
                item.product_image.lower().strip(),
                float(item.width),
                float(item.height),
                float(item.depth),
                float(item.price)
            )
            for item in crud.get_all_furniture()
        }
        return existing_furniture
except Exception as e:
    logger.error("Error occurred while loading existing furniture: %s", e)
    existing_furniture = set()

#csv files to be ingested
try:
    logger.info("CSV files to be ingested are defined successfully")
    pre_mazzeli_file_path, ro2yahome_file_path , _= get_csv_paths()
    def get_csv_files():
        files = [
            pre_mazzeli_file_path,
            ro2yahome_file_path
        ]
        return files
except Exception as e:
    logger.error("Error occurred while defining CSV files: %s", e)