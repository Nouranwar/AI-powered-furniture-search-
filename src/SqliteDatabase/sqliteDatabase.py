from .base import furniture , session 
from ..config.logs import logger

class furnitureCRUD:
    
    def create_furniture(self, name, category, width, height, depth, material, price, style, processed, product_image):
        try:
            logger.info("Add new furniture to the database. %s", name)
            new_furniture = furniture(name=name, category=category, width=width, height=height, depth=depth,
                                    material=material, price=price, style=style, processed=processed, product_image=product_image)
            session.add(new_furniture)
            session.commit()
            return new_furniture
        except Exception as e:
            logger.error("Error occurred while adding new furniture: %s", e)
            session.rollback()
            return None

    def get_all_furniture(self):
        try:
            logger.info("Retrieve all furniture from the database.")
            return session.query(furniture).all()
        except Exception as e:
            logger.error("Error occurred while retrieving furniture: %s", e)
            return []

    def get_furniture_by_id(self, furniture_id):
        try:
            logger.info("Retrieve furniture with ID: %s", furniture_id)
            return session.query(furniture).filter_by(id=furniture_id).first()
        except Exception as e:  
            logger.error("Error occurred while retrieving furniture by ID: %s", e)
            return None

    def update_furniture(self, furniture_id, **kwargs):
        try:
            furniture_to_update = self.get_furniture_by_id(furniture_id)
            logger.info("Update furniture with ID: %s", furniture_id)
            
            if furniture_to_update:
                for key, value in kwargs.items():
                    setattr(furniture_to_update, key, value)
                session.commit()
                return furniture_to_update
            return None
        except Exception as e:
            logger.error("Error occurred while updating furniture: %s", e)
            session.rollback()
            return None

    def delete_furniture(self, furniture_id):
        try:
            furniture_to_delete = self.get_furniture_by_id(furniture_id)
            logger.info("Delete furniture with ID: %s", furniture_id)
            
            if furniture_to_delete:
                session.delete(furniture_to_delete)
                session.commit()
                return True
            return False
        except Exception as e:
            logger.error("Error occurred while deleting furniture: %s", e)
            session.rollback()
            return False

    def get_unprocessed_furniture(self):
        try:
            logger.info("Retrieve unprocessed furniture.")

            return (
                session.query(furniture)
                .filter_by(processed=False)
                .all()
            )

        except Exception as e:
            logger.error(
                "Error occurred while retrieving unprocessed furniture: %s",
                e
            )
            return []

    def mark_as_processed(self, furniture_id):
        return self.update_processed_status(furniture_id, True)

    def update_processed_status(self, furniture_id, status):
        try:
            logger.info(
                "Updating processed status for id %s",
                furniture_id
            )

            product = self.get_furniture_by_id(furniture_id)

            if product:
                product.processed = status
                session.commit()
                return True

            return False

        except Exception as e:
            logger.error(
                "Error updating processed status: %s",
                e
            )
            session.rollback()
            return False