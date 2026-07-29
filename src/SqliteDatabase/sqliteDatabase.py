from base import furniture , session

class furnitureCRUD:
    
    def create_furniture(self, name, category, width, height, depth, material, price, style, processed, product_image):
        new_furniture = furniture(name=name, category=category, width=width, height=height, depth=depth,
                                  material=material, price=price, style=style, processed=processed, product_image=product_image)
        session.add(new_furniture)
        session.commit()
        return new_furniture

    def get_all_furniture(self):
        return session.query(furniture).all()

    def get_furniture_by_id(self, furniture_id):
        return session.query(furniture).filter_by(id=furniture_id).first()

    def update_furniture(self, furniture_id, **kwargs):
        furniture_to_update = self.get_furniture_by_id(furniture_id)
        if furniture_to_update:
            for key, value in kwargs.items():
                setattr(furniture_to_update, key, value)
            session.commit()
            return furniture_to_update
        return None

    def delete_furniture(self, furniture_id):
        furniture_to_delete = self.get_furniture_by_id(furniture_id)
        if furniture_to_delete:
            session.delete(furniture_to_delete)
            session.commit()
            return True
        return False