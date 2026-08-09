from flask import Flask

from src.routers.fur_index_pipeline import fur_index_pipeline

app = Flask(__name__)
app.register_blueprint(fur_index_pipeline)

if __name__ == "__main__":
    app.run(debug=False)