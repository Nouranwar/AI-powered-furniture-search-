from flask import Flask

from src.routes.fur_index_pipeline import fur_index_pipeline_route

app = Flask(__name__)
app.register_blueprint(fur_index_pipeline_route)

if __name__ == "__main__":
    app.run(debug=False)