import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
# from src.preprocessing.data_loader import df_with_images, IMAGES_DIR, device
# from src.models.resnet import ResNetEmbedder
# from src.models.siglip import SigLIPEmbedder
# from src.models.clip import CLIPEmbedder
# from src.retrieval.evaluation import evaluate_recall_at_k
# from src.retrieval.image_search import build_database_embeddings, search_and_display
from flask import Flask
import logging
from tests.test import test_logging
log_file = Path(__file__).resolve().with_name("app.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(),
    ],
    force=True,
)

logger = logging.getLogger(__name__)

logger.info("Starting the Flask application")
app = Flask(__name__)
# siglip_model = SigLIPEmbedder(device=device)
# siglip_model.load_model()
# # Load models 
# clip_model = CLIPEmbedder(device=device)
# clip_model.load_model()

# siglip_model = SigLIPEmbedder(device=device)
# siglip_model.load_model()

# resnet_model = ResNetEmbedder(device=device)
# resnet_model.load_model()

@app.route('/')
def hello_world():
   logger.info("Hello World endpoint was called")
   test_logging()  # Call the test logging function
   return 'Hello World'

@app.route('/name/<name>')
def hello_name(name):
   return 'Hello %s!' % name


if __name__ == '__main__':
    app.debug = True
    app.run()
    app.run(debug = True)