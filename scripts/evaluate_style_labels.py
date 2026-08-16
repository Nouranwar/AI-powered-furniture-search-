import base64
import io
import json
import random
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))
from src.config.logs import logger
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD

IMAGE_DIR    = BASE_DIR / "data" / "raw" / "furniture data" / "database_images"
STYLES = [
    "Modern",
    "Classic",
    "Industrial",
    "Scandinavian",
    "Bohemian",
    "Minimalist",
]

def encode_image(path: Path):
    # Return image as base64 JPEG string in original resolution.
    with Image.open(path) as img:
        img = img.convert("RGB")
        # Removing thumbnail limit to preserve details for the LLM
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

def ask_ollama(image_path: Path, style_label: str):
    # Send image + style label to Ollama using LangChain.
    llm = ChatOllama(model="qwen2.5vl:7b", temperature=0.1, format="json")
    image_b64 = encode_image(image_path)
    styles_list_str = ", ".join(STYLES)
    message = HumanMessage(
        content=[
                        {
                "type": "text", 
                "text": f"You are a furniture style expert. The available furniture styles are: {styles_list_str}. "
                    f"Does the label '{style_label}' correctly describe the furniture in this image? "
                    f"Reply with 1 for Yes, or 0 for No. "
                    f"Reply with ONLY valid JSON: {{\"score\": <number>}}"
            },

            {
                "type": "image_url", 
                "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}
            }
        ]
    )
    
    try:
        response = llm.invoke([message])
        return float(json.loads(response.content)["score"])
    except Exception as e:
        logger.warning(f"Bad response for {image_path.name}: {e}")
        return None

def main():
    crud = furnitureCRUD()
    all_rows = crud.get_all_furniture()

    # keep only rows whose image file exists
    valid = [r for r in all_rows if (IMAGE_DIR / r.product_image).exists()]

    if len(valid) == 0:
        logger.error("No images found. Check IMAGE_DIR.")
        sys.exit(1)

    random.seed(42)
    sample = random.sample(valid, 50)

    logger.info(f"Evaluating {len(sample)} items with qwen2.5vl:7b")

    scores = []
    for i, item in enumerate(sample, 1):
        image_path = IMAGE_DIR / item.product_image
        score = ask_ollama(image_path, item.style)

        if score is not None:
            scores.append(score)
            logger.info(f"[{i}/{len(sample)}] ID={item.id} | style='{item.style}' | score={score:.1f}")
        else:
            logger.warning(f"[{i}/{len(sample)}] ID={item.id} | skipped (parse error)")

    if not scores:
        logger.error("No valid scores collected.")
        return

    avg = sum(scores) / len(scores)
    print(f"  Samples evaluated : {len(scores)}")
    print(f"  Accuracy: {avg * 100:.1f}%")



if __name__ == "__main__":
    main()
