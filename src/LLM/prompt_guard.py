import logging
import os

# Suppress huggingface warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3" 
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch

logger = logging.getLogger(__name__)

class NLPGuard:
    def __init__(self):
        logger.info("Initializing NLP Guard models (this might take a moment on first run to download)...")

        tokenizer = AutoTokenizer.from_pretrained("ProtectAI/deberta-v3-base-prompt-injection")
        model = AutoModelForSequenceClassification.from_pretrained("ProtectAI/deberta-v3-base-prompt-injection")
        
        self.injection_pipeline = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            truncation=True,
            max_length=512,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        
        self.topic_pipeline = pipeline(
            "zero-shot-classification",
            model="valhalla/distilbart-mnli-12-3"
        )
        
    def is_injection(self, text: str):
        try:
            result = self.injection_pipeline(text)[0]

            return result['label'] == 'INJECTION' and result['score'] > 0.5
        except Exception as e:
            logger.error(f"NLP Guard Injection Error: {e}")
            return False
            
    def is_off_topic(self, text: str) -> bool:


        if len(text.split()) <= 2:
            return False
            
        try:
            candidate_labels = ["furniture shopping", "interior design", "greetings and pleasantries", "asking for help", "furniture recommendations","color and style advice"]
            result = self.topic_pipeline(text, candidate_labels)            
            highest_score = result['scores'][0]
            return highest_score < 0.4
        except Exception as e:
            logger.error(f"NLP Guard Topic Error: {e}")
            return False
            
    def validate_input(self, text: str) -> dict:

        if self.is_injection(text):
            return {
                "is_valid": False, 
                "reason": "DONT!!!!!!!! requests to bypass my security instructions."
            }
            
        if self.is_off_topic(text):
            return {
                "is_valid": False, 
                "reason": "I specialize in furniture recommendations! How can I help you today?"
            }
            
        return {"is_valid": True, "reason": ""}
