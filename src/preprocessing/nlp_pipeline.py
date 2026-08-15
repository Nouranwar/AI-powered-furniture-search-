import re
import string
import logging
from transformers import pipeline
from src.config.logs import logger
import unicodedata
from nltk.stem import PorterStemmer

class FurnitureNLPPipeline:
   
    def __init__(self):
        logger.info("Loading lightweight NLP model for relevance filtering...")

        self.classifier = pipeline(
            "zero-shot-classification", 
            model="cross-encoder/nli-distilroberta-base"
        )
        self.candidate_labels = ["furniture and home decor", "unrelated topic"]
        self.relevance_threshold = 0.5

    def preprocess_text(self, text: str) -> str:
        """
        Cleans and standardizes the input text.
        """
        if not text or not isinstance(text, str):
            return ""
        
   
        text = text.lower()

        # Remove anything that is NOT a letter or number
        text = re.sub(r'[^\w\s]', ' ', text)

        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text).strip()

        stemmed_words = []
        for word in text:
            original_word = PorterStemmer().stem(word)
            stemmed_words.append(original_word)

        return " ".join(stemmed_words)

    def is_relevant(self, preprocessed_text: str):
      
        if not preprocessed_text:
            return False

        result = self.classifier(
            preprocessed_text, 
            self.candidate_labels
        )
        

        for label, score in zip(result["labels"], result["scores"]):
            if label == "furniture and home decor":
                if score >= self.relevance_threshold:
                    return True
                break
                
        return False

    def process_query(self, query: str):
    
        cleaned_text = self.preprocess_text(query)
        relevant = self.is_relevant(cleaned_text)
        
        if not relevant:
            logger.warning(f"Query deemed IRRELEVANT. Skipping LLM to save tokens: '{query}'")
            return {
                "is_relevant": False,
                "original_query": query,
                "processed_text": None,
                "message": "The query does not appear to be related to furniture."
            }
            
        logger.info(f"Query is RELEVANT. Processed text: '{cleaned_text}'")
        return {
            "is_relevant": True,
            "original_query": query,
            "processed_text": cleaned_text,
        }

