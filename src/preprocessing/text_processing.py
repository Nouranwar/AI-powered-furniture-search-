import re
from nltk.stem import PorterStemmer

def preprocess_text(text: str) -> str:
    stemmer = PorterStemmer()
    if not text or not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    return " ".join(stemmer.stem(w) for w in text.split())