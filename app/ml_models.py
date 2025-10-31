import joblib
import re
from typing import List, Dict, Tuple
from pathlib import Path

# --- ML/NLP Library Imports ---
from transformers import pipeline
import torch
import spacy

# --- Global Variables to hold models ---
category_model = None
category_vectorizer = None
category_mlb = None
emotion_model = None
ner_model = None

# --- Define Model Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

def load_all_models():
    """Loads all ML models into memory at startup."""
    global category_model, category_vectorizer, category_mlb, emotion_model, ner_model
    
    # --- 1. Load the Category Model ---
    print("Loading category model...")
    model_path = MODELS_DIR / "category_model.joblib"
    vectorizer_path = MODELS_DIR / "category_vectorizer.joblib"
    mlb_path = MODELS_DIR / "category_mlb.joblib"

    try:
        category_model = joblib.load(model_path)
        category_vectorizer = joblib.load(vectorizer_path)
        category_mlb = joblib.load(mlb_path)
        print("Category model loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Category model files not found at {MODELS_DIR}")
        category_model = None
    
    # --- 2. Load Emotion Model ---
    print("Loading emotion model (DistilBERT)...")
    model_name = "j-hartmann/emotion-english-distilroberta-base"
    device = 0 if torch.cuda.is_available() else -1
    device_name = "GPU" if device == 0 else "CPU"
    
    try:
        emotion_model = pipeline("text-classification", model=model_name, device=device)
        print(f"Emotion model loaded successfully to {device_name}.")
    except Exception as e:
        print(f"Error loading emotion model: {e}")
        emotion_model = None
        
    
    # --- 3. Load NER Model ---
    print("Loading NER model (spaCy)...")
    try:
        ner_model = spacy.load("en_core_web_sm")
        print("NER model loaded successfully.")
    except OSError:
        print("Error: spaCy model 'en_core_web_sm' not found.")
        print("Please run: python -m spacy download en_core_web_sm")
        ner_model = None
        
    print("All models loaded.")
    

def get_categories(text: str) -> List[str]:
    """Analyzes text to predict multi-label categories."""
    if category_model is None:
        return ["Error: Category model not loaded"]

    text_tfidf = category_vectorizer.transform([text])
    predicted_vector = category_model.predict(text_tfidf)
    predicted_labels = category_mlb.inverse_transform(predicted_vector)
    
    # --- THIS IS THE CORRECTED LOGIC ---
    # Check if the first item (the tuple of labels) has any labels in it.
    if predicted_labels and len(predicted_labels[0]) > 0:
        return list(predicted_labels[0])
    
    # If the tuple is empty, it means no labels were predicted,
    # so we return our fallback.
    return ["General Inquiry"]

def get_emotion(text: str) -> str:
    """
    Analyzes text to predict a single emotion.
    """
    if emotion_model is None:
        return "neutral (Error: model not loaded)"

    try:
        prediction = emotion_model(text)[0]
        return prediction['label']  # e.g., "anger", "sadness"
    except Exception as e:
        print(f"Error during emotion prediction: {e}")
        return "neutral"

def get_priority(categories: List[str], emotion: str, text: str) -> str:
    """
    Determines priority using the full Keyword + Category/Emotion matrix.
    """
    
    # --- Step 1: Keyword Fast-Track ---
    critical_keywords = [
        "fraud", "hacked", "stolen", "legal", "lawyer", 
        "security breach", "data leak", "security"
    ]
    if any(keyword in text.lower() for keyword in critical_keywords):
        return "Critical"

    # --- Step 2: Build the Priority Matrix Logic ---
    # Default priorities for emotions
    priority_map = {
        "anger": "High",
        "fear": "Critical",
        "sadness": "Medium",
        "surprise": "Medium",
        "joy": "Low",
        "love": "Low",
        "neutral": "Low"
    }
    
    # Get the base priority from the emotion
    priority = priority_map.get(emotion, "Low")

    # --- Step 3: Adjust priority based on Category (The Matrix) ---
    # If any *one* category is high-priority, we elevate the whole ticket.
    # We'll check for the highest-priority categories first.
    
    for category in categories:
        if category == "Account" or category == "Billing":
            if emotion in ["anger", "fear"]:
                return "Critical"  # "I'm angry I was double-charged"
            if emotion == "sadness":
                priority = "High" # "I'm sad I can't access my account"
                
        elif category == "Shipping":
            if emotion == "anger":
                priority = "High"
            if emotion in ["sadness", "fear"]:
                priority = "Medium"
                
        elif category == "Tech Support":
            if emotion == "anger":
                priority = "High"
            if emotion == "sadness":
                priority = "Medium"

    # This logic is a bit simpler than a full matrix but achieves the same result:
    # It sets a base priority from emotion, then lets high-stakes categories
    # (like Billing) escalate that priority.
    
    return priority


def get_entities(text: str) -> Dict[str, str]:
    """
    Extracts named entities from the text using spaCy and custom regex.
    """
    if ner_model is None:
        return {"Error": "NER model not loaded"}

    entities = {}
    
    # Find Order IDs
    order_id_match = re.search(r"order\s*#?([\w-]+)", text, re.IGNORECASE)
    if order_id_match:
        entities["ORDER_ID"] = order_id_match.group(1)

    # spaCy NER
    doc = ner_model(text)
    for ent in doc.ents:
        if ent.label_ in ["PERSON", "ORG", "GPE", "MONEY", "DATE"]:
            entities[ent.label_] = ent.text
        elif ent.label_ == "EMAIL":
            entities["EMAIL"] = ent.text

    if "EMAIL" not in entities:
        email_match = re.search(r'\S+@\S+', text)
        if email_match:
            entities["EMAIL"] = email_match.group(0)

    return entities