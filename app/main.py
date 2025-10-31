from fastapi import FastAPI, Depends
from .schemas import TicketInput, AnalysisOutput
from . import ml_models

# Create the FastAPI app instance
app = FastAPI(
    title="Customer Support Ticket Analyzer",
    description="An API to analyze support tickets for categories, priority, and entities.",
    version="1.0.0"
)

@app.on_event("startup")
async def startup_event():
    """Loads all ML models when the application starts."""
    print("App is starting up, loading models...")
    ml_models.load_all_models()
    print("Models loaded successfully.")


# This is your main API endpoint
@app.post("/analyze-ticket", response_model=AnalysisOutput)
async def analyze_ticket(ticket: TicketInput):
    """
    Analyzes a support ticket and returns its categories, priority, and named entities.
    """
    
    # --- NEW LOGIC ORDER ---
    
    # 1. Get Categories
    categories = ml_models.get_categories(ticket.text)
    
    # 2. Get Emotion
    emotion = ml_models.get_emotion(ticket.text)
    
    # 3. Get Priority (This now uses both categories and emotion)
    priority = ml_models.get_priority(categories, emotion, ticket.text)
    
    # 4. Get Entities
    entities = ml_models.get_entities(ticket.text)
    
    # 5. Combine and return the response
    return AnalysisOutput(
        categories=categories,
        priority=priority,
        emotion=emotion,
        entities=entities
    )