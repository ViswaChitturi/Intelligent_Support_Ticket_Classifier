from pydantic import BaseModel
from typing import List, Dict

# This is what user will send in
class TicketInput(BaseModel):
    text: str

# This is what API will send OUT
class AnalysisOutput(BaseModel):
    categories: List[str]
    priority: str
    emotion: str
    entities: Dict[str, str]