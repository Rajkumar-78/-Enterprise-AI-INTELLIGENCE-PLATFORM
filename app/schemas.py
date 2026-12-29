from pydantic import BaseModel, Field
from typing import Optional

class ChurnInput(BaseModel):
    tenure_months: float = 12
    monthly_spend: float = 50
    support_tickets: float = 1
    contract: str = "annual"

class TicketInput(BaseModel):
    text: str = Field(min_length=3, max_length=5000)

class DocumentInput(BaseModel):
    text: str = Field(min_length=10, max_length=20000)
    document_type: str = "resume"

class SearchInput(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)

class ChatInput(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    session_id: str = "default"

class AgentInput(BaseModel):
    message: str = Field(min_length=2, max_length=4000)
    user_id: str = "demo"

class ApprovalInput(BaseModel):
    decision: str
    reviewer: str = "local-reviewer"


class TransactionRevenueInput(BaseModel):
    month: str = Field(..., pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    region: str
    segment: str
    tenure_months: float = 12
    monthly_spend: float = 50
    support_tickets: float = 1
    contract: str = "annual"
