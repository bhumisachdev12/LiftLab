from datetime import datetime
from enum import Enum
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field


class AnalystMode(str, Enum):
    PLAIN = "plain"
    TECHNICAL = "technical"
    BUSINESS = "business"
    QA = "qa"


class AnalystQueryRequest(BaseModel):
    run_id: UUID
    session_id: Optional[str] = Field(default=None, min_length=1, max_length=64)
    mode: AnalystMode = AnalystMode.PLAIN
    question: Optional[str] = Field(default=None, max_length=1500)


class AnalystMessageResponse(BaseModel):
    id: UUID
    run_id: UUID
    mode: AnalystMode
    user_query: str
    response_text: str
    cited_fields: list[str]
    is_grounded: bool
    ungrounded_values: list[str] = Field(default_factory=list)
    policy_violations: list[str] = Field(default_factory=list)
    provider: str
    created_at: datetime


class AnalystRunOption(BaseModel):
    id: UUID
    engine_type: str
    dataset_name: Optional[str] = None
    study_design: Optional[str] = None
    headline: str
    created_at: datetime
