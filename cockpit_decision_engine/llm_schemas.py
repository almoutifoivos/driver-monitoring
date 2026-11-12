from __future__ import annotations
from enum import Enum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
class DriverState(str, Enum):
    ALERT = "ALERT"
    DISTRACTED = "DISTRACTED"
    DROWSY = "DROWSY"
    YAWNING = "YAWNING"
class LLMDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")
    driver_state: DriverState
    reasoning: str = Field(min_length=1, max_length=600)
class DistractionDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")
    driver_state: Literal["ALERT", "DISTRACTED"]
    reasoning: str = Field(min_length=1, max_length=600)
