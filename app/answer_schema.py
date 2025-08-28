from __future__ import annotations
from pydantic import BaseModel, Field
from typing import List

class AnswerOutput(BaseModel):
    answer_markdown: str = Field(description="The final answer in Markdown with bracketed citations like [1], [2].")
    citations: List[str] = Field(default_factory=list, description="List of source file paths in order of appearance.")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Self-reported confidence [0,1].")
