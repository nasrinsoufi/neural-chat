from typing import Literal

from pydantic import BaseModel, Field


class MessageAnalysis(BaseModel):
    summary: str = Field(description="A short summary of the message")

    topic: str = Field(description="The main topic of the message")

    sentiment: Literal["positive", "neutral", "negative"]

    key_points: list[str]

    needs_follow_up: bool
