from pydantic import BaseModel, Field


class RetrieveKnowledgeTool(BaseModel):
    reason: str = Field(
        description="Why retrieval is needed before answering the user question.",
    )


class FallbackTool(BaseModel):
    reason: str = Field(
        description="Why fallback should be used because context is not found.",
    )
