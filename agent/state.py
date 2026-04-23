"""Agent state definition for the AutoStream LangGraph agent."""

from typing import Annotated, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    Shared state passed between all nodes in the LangGraph graph.

    Fields
    ------
    messages    : Full conversation history (managed by LangGraph's add_messages reducer).
    intent      : Most recent classified intent – "greeting" | "product_inquiry" | "high_intent_lead".
    lead_step   : Current lead-collection step – None | "name" | "email" | "platform" | "done".
    lead_name   : Collected lead name (None until provided).
    lead_email  : Collected lead email (None until provided).
    lead_platform: Collected creator platform (None until provided).
    """

    messages: Annotated[list, add_messages]
    intent: Optional[str]
    lead_step: Optional[str]
    lead_name: Optional[str]
    lead_email: Optional[str]
    lead_platform: Optional[str]
