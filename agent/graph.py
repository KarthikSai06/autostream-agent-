"""
LangGraph graph definition for the AutoStream agent.

Graph structure:
    START → intent_node → (greeting | rag | lead_capture) → END

The conditional router inspects state["intent"] after classification
and routes to the correct handler. If lead collection is in progress,
the router always routes to lead_capture regardless of new intent.
"""

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent.nodes import make_nodes
from agent.state import AgentState

load_dotenv()


def _route_after_intent(state: AgentState) -> str:
    """Conditional edge: choose which handler node to run."""
    # If we are collecting lead data, always continue lead capture
    if state.get("lead_step") in ("name", "email", "platform", "done"):
        return "lead_capture"

    intent = state.get("intent", "product_inquiry")
    if intent == "greeting":
        return "greeting"
    if intent == "high_intent_lead":
        return "lead_capture"
    return "rag"  # default → product_inquiry


def build_graph():
    """
    Build and compile the AutoStream LangGraph agent.

    Returns
    -------
    Compiled LangGraph app with in-memory checkpointer (MemorySaver).
    """
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=os.environ["GOOGLE_API_KEY"],
        temperature=0.3,
    )

    intent_node, greeting_node, rag_node, lead_capture_node = make_nodes(llm)

    graph = StateGraph(AgentState)

    # ── Register nodes ───────────────────────────────────────────────────────
    graph.add_node("intent", intent_node)
    graph.add_node("greeting", greeting_node)
    graph.add_node("rag", rag_node)
    graph.add_node("lead_capture", lead_capture_node)

    # ── Edges ────────────────────────────────────────────────────────────────
    graph.add_edge(START, "intent")
    graph.add_conditional_edges(
        "intent",
        _route_after_intent,
        {
            "greeting": "greeting",
            "rag": "rag",
            "lead_capture": "lead_capture",
        },
    )
    graph.add_edge("greeting", END)
    graph.add_edge("rag", END)
    graph.add_edge("lead_capture", END)

    # ── Compile with memory for multi-turn conversation ──────────────────────
    memory = MemorySaver()
    app = graph.compile(checkpointer=memory)
    return app
