"""
Node functions for the AutoStream LangGraph agent.

Each node receives the current AgentState, performs work,
and returns a dict of state keys to update.
"""

from langchain_core.messages import AIMessage, SystemMessage

from agent.intent import classify_intent
from agent.tools import mock_lead_capture
from rag.retriever import retrieve


# ── System persona ──────────────────────────────────────────────────────────
SYSTEM_PERSONA = (
    "You are an AI sales assistant for AutoStream, a SaaS platform that provides "
    "automated video editing tools for content creators. Be friendly, concise, and helpful."
)


# ── 1. Intent classification node ───────────────────────────────────────────

def intent_node(state: dict, llm) -> dict:
    """
    Classify the latest user message.
    If we are already in the middle of lead collection, skip reclassification
    and stay on the high_intent path.
    """
    # If still collecting lead data, do not override intent
    if state.get("lead_step") in ("name", "email", "platform"):
        return {"intent": "high_intent_lead"}

    last_human = next(
        (m.content for m in reversed(state["messages"]) if m.type == "human"),
        "",
    )
    intent = classify_intent(last_human, llm)
    return {"intent": intent}


# ── 2. Greeting node ─────────────────────────────────────────────────────────

def greeting_node(state: dict, llm) -> dict:
    """Respond warmly and introduce AutoStream."""
    messages = [
        SystemMessage(content=SYSTEM_PERSONA),
        *state["messages"],
    ]
    response = llm.invoke(messages)
    return {"messages": [AIMessage(content=response.content)]}


# ── 3. RAG node ──────────────────────────────────────────────────────────────

def rag_node(state: dict, llm) -> dict:
    """
    Retrieve relevant context from the knowledge base and generate a grounded answer.
    """
    last_human = next(
        (m.content for m in reversed(state["messages"]) if m.type == "human"),
        "",
    )
    context = retrieve(last_human)

    system_prompt = (
        f"{SYSTEM_PERSONA}\n\n"
        "Use ONLY the following knowledge base context to answer the user's question. "
        "Do not make up information.\n\n"
        f"Knowledge Base:\n{context}"
    )
    messages = [
        SystemMessage(content=system_prompt),
        *state["messages"],
    ]
    response = llm.invoke(messages)
    return {"messages": [AIMessage(content=response.content)]}


# ── 4. Lead capture node ─────────────────────────────────────────────────────

def lead_capture_node(state: dict, llm) -> dict:
    """
    Progressively collect name → email → platform from the user.
    Extracts the answer given in the latest user message for the current step.
    """
    last_human = next(
        (m.content for m in reversed(state["messages"]) if m.type == "human"),
        "",
    ).strip()

    step = state.get("lead_step")
    updates: dict = {}

    # ── Determine current step and extract the value just provided ──────────
    if step is None:
        # First entry into lead capture — ask for name
        updates["lead_step"] = "name"
        reply = (
            "That's great to hear! I'd love to get you started with AutoStream. "
            "Could I get your full name?"
        )

    elif step == "name":
        # User just gave their name
        updates["lead_name"] = last_human
        updates["lead_step"] = "email"
        reply = f"Thanks, {last_human}! What's your email address?"

    elif step == "email":
        # User just gave their email
        updates["lead_email"] = last_human
        updates["lead_step"] = "platform"
        reply = (
            "Got it! Last question — which creator platform do you mainly use? "
            "(e.g., YouTube, Instagram, TikTok)"
        )

    elif step == "platform":
        # User just gave their platform — all data collected, trigger tool
        updates["lead_platform"] = last_human
        updates["lead_step"] = "done"

        name = state.get("lead_name", "")
        email = state.get("lead_email", "")
        platform = last_human

        # ── Call the mock lead capture tool ─────────────────────────────────
        result = mock_lead_capture(name, email, platform)

        reply = (
            f"You're all set! 🎉 We've captured your details and our team will "
            f"reach out to {email} shortly to help you get started on the Pro plan. "
            f"Welcome to AutoStream!"
        )

    else:
        # step == "done" — lead already captured
        reply = (
            "Your details are already with our team! Is there anything else I can help you with?"
        )

    updates["messages"] = [AIMessage(content=reply)]
    return updates


# ── Convenience: build node closures with llm bound ─────────────────────────

def make_nodes(llm):
    """Return node callables with the LLM pre-bound."""

    def _intent(state):
        return intent_node(state, llm)

    def _greeting(state):
        return greeting_node(state, llm)

    def _rag(state):
        return rag_node(state, llm)

    def _lead(state):
        return lead_capture_node(state, llm)

    return _intent, _greeting, _rag, _lead
