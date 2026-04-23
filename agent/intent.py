"""Intent classification for the AutoStream agent."""

from langchain_core.messages import HumanMessage


INTENT_PROMPT = """You are an intent classifier for AutoStream, a SaaS video editing platform.

Classify the user message into EXACTLY one of these three intents:

- greeting        : casual hello, hi, hey, small talk, generic opener
- product_inquiry : questions about features, pricing, plans, refund policy, support
- high_intent_lead: user clearly wants to sign up, try, subscribe, purchase, or start using the product

User message: "{message}"

Reply with only ONE word — the intent label. No explanation, no punctuation."""


def classify_intent(message: str, llm) -> str:
    """
    Classify a single user message into one of three intent categories.

    Returns
    -------
    "greeting" | "product_inquiry" | "high_intent_lead"
    """
    prompt = INTENT_PROMPT.format(message=message)
    response = llm.invoke([HumanMessage(content=prompt)])
    raw = response.content.strip().lower()

    valid = {"greeting", "product_inquiry", "high_intent_lead"}
    if raw in valid:
        return raw

    # Fuzzy fallback – handle slight variations
    if any(kw in raw for kw in ("greet", "hello", "hi")):
        return "greeting"
    if any(kw in raw for kw in ("high", "intent", "lead", "sign", "buy", "purchase")):
        return "high_intent_lead"

    return "product_inquiry"  # safe default
