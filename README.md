# AutoStream — Social-to-Lead Agentic Workflow

An AI-powered conversational agent that converts social media conversations into qualified business leads for **AutoStream**, a SaaS video editing platform for content creators.

---

## How to Run the Project Locally

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/autostream-agent.git
cd autostream-agent
```

### 2. Create a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up your API key
```bash
cp .env.example .env
# Open .env and replace the placeholder with your Google AI Studio API key
```

### 5. Run the agent
```bash
python main.py
```

### Example conversation
```
You: Hi!
Agent: Hey! Welcome to AutoStream ...

You: Tell me about your pricing.
Agent: AutoStream offers two plans: Basic ($29/month, 10 videos, 720p) ...

You: Sounds great, I want to try the Pro plan for my YouTube channel.
Agent: That's great! Could I get your full name?

You: John Doe
Agent: Thanks, John Doe! What's your email address?

You: john@example.com
Agent: Got it! Which creator platform do you mainly use?

You: YouTube
Agent: You're all set! 🎉 ...
(console prints: Lead captured successfully: John Doe, john@example.com, YouTube)
```

---

## Architecture Explanation

The agent is built with **LangGraph**, a framework for building stateful, multi-actor LLM applications as directed graphs. LangGraph was chosen over plain LangChain chains because it provides native state management, typed shared memory across turns, and conditional branching — all essential for a multi-step lead qualification workflow.

The graph has four nodes:

1. **Intent Node** — classifies the user's message into `greeting`, `product_inquiry`, or `high_intent_lead` using a zero-shot Gemini 1.5 Flash prompt.
2. **Greeting Node** — generates a friendly introduction to AutoStream.
3. **RAG Node** — retrieves the most relevant chunks from the local knowledge base (FAISS + sentence-transformers embeddings) and feeds them as context to the LLM to produce a grounded, accurate answer.
4. **Lead Capture Node** — manages a step-by-step collection flow: Name → Email → Platform. On each turn, it extracts the user's answer and advances the `lead_step` field in state. Once all three values are collected, it calls `mock_lead_capture()` and confirms the lead.

**State management** is handled by LangGraph's `MemorySaver` checkpointer, which persists the full `AgentState` — including `messages`, `intent`, `lead_step`, `lead_name`, `lead_email`, and `lead_platform` — across every conversation turn under a single `thread_id`. This guarantees consistent context for 5–6+ turns without any manual memory management.

---

## WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp:

1. **Register a WhatsApp Business API** account via Meta for Developers and obtain a Phone Number ID and Access Token.

2. **Set up a Webhook endpoint** (e.g., FastAPI or Flask) that listens for POST requests from Meta at a public URL (use `ngrok` for local testing or deploy to a cloud service).
   ```python
   @app.post("/webhook")
   async def webhook(payload: dict):
       message_text = payload["entry"][0]["changes"][0]["value"]["messages"][0]["text"]["body"]
       sender_id = payload["entry"][0]["changes"][0]["value"]["messages"][0]["from"]
       # Use sender_id as thread_id to maintain per-user memory
       response = agent_app.invoke({"messages": [HumanMessage(content=message_text)]},
                                   config={"configurable": {"thread_id": sender_id}})
       reply = response["messages"][-1].content
       send_whatsapp_message(sender_id, reply)
   ```

3. **Verify the webhook** with Meta by handling the GET request challenge during setup.

4. **Reply via the API** using Meta's `messages` endpoint with the sender's phone number as destination.

The `thread_id` is set to the sender's WhatsApp number so each user maintains their own isolated conversation state — including lead collection progress — across multiple messages.

---

## Project Structure

```
autostream-agent/
├── agent/
│   ├── __init__.py
│   ├── graph.py        # LangGraph StateGraph definition
│   ├── nodes.py        # Node functions (greeting, RAG, lead capture)
│   ├── state.py        # AgentState TypedDict
│   ├── intent.py       # Intent classification
│   └── tools.py        # mock_lead_capture()
├── rag/
│   ├── __init__.py
│   ├── knowledge_base.md   # AutoStream pricing & policies
│   └── retriever.py        # FAISS-based RAG pipeline
├── data/
│   └── knowledge_base.json # Structured KB data
├── main.py             # CLI entry point
├── requirements.txt
├── .env.example
└── README.md
```

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.9+ |
| Agent Framework | LangGraph |
| LLM | Gemini 1.5 Flash |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector Store | FAISS (in-memory) |
| Memory | LangGraph MemorySaver |
