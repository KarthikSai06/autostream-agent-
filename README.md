<div align="center">

# 🎬 AutoStream AI Sales Agent

**Social-to-Lead Agentic Workflow** · Built for [ServiceHive](https://servicehive.com) · Inflx Platform

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/Framework-LangGraph-FF6B35?style=flat-square)](https://langchain-ai.github.io/langgraph/)
[![Gemini](https://img.shields.io/badge/LLM-Gemini%201.5%20Flash-4285F4?style=flat-square&logo=google&logoColor=white)](https://ai.google.dev/)
[![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-00B4D8?style=flat-square)](https://github.com/facebookresearch/faiss)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

*A production-quality conversational AI agent that classifies user intent, retrieves knowledge via RAG, and captures qualified leads through a structured multi-turn workflow.*

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Demo Video](#-demo-video)
- [Agent Capabilities](#-agent-capabilities)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Example Conversation](#-example-conversation)
- [WhatsApp Deployment](#-whatsapp-deployment-via-webhooks)
- [Tech Stack](#-tech-stack)

---

## 🎥 Demo Video

Watch the full agent conversation flow, intent detection, and lead capture in action:
**[Watch Demo Video on YouTube](https://youtu.be/6NICp2xn4qw)**

---

## 🔍 Overview

AutoStream AI Agent is a **stateful, multi-turn conversational agent** built for the Inflx platform by ServiceHive. It simulates a real-world AI sales assistant for **AutoStream** — a SaaS product offering automated video editing tools for content creators.

The agent goes beyond simple Q&A:
- It **understands intent** across multiple conversation turns
- It **retrieves accurate answers** from a local knowledge base using RAG
- It **identifies high-intent users** and smoothly transitions into lead collection
- It **triggers a backend tool** only after all required lead fields are confirmed

---

## ⚡ Agent Capabilities

### 1 · Intent Classification
Every user message is classified into one of three intents:

| Intent | Trigger Examples |
|--------|-----------------|
| `greeting` | *"Hi"*, *"Hello"*, *"Hey there"* |
| `product_inquiry` | *"What's your pricing?"*, *"Do you offer refunds?"* |
| `high_intent_lead` | *"I want to sign up"*, *"I'm ready to try the Pro plan"* |

### 2 · RAG-Powered Knowledge Retrieval
Questions about pricing, features, and policies are answered using a **local FAISS vector store** seeded with the AutoStream knowledge base — no hallucinations, no guessing.

**Knowledge Base includes:**

| Plan | Price | Videos | Resolution | Extras |
|------|-------|--------|------------|--------|
| Basic | $29/month | 10/month | 720p | — |
| Pro | $79/month | Unlimited | 4K | AI captions, 24/7 Support |

**Policies:** No refunds after 7 days · 24/7 support on Pro plan only

### 3 · Lead Capture Tool
When high intent is detected, the agent collects lead data **one field at a time**:

```
Name → Email → Creator Platform → mock_lead_capture() ✅
```

> ⚠️ The tool is **never triggered prematurely** — it fires only after all three fields are confirmed.

---

## 🏗 Architecture

```
User Message
     │
     ▼
┌─────────────────┐
│  Intent Node    │  ──── Classifies intent using Gemini 1.5 Flash
└────────┬────────┘       Skips reclassification if lead collection is active
         │
         ├── greeting        ──► ┌──────────────────┐
         │                       │  Greeting Node   │  Warm intro to AutoStream
         │                       └──────────────────┘
         │
         ├── product_inquiry ──► ┌──────────────────┐   ┌─────────────────┐
         │                       │    RAG Node      │◄──│  FAISS + KB     │
         │                       └──────────────────┘   └─────────────────┘
         │
         └── high_intent_lead ─► ┌──────────────────────────────────────┐
                                  │         Lead Capture Node            │
                                  │  Step 1: Ask for Name                │
                                  │  Step 2: Ask for Email               │
                                  │  Step 3: Ask for Creator Platform    │
                                  │  Step 4: Call mock_lead_capture() ✅  │
                                  └──────────────────────────────────────┘
```

### Architecture Explanation

**LangGraph** was chosen over plain LangChain chains or AutoGen because it provides a typed, stateful graph execution model that is purpose-built for multi-step agentic workflows. Unlike a sequential chain, LangGraph lets each conversation turn enter a clearly defined node — intent classification, greeting, RAG retrieval, or lead capture — while sharing a single persistent state object. This makes the agent's logic transparent, testable, and easy to extend.

The agent is structured as a `StateGraph` with four nodes. Every incoming user message first passes through the **Intent Node**, which uses Gemini 1.5 Flash to classify the message into `greeting`, `product_inquiry`, or `high_intent_lead`. A conditional router then directs execution to the appropriate handler. The **RAG Node** embeds the user query using `sentence-transformers`, searches a local FAISS index built from the AutoStream knowledge base, and injects the retrieved context into the LLM prompt to produce a grounded, accurate response. The **Lead Capture Node** manages a structured multi-step collection flow — Name → Email → Creator Platform — advancing one field per turn and calling `mock_lead_capture()` only once all three values are confirmed.

**State is managed** via LangGraph's `MemorySaver` checkpointer. Each session is identified by a unique `thread_id`. On every turn, LangGraph serialises the full `AgentState` — including conversation history, classified intent, current lead step, and collected lead fields — and restores it at the start of the next turn. This guarantees coherent, context-aware conversations across 5–6+ turns without any manual memory management.

---

## 📁 Project Structure

```
autostream-agent/
│
├── agent/
│   ├── __init__.py
│   ├── graph.py          # LangGraph StateGraph + MemorySaver
│   ├── nodes.py          # Node functions: greeting, RAG, lead capture
│   ├── state.py          # AgentState TypedDict definition
│   ├── intent.py         # LLM-based intent classifier
│   └── tools.py          # mock_lead_capture() tool
│
├── rag/
│   ├── __init__.py
│   ├── knowledge_base.md # AutoStream pricing & policies (source of truth)
│   └── retriever.py      # FAISS + sentence-transformers RAG pipeline
│
├── data/
│   └── knowledge_base.json  # Structured KB data
│
├── main.py               # CLI entry point
├── requirements.txt      # Python dependencies
├── .env.example          # API key template
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- A [Google AI Studio](https://aistudio.google.com/app/apikey) API key (free tier)

### 1. Clone the repository
```bash
git clone https://github.com/KarthikSai06/autostream-agent-.git
cd autostream-agent-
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

### 4. Configure your API key
```bash
cp .env.example .env
```
Open `.env` and replace the placeholder:
```env
GOOGLE_API_KEY=your_google_api_key_here
```

### 5. Run the agent
```bash
python main.py
```

---

## 💬 Example Conversation

```
╔══════════════════════════════════════════════════════╗
║        AutoStream AI Sales Assistant                 ║
║  Powered by LangGraph + Gemini 1.5 Flash             ║
╚══════════════════════════════════════════════════════╝

You: Hi!
Agent: Hey! 👋 Welcome to AutoStream — the smartest way to edit videos
       for your content channel. How can I help you today?

You: Tell me about your pricing.
Agent: AutoStream offers two plans:
       • Basic – $29/month: 10 videos/month, 720p resolution
       • Pro   – $79/month: Unlimited videos, 4K resolution, AI captions,
                 and 24/7 priority support
       Would you like to know more about either plan?

You: That sounds great, I want to try the Pro plan for my YouTube channel.
Agent: Awesome choice! 🎉 I'd love to get you set up.
       Could I start with your full name?

You: John Doe
Agent: Thanks, John! What's your email address?

You: john@example.com
Agent: Perfect! Last one — which creator platform do you mainly use?
       (e.g., YouTube, Instagram, TikTok)

You: YouTube

==================================================
Lead captured successfully: John Doe, john@example.com, YouTube
==================================================

Agent: You're all set! 🎉 Our team will reach out to john@example.com
       shortly to help you get started on the Pro plan. Welcome to AutoStream!
```

---

## 📱 WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp Business:

**Step 1 — Register your app**
Create a Meta for Developers account, set up a WhatsApp Business App, and obtain your **Phone Number ID** and **Access Token**.

**Step 2 — Create a webhook endpoint**
Build a FastAPI (or Flask) server to receive incoming messages:

```python
from fastapi import FastAPI
from langchain_core.messages import HumanMessage
from agent.graph import build_graph

app = FastAPI()
agent = build_graph()

@app.post("/webhook")
async def receive_message(payload: dict):
    entry   = payload["entry"][0]["changes"][0]["value"]
    message = entry["messages"][0]
    sender  = message["from"]          # WhatsApp number → used as thread_id
    text    = message["text"]["body"]

    # Each sender gets isolated memory via their phone number
    config   = {"configurable": {"thread_id": sender}}
    result   = agent.invoke({"messages": [HumanMessage(content=text)]}, config=config)
    reply    = result["messages"][-1].content

    send_whatsapp_message(to=sender, body=reply)
    return {"status": "ok"}

@app.get("/webhook")
async def verify(hub_mode: str, hub_verify_token: str, hub_challenge: str):
    if hub_verify_token == "YOUR_VERIFY_TOKEN":
        return int(hub_challenge)
```

**Step 3 — Expose locally for testing**
```bash
ngrok http 8000
```
Register the generated HTTPS URL as your webhook in the Meta dashboard.

**Step 4 — Deploy to production**
Host the FastAPI app on any cloud provider (Railway, Render, GCP Cloud Run, etc.) and update the webhook URL in Meta.

> 💡 **Key insight:** Using the sender's WhatsApp number as the `thread_id` ensures each user's conversation state — including their lead collection progress — is fully isolated and persistent across all messages.

---

## 🛠 Tech Stack

| Component | Technology | Reason |
|-----------|------------|--------|
| Language | Python 3.9+ | Broad ecosystem support |
| Agent Framework | LangGraph | Native state graph, typed memory, conditional routing |
| LLM | Gemini 1.5 Flash | Fast inference, free tier, strong reasoning |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` | Local, no API cost |
| Vector Store | FAISS (in-memory) | Zero setup, deterministic retrieval |
| Memory | LangGraph `MemorySaver` | Per-thread persistent state across turns |
| Config | python-dotenv | Secure API key management |

---

## 📄 License

This project was built as part of the **ServiceHive Inflx ML Intern Assignment**.

---

<div align="center">
  Built with ❤️ using LangGraph · Gemini · FAISS
</div>
