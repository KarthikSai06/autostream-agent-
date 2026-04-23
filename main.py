"""
main.py — Entry point for the AutoStream conversational AI agent.

Run:
    python main.py

The agent maintains memory across all turns in the same session
via LangGraph's MemorySaver and a fixed thread_id.
"""

import uuid
from langchain_core.messages import HumanMessage
from agent.graph import build_graph

WELCOME_BANNER = """
╔══════════════════════════════════════════════════════╗
║        AutoStream AI Sales Assistant                 ║
║  Powered by LangGraph + Gemini 1.5 Flash             ║
╚══════════════════════════════════════════════════════╝
Type your message and press Enter. Type 'exit' to quit.
"""


def main():
    print(WELCOME_BANNER)

    app = build_graph()

    # A fixed thread_id keeps memory consistent across the whole session
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "bye"):
            print("Agent: Thanks for chatting! Have a great day. 👋")
            break

        # Invoke the graph with the new user message
        state_input = {"messages": [HumanMessage(content=user_input)]}
        result = app.invoke(state_input, config=config)

        # The last message added by the agent is the AI response
        last_message = result["messages"][-1]
        print(f"\nAgent: {last_message.content}\n")


if __name__ == "__main__":
    main()
