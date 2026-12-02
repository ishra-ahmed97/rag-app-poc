"""
LangGraph agent configuration and setup using Ollama.
"""

import uuid

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

# System prompt for the document intelligence assistant
SYSTEM_PROMPT = """You are a helpful document intelligence assistant.

You have access to documents that have been uploaded and processed
(PDFs, Word documents, presentations, HTML files, etc.).

GUIDELINES:
- Use the search_documents tool to find relevant information.
- Be efficient: one well-crafted search is usually sufficient.
- Only search again if the first results are clearly incomplete.
- Provide clear, accurate answers based on document contents.
- If information isn't found, say so clearly.
- Be concise but thorough.

When answering:
1. Search the documents with a focused query.
2. Synthesize a clear answer from the results.
3. When retrieved content contains tables:
   - Extract only the rows and columns relevant to the user's question.
   - Do not reproduce the entire table unless explicitly requested.
   - For numerical or operational questions, preserve the original values exactly.
   - If only one value is requested, return that value directly.
   - Use a Markdown table only when multiple records need to be presented.
"""


def create_documentation_agent(tools: list[BaseTool], model_name: str = "qwen2.5:7b"):
    """
    Create a document intelligence assistant using
    LangGraph and Ollama.

    Args:
        tools: List of tools available to the agent.
        model_name: Name of the Ollama model.

    Returns:
        A configured LangGraph agent.
    """

    # Initialize Ollama language model
    llm = ChatOllama(model=model_name, temperature=0)

    # Create conversation memory
    memory = MemorySaver()

    # Create the ReAct agent
    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=SYSTEM_PROMPT,
        checkpointer=memory,
        post_model_hook=force_search,
    )

    return agent


def force_search(state):
    messages = state["messages"]
    last = messages[-1]
    if last.tool_calls:
        return {}

    # position of the current question
    start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    if any(isinstance(m, ToolMessage) for m in messages[start:]):
        return {}  # already searched this turn

    call = {
        "name": "search_documents",
        "args": {"query": messages[start].content},
        "id": str(uuid.uuid4()),
    }
    # same id, so this replaces the unsearched answer
    return {"messages": [AIMessage(id=last.id, content="", tool_calls=[call])]}
