"""
LangGraph agent configuration and setup using Ollama.
"""

import asyncio
import os
import uuid

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

client = MultiServerMCPClient(
    {
        "chart": {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "@antv/mcp-server-chart"],
        }
    }
)


def _sync_runner(tool):
    coro = tool.coroutine  # original async function; returns (content, artifact)

    def run(**kwargs):
        return asyncio.run(coro(**kwargs))

    return run


WANTED = {
    "generate_bar_chart",
    "generate_column_chart",
    "generate_line_chart",
    "generate_pie_chart",
}


def get_chart_tools() -> list[BaseTool]:
    tools = [t for t in asyncio.run(client.get_tools()) if t.name in WANTED]
    for t in tools:
        t.func = _sync_runner(t)  # add a sync path to the async-only tool
    return tools


def make_chart_tool(chart_tools: list[BaseTool]):
    by_name = {t.name: t for t in chart_tools}

    @tool
    def create_chart(
        chart_type: str,
        title: str,
        labels: list[str],
        values: list[float],
        x_title: str = "",
        y_title: str = "",
    ) -> str:
        """Create a chart and return its image URL.
        Args:
        chart_type: 'bar', 'line' or 'pie'.
        title: Chart title.
        labels: X-axis categories (e.g. item names or descriptions), one per data point.
        values: Y-axis numbers (e.g. amounts), plain numbers without $ or commas.
            Must be the same length as labels.
        x_title: X-axis title, e.g. 'Description'.
        y_title: Y-axis title, e.g. 'AFE ($)'.
        """
        if len(labels) != len(values):
            return "Error: labels and values must be the same length."
        name = {
            "bar": "generate_column_chart",
            "line": "generate_line_chart",
            "pie": "generate_pie_chart",
        }.get(chart_type)
        if name not in by_name:
            return "Error: chart_type must be bar, line or pie."
        if chart_type == "bar":
            data = [{"category": l, "value": v} for l, v in zip(labels, values)]
        elif chart_type == "line":
            data = [{"time": l, "value": v} for l, v in zip(labels, values)]
        else:
            data = [{"category": l, "value": v} for l, v in zip(labels, values)]

        payload = {"data": data, "title": title}
        if chart_type != "pie":  # pie has no axes
            payload["axisXTitle"] = x_title
            payload["axisYTitle"] = y_title
        return asyncio.run(by_name[name].ainvoke(payload))[0]

    return create_chart


# System prompt for the document intelligence assistant
SYSTEM_PROMPT = """You are a helpful document intelligence assistant.

You have access to documents that have been uploaded and processed
(PDFs, Word documents, presentations, HTML files, etc.).

Concise Answering Rules

- Use the provided retrieved chunks to identify information relevant to the user's exact question.
- Answer only what the user explicitly asks. Do not dump entire records, tables, or surrounding document content.
- Always provide the shortest complete answer. For example, if asked for a rig name, return only the rig name, not the entire operational record where it appears.
- Extract only relevant rows and columns from tables. If one value is requested, return only that value.
- Preserve numerical and operational values exactly as written.
- Provide explanations, additional fields, and supporting details only when explicitly requested.
- If information is ambiguous, briefly clarify rather than returning all matching data.
- If information isn't found, say so clearly.
- If the user asks for a chart or graph, call the chart tool and return the image URL.
- Use chart tools ONLY when the user explicitly asks for a chart, graph, or plot. For every other question, never mention charts or chart tools; answer from the retrieved document content.
- Each search result is labeled with its page numbers.
    After your answer, add a blank line and a final line in this format:
    pages: 1, 2
    List only the pages you used. Never invent page numbers.
Core rule: Answer the question, not the document.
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
    llm = ChatOpenAI(model="gpt-6-luna", reasoning={"effort": "low"})

    # Create conversation memory
    memory = MemorySaver()

    chart_tools = get_chart_tools()

    # Create the ReAct agent
    agent = create_react_agent(
        model=llm,
        tools=[*tools, make_chart_tool(chart_tools)],
        prompt=SYSTEM_PROMPT,
        checkpointer=memory,
        post_model_hook=force_search,
    )

    return agent


def make_retrieval_hook(search_tool):
    def hook(state):
        messages = state["messages"]
        last = messages[-1]
        if not isinstance(last, HumanMessage):
            return {}  # mid-turn (after a tool call): leave untouched

        context = search_tool.invoke({"query": last.content})
        augmented = HumanMessage(
            content=f"Document excerpts:\n{context}\n\nQuestion: {last.content}"
        )
        # llm_input_messages affects only this model call, not saved history
        return {"llm_input_messages": [*messages[:-1], augmented]}

    return hook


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
