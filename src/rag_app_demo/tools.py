"""
Agent tools for document search and retrieval.
"""

from typing import Annotated

from langchain_core.tools import tool


def format_results(docs):
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.metadata or {}
        pages = m.get("page_numbers") or ([m["page"]] if m.get("page") else [])
        page_str = ", ".join(str(p) for p in pages) or "unknown"
        parts.append(
            f"[Source {i} | file: {m.get('filename', '?')} | pages: {page_str}]\n"
            f"{d.page_content}"
        )
    return "\n\n---\n\n".join(parts)


def create_search_tool(vectorstore):
    """
    Create a search tool that has access to the vector store.

    Args:
        vectorstore: The Chroma vector store containing documents

    Returns:
        A tool function that can search the documents
    """

    @tool
    def search_documents(
        query: Annotated[
            str,
            "Standalone, specific search query. Resolve pronouns and references "
            "using the conversation; include key terms, names, and dates.",
        ],
    ) -> str:
        """
        Search the uploaded documents for relevant information.

        Use for any question about the document contents (dates, details, corrections).
        For multi-part questions, call this once per sub-question.
        If the results look irrelevant or incomplete, rephrase the query and search again.
        """
        try:
            # Perform similarity search
            results = vectorstore.similarity_search(query)

            print("similarity result", results)

            if not results:
                return "No relevant information found in the documents for this query."

            return format_results(results)

        except Exception as e:  # noqa: BLE001
            return f"Error searching documents: {e!s}"

    return search_documents
