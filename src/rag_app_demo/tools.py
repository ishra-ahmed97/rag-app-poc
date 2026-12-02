"""
Agent tools for document search and retrieval.
"""

from typing import Annotated

from langchain_core.tools import tool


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
        query: Annotated[str, "The search query or question about the documents"],
    ) -> str:
        """
        Search the uploaded documents for relevant information.

        Use this tool when you need to find specific information from the uploaded documents
        to answer user questions.

        When the user asks to see, show, find, or retrieve an image, picture,
        diagram, or figure:

        - Search for relevant image chunks.
        - Check the metadata field `content_type`.
        - Retrieve chunks where `content_type` is `image`.
        - Match the user's subject against the chunk's title, description,
          and search keywords.
        - Return the image using the `image_path` stored in metadata.
        """
        try:
            # Perform similarity search
            results = vectorstore.similarity_search(query)

            print("similarity result", results)

            if not results:
                return "No relevant information found in the documents for this query."

            # Format the results
            context_parts = []
            for i, doc in enumerate(results, 1):
                source = doc.metadata.get(
                    "filename", doc.metadata.get("source", "Unknown source")
                )
                # file_type = doc.metadata.get("file_type", "")
                content = doc.page_content.strip()

                context_parts.append(f"[Source {i}: {source}]\nContent: {content}\n")

            return "\n---\n".join(context_parts)

        except Exception as e:  # noqa: BLE001
            return f"Error searching documents: {e!s}"

    return search_documents
