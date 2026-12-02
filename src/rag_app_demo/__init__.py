from docling.document_converter import DocumentConverter
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from structure_visualizer import DocumentStructureVisualizer
from vector_store import VectorStoreManager

converter = DocumentConverter()
result = converter.convert("./sample_removed_removed.pdf")

doc = result.document


def main() -> None:
    print("Hello from rag-app-demo!")
    chunk_tables()


def chunk_tables():
    visualizer = DocumentStructureVisualizer(doc)
    full = visualizer.get_tables_info()
    # print("full", full)
    full_context = doc.export_to_markdown()
    text = []
    # for index, item in enumerate(full, start=1):
    #     print("index", index)
    #     text.append(
    #         get_table_description(
    #             full_context,
    #             item["dataframe"].to_markdown(index=False),
    #         )
    #     )
    print(text)


# Initialize the Ollama Llama model
llm = ChatOllama(model="qwen2.5:7b", temperature=0)


def get_table_description(document_context, table_content):

    prompt = f"""
    Given the following table and its context from the original document,
    provide a detailed description of the table. Then, include the table
    in markdown format.

    Original Document Context:
    {document_context}

    Table Content:
    {table_content}

    Please provide:
    1. A comprehensive description of the table.
    2. The table in markdown format.
    """

    response = llm.invoke(
        [
            SystemMessage(
                content="You are a helpful assistant that describes tables "
                "and formats them in markdown."
            ),
            HumanMessage(content=prompt),
        ]
    )

    return response.content


main()
