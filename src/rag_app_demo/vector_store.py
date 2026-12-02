"""
Vector store management for document storage and retrieval.
"""

import base64
import io
from pathlib import Path

import lancedb
from docling.chunking import HybridChunker
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
from structure_visualizer import DocumentStructureVisualizer

EMBEDDING_MODEL = "nomic-embed-text"
EMBEDDING_DIMENSION = 768
db = lancedb.connect("data/lancedb")
reranker = CrossEncoder("BAAI/bge-reranker-base")


class VectorStoreManager:
    """Manages document chunking, embedding, and vector storage."""

    def __init__(self):
        """Initialize the vector store manager."""
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            length_function=len,
        )
        self.processed_chunks = []

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """
        Split documents into smaller chunks for better retrieval.

        Args:
            documents: List of documents to chunk

        Returns:
            List of chunked documents
        """
        print(f"✂️ Chunking {len(documents)} documents...")
        self.processed_chunks = []
        if "documents" in db.table_names():
            db.drop_table("documents")
            print("Documents table dropped.")
        else:
            print("Documents table does not exist.")
        for item in documents:
            metadata = {"filename": item["filename"]}
            self.processed_chunks.extend(chunk_tables(item["doc"], metadata))
            self.processed_chunks.extend(chunk_text(item["doc"]))
            # self.processed_chunks.extend(chunk_images(item["doc"], metadata))

        print(f"✅ Created {len(self.processed_chunks)} chunks")
        return self.processed_chunks

    def create_vectorstore(self, chunks: list[dict]):
        print(f"🔢 Creating vector store with {len(chunks)} chunks...")

        texts = [c["text"] for c in chunks]
        vectors = self.embeddings.embed_documents(texts)

        rows = [
            {
                "text": c["text"],
                "vector": vec,
                "metadata": c["metadata"],
            }
            for c, vec in zip(chunks, vectors)
        ]

        if "documents" in db.table_names():
            table = db.open_table("documents")
            table.add(rows)  # append
        else:
            table = db.create_table("documents", data=rows)

        # print("Tables:", db.table_names())
        # print("Rows:", table.count_rows())
        return LanceStore(table, self.embeddings)


# Initialize the Ollama Llama model
llm = ChatOllama(model="qwen2.5:7b", temperature=0)
vision_llm = ChatOllama(model="qwen2.5vl:7b")


def chunk_tables(doc, metadata):
    visualizer = DocumentStructureVisualizer(doc)
    full = visualizer.get_tables_info()

    chunks = []

    for index, item in enumerate(full, start=1):
        print("table_index", index)

        description = get_table_description2(item)

        element = {
            "text": description,
            "metadata": metadata,
        }

        # print("element", element)
        chunks.append(element)

    return chunks


def chunk_text(doc):
    chunker = HybridChunker(merge_peers=True)

    text_chunks = list(chunker.chunk(dl_doc=doc))

    processed_chunks = []

    for chunk in text_chunks:
        # Exclude table chunks
        if any(
            str(item.label).lower().endswith("table") for item in chunk.meta.doc_items
        ):
            continue

        processed_chunks.append(
            {
                "text": chunker.contextualize(chunk),
                "metadata": {
                    "filename": (
                        chunk.meta.origin.filename if chunk.meta.origin else None
                    ),
                    "page_numbers": sorted(
                        {
                            prov.page_no
                            for item in chunk.meta.doc_items
                            for prov in item.prov
                        }
                    )
                    or None,
                    "title": (chunk.meta.headings[0] if chunk.meta.headings else None),
                },
            }
        )

    return processed_chunks


def chunk_images(doc, metadata):
    visualizer = DocumentStructureVisualizer(doc)
    images = visualizer.get_pictures_info()

    chunks = []
    image_dir = Path("data/images")
    image_dir.mkdir(parents=True, exist_ok=True)

    for index, item in enumerate(images[2:3], start=2):
        print("image_index", index)

        pil_image = item["pil_image"]

        filename = Path(metadata["filename"]).stem
        image_name = f"{filename}_image_{index}.png"

        image_path = image_dir / image_name

        # Save original image
        pil_image.save(image_path)

        # Generate description using Qwen-VL
        description = get_image_description(pil_image, item)

        element = {
            "text": description,
            "metadata": {
                "content_type": "image",
                "page": item["page"],
                "caption": item["caption"],
                "filename": metadata["filename"],
                "image_path": str(image_path),
            },
        }

        # print("image_element", element)
        chunks.append(element)

    return chunks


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


def get_table_description1(item: dict, document_context: str = "") -> str:
    df = item["dataframe"]
    rows, cols = df.shape

    title = f"Table {item['table_number']}"
    if item.get("caption"):
        title += f": {item['caption']}"

    summary = [title]

    if item.get("heading_path"):
        summary.append(f"Section: {' > '.join(item['heading_path'])}")
    if item.get("page") is not None:
        summary.append(f"Page: {item['page']}")

    summary.append(f"Size: {rows} rows x {cols} columns")

    if cols:
        summary.append(f"Columns: {', '.join(str(c) for c in df.columns)}")

    if not df.empty:
        # first column usually holds the row labels
        labels = [str(v).strip() for v in df.iloc[:, 0] if str(v).strip()]
        if labels:
            more = f" (+{len(labels) - 10} more)" if len(labels) > 10 else ""
            summary.append(f"{df.columns[0]} values: {', '.join(labels[:10])}{more}")

    sections = ["\n".join(summary)]

    if document_context:
        sections.append(f"Context:\n{document_context.strip()}")

    sections.append("The table is empty." if df.empty else df.to_markdown(index=False))

    return "\n\n".join(sections)


def get_table_description2(item: dict, document_context: str = "") -> str:
    df = item["dataframe"]

    title = f"Table {item['table_number']}"
    if item.get("caption"):
        title += f": {item['caption']}"

    header = [title]
    if item.get("heading_path"):
        header.append(f"Section: {' > '.join(item['heading_path'])}")
    if item.get("page") is not None:
        header.append(f"Page: {item['page']}")

    sections = ["\n".join(header), table_to_text(df) or "The table is empty."]

    if document_context:
        sections.append(f"Context:\n{document_context.strip()}")

    return "\n\n".join(sections)


def table_to_text(df) -> str:
    headers = [str(c).strip() for c in df.columns]
    headerless = headers == [str(i) for i in range(len(headers))]
    lines = []

    print("header", headers, headerless)

    for row in df.itertuples(index=False, name=None):
        values = [str(v).strip() for v in row]
        if not any(values):
            continue
        if not headerless:
            lines.append("; ".join(f"{h}: {v}" for h, v in zip(headers, values) if v))
        elif len(values) == 2:
            lines.append(f"{values[0]}: {values[1]}")
        else:
            lines.append(" | ".join(values))

    return "\n".join(lines)


def get_image_description(pill_image, item):
    # Convert PIL image to base64
    buffer = io.BytesIO()
    pill_image.save(buffer, format="PNG")

    image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    summary = []
    if item.get("heading_path"):
        summary.append(f"Section: {' > '.join(item['heading_path'])}")

    prompt = f"""
    The input provided is an IMAGE. Analyze its visual content and
    generate metadata optimized for image retrieval.

    The heading associated with this image is:
    "{summary}"

    Use this heading as contextual information to understand the
    subject and purpose of the image.Relate visible trends and patterns
    to the heading where relevant, but base all observations on the
    image. Do not infer missing labels, values, units, or trends.
    Mention any mismatch between the heading and image.

    Return the following:
    
    1. TITLE:
    Include the provided header exactly as written, followed by a clear and specific title describing what the image depicts.

    2. SUMMARY:
    A short but informative description (2–4 sentences) explaining
    the main subject, visible elements, and what the image represents.

    3. DETAILED DESCRIPTION:
    Explain the information conveyed by the image.

   - For diagrams: Identify components, labels, connections,
     relationships, directions, and how the system works.

   - For charts and graphs:
     - Identify the X-axis and Y-axis labels and units.
     - Describe the overall trend (increasing, decreasing,
       stable, fluctuating, or cyclical).
     - Highlight significant peaks, drops, outliers, and changes.
     - Explain comparisons between different series or categories.
     - Identify correlations or patterns visible in the data.
     - Mention important data points and approximate values
       when readable.
     - Explain the main insight or conclusion conveyed by the chart.

   - For flowcharts: Explain the sequence of steps, decisions,
     and direction of flow.

   - For technical drawings: Describe visible parts, their
     arrangement, dimensions, annotations, and functions.

   - For photographs: Describe the main objects, their positions,
     visible activities, and relevant surroundings.

   - Do not invent values, trends, or relationships that are
     not supported by the image.

    4. SEARCH KEYWORDS:
    Provide 8–15 relevant keywords and phrases, including:
    - Main subject and alternative names.
    - Important objects, components, or concepts.
    - Related terminology and common search phrases.
    - Terms users might use when searching for this image.

    Rules:
    - Treat the input as an image, not a text document.
    - Identify the actual subject rather than using a generic title.
    - Include only information supported by the image.
    - Use terminology people might naturally use when searching.
    - Avoid unnecessary detail and keyword repetition.
    - If the subject is unclear, mention the uncertainty.
    """

    response = vision_llm.invoke(
        [
            SystemMessage(
                content="You are an expert image analysis assistant. "
                "You analyze images from any domain and produce accurate, "
                "detailed, searchable descriptions of their visual content."
            ),
            HumanMessage(
                content=[
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_base64}"},
                    },
                ]
            ),
        ]
    )

    return response.content


# class LanceStore:
#     def __init__(self, table, embeddings):
#         self.table = table
#         self.embeddings = embeddings

#     def similarity_search(
#         self, query: str, k: int = 4, fetch_k: int = 20
#     ) -> list[Document]:
#          print("ranker", self.reranker, rows)
#         qvec = self.embeddings.embed_query(query)
#         limit = max(fetch_k, k) if self.reranker else k
#         rows = self.table.search(qvec).distance_type("cosine").limit(limit).to_list()

#         print("ranker", self.reranker, rows)

#         if self.reranker and rows:
#             ranked = self.reranker.rank(query, [r["text"] for r in rows], top_k=k)
#             rows = [rows[hit["corpus_id"]] for hit in ranked]
#         return [
#             Document(page_content=r["text"], metadata=r.get("metadata") or {})
#             for r in rows
#         ]


class LanceStore:
    def __init__(self, table, embeddings):
        self.table = table
        self.embeddings = embeddings

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        qvec = self.embeddings.embed_query(query)
        rows = self.table.search(qvec).distance_type("cosine").limit(k).to_list()
        # for r in rows:
        #     print(f"Distance: {r['_distance']:.4f}")
        return [
            Document(page_content=r["text"], metadata=r.get("metadata") or {})
            for r in rows
            # if r["_distance"] <= 0.70  # similarity threshold to be 30%
        ]
