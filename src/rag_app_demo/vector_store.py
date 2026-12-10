"""
Vector store management for document storage and retrieval.
"""

import base64
import io
import os
import threading
from pathlib import Path

import lancedb
from docling.chunking import HybridChunker
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from sentence_transformers import CrossEncoder
from structure_visualizer import DocumentStructureVisualizer

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536
db = lancedb.connect("data/lancedb")
_rules_lock = threading.Lock()
_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512)
    return _reranker


class VectorStoreManager:
    """Manages document chunking, embedding, and vector storage."""

    def __init__(self):
        """Initialize the vector store manager."""
        self.embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        self.processed_chunks = []
        self.reranker = get_reranker()

    def chunk_documents(
        self, documents: list[Document], pdf_bytes, process_images: bool = False
    ):
        """
        Split documents into smaller chunks for better retrieval.

        Args:
            documents: List of documents to chunk

        Returns:
            List of chunked documents
        """
        print(f"✂️ Chunking {len(documents)} documents...")
        self.processed_chunks = []
        if documents[0]["filename"] in db.table_names():
            db.drop_table(documents[0]["filename"])
            print("Documents table dropped.")
        else:
            print("Documents table does not exist.")
        for item in documents:
            metadata = {
                "filename": item["filename"],
            }
            self.processed_chunks.extend(chunk_tables(item["doc"], metadata, pdf_bytes))
            self.processed_chunks.extend(chunk_text(item["doc"]))
            if process_images:
                self.processed_chunks.extend(chunk_images(item["doc"], metadata))

        print(f"✅ Created {len(self.processed_chunks)} chunks")
        return self.processed_chunks, documents[0]["filename"]

    def create_vectorstore(self, chunks: list[dict], filename: str):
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

        if filename in db.table_names():
            table = db.open_table(filename)
            table.add(rows)  # append
        else:
            table = db.create_table(filename, data=rows)

        return LanceStore(table, self.embeddings, self.reranker)

    def list_tables(self) -> list[str]:
        """Return the names of all indexed documents (one table per file)."""
        return sorted(db.table_names())

    def get_table_chunks(self, table_name: str) -> list[dict]:
        rows = db.open_table(table_name).to_arrow().to_pylist()
        return [
            r for r in rows if (r.get("metadata") or {}).get("content_type") == "table"
        ]

    def load_vectorstore(self, table_name: str):
        """Open an existing table without re-processing the file."""
        return LanceStore(db.open_table(table_name), self.embeddings, self.reranker)

    def get_rules(self, table_name: str) -> list[str]:
        rows = db.open_table(table_name).to_arrow().to_pylist()
        return [r["text"] for r in rows]

    def save_rules(self, table_name: str, texts: list[str]) -> int:
        texts = [t.strip() for t in texts if t.strip()]
        if not texts:
            raise ValueError("Keep at least one rule group.")

        with _rules_lock:
            old = db.open_table(table_name).to_arrow().to_pylist()
            template = (old[0].get("metadata") or {}) if old else {}
            meta_by_text = {r["text"]: r.get("metadata") or template for r in old}

            vectors = self.embeddings.embed_documents(
                texts
            )  # before touching the table
            rows = [
                {
                    "text": t,
                    "vector": v,
                    "metadata": meta_by_text.get(t)
                    or {**template, "title": t.splitlines()[0]},
                }
                for t, v in zip(texts, vectors)
            ]
            db.create_table(table_name, data=rows, mode="overwrite")
        return len(rows)


# Initialize the Ollama Llama model
llm = ChatOpenAI(model="gpt-6-luna", reasoning={"effort": "low"})
vision_llm = ChatOpenAI(model="gpt-6-luna", reasoning={"effort": "low"})


def chunk_tables(doc, metadata, pdf_bytes):
    visualizer = DocumentStructureVisualizer(doc)
    tables = visualizer.get_tables_info(pdf_bytes)

    chunks = []

    for index, item in enumerate(tables, start=1):
        print("table_index", index)

        parts = split_table_rows(item["dataframe"])
        for n, body in enumerate(parts, start=1):
            if len(parts) > 1:
                body = f"{body}"

            chunks.append(
                {
                    "text": get_table_description(item, body=body),
                    "metadata": {
                        **metadata,
                        "page_numbers": item["pages"],
                        "title": item["heading"],
                        "content_type": "table",
                        "caption": item["caption"],
                    },
                }
            )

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
                    ),
                    "title": (chunk.meta.headings[0] if chunk.meta.headings else None),
                    "content_type": "text",
                    "caption": None,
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

    for index, item in enumerate(images[-1:], start=len(images) - 1):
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
                "page_numbers": [item["page"]] if item["page"] is not None else [],
                "caption": item["caption"],
                "filename": metadata["filename"],
                "title": None,
            },
        }

        chunks.append(element)

    return chunks


def get_table_description(
    item: dict, document_context: str = "", body: str | None = None
) -> str:
    df = item["dataframe"]

    header = []

    if item.get("caption"):
        header.append(f"Caption: {item['caption']}")

    if item.get("heading_path"):
        header.append(f"Section: {' > '.join(item['heading_path'])}")

    sections = [
        "\n".join(header),
        body if body is not None else (table_to_text(df) or "The table is empty."),
    ]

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
            lines.append("| ".join(f"{h}: {v}" for h, v in zip(headers, values) if v))
        elif len(values) == 2:
            lines.append(f"{values[0]}: {values[1]}")
        else:
            lines.append(" | ".join(values))

    return "\n".join(lines)


MAX_TABLE_CHARS = 1500  # ~375 tokens; stays under the reranker's max_length=512 with room for the query


def split_table_rows(df, max_chars: int = MAX_TABLE_CHARS) -> list[str]:
    lines = [l for l in table_to_text(df).split("\n") if l.strip()]
    if not lines:
        return []

    groups, current, size = [], [], 0
    for line in lines:
        if current and size + len(line) + 1 > max_chars:
            groups.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    if current:
        groups.append("\n".join(current))
    return groups


def get_image_description(pill_image, item):
    # Convert PIL image to base64
    buffer = io.BytesIO()
    pill_image.save(buffer, format="PNG")

    image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    summary = []
    if item.get("heading_path"):
        summary.append(f"Section: {' - '.join(item['heading_path'])}")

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

    return message_text(response)


def message_text(response) -> str:
    content = response.content
    if isinstance(content, str):
        return content
    # list of blocks, e.g. [{"type": "text", "text": "..."}]
    return "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") in ("text", "output_text")
    )


class LanceStore:
    def __init__(self, table, embeddings, reranker=None):
        self.table = table
        self.embeddings = embeddings
        self.reranker = reranker  # load once, reuse across stores

    def similarity_search(
        self, query: str, k: int = 4, fetch_k: int = 20
    ) -> list[Document]:
        qvec = self.embeddings.embed_query(query)
        n = fetch_k if self.reranker else k
        rows = self.table.search(qvec).distance_type("cosine").limit(n).to_list()
        if not rows:
            return []

        if self.reranker:
            scores = self.reranker.predict([(query, r["text"]) for r in rows])
            rows = [
                r
                for _, r in sorted(zip(scores, rows), key=lambda x: x[0], reverse=True)
            ]

        return [
            Document(page_content=r["text"], metadata=r.get("metadata") or {})
            for r in rows[:k]
        ]
