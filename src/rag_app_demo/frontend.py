import hmac
import os
import uuid

import pandas as pd
import streamlit as st
from agent import create_documentation_agent
from document_processor import DocumentProcessor
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from streamlit_extras.bottom_container import bottom
from structure_visualizer import DocumentStructureVisualizer
from tools import create_search_tool
from utils.timer import timed
from vector_store import VectorStoreManager

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Document Intelligence Assistant", page_icon="📄", layout="wide"
)


@st.cache_resource
def get_vs_manager():
    return VectorStoreManager()


@st.cache_resource
def get_processor():
    return DocumentProcessor()


def extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def initialize_session_state():
    """Initialize all session state variables."""
    if "uploaded_files" not in st.session_state:
        st.session_state.uploaded_files = []
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None
    if "agent" not in st.session_state:
        st.session_state.agent = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "processing_status" not in st.session_state:
        st.session_state.processing_status = "not_started"
    if "docling_docs" not in st.session_state:
        st.session_state.docling_docs = []
    if "pdf_bytes" not in st.session_state:
        st.session_state.pdf_bytes = []
    if "active_table" not in st.session_state:
        st.session_state.active_table = None
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())


def process_and_index(uploaded_files, process_images: bool = False):
    """Process uploaded documents and create vector store."""
    try:
        # Step 1: Process documents with Docling
        with st.spinner("📄 Processing document with Docling..."):
            processor = get_processor()
            documents, docling_docs, pdf_bytes = processor.process_uploaded_files(
                uploaded_files
            )
            st.session_state.docling_docs = docling_docs
            st.session_state.pdf_bytes = pdf_bytes

        if not documents:
            st.error(
                "No documents were processed. Please check the files and try again."
            )
            return

        with timed("chunk -> vector store (total)"):
            # Step 2: Chunk and create vector store
            with st.spinner("✂️ Chunking documents..."):
                vs_manager = get_vs_manager()
                chunks, filename = vs_manager.chunk_documents(
                    docling_docs,
                    st.session_state.pdf_bytes,
                    process_images,
                )

            with st.spinner("🔢 Creating vector store..."):
                vectorstore = vs_manager.create_vectorstore(chunks, filename)
                st.session_state.vectorstore = vectorstore

        # Step 3: Create agent
        with st.spinner("🤖 Creating agent..."):
            search_tool = create_search_tool(vectorstore)
            agent = create_documentation_agent([search_tool])
            st.session_state.agent = agent

        st.session_state.processing_status = "completed"
        st.session_state.active_table = filename
        st.success("✅ Documents indexed! You can now chat with them below.")

    except Exception as e:  # noqa: BLE001
        st.error(f"❌ Error: {e!s}")
        st.session_state.processing_status = "error"


def load_existing_table(table_name: str):
    """Load an already-indexed table into the vector store and rebuild the agent."""
    try:
        with st.spinner(f"📂 Loading {table_name}..."):
            vs_manager = get_vs_manager()
            vectorstore = vs_manager.load_vectorstore(table_name)
            st.session_state.vectorstore = vectorstore

            search_tool = create_search_tool(vectorstore)
            st.session_state.agent = create_documentation_agent([search_tool])

        st.session_state.active_table = table_name
        st.session_state.messages = []  # new document, fresh chat
        st.session_state.processing_status = "completed"
    except Exception as e:  # noqa: BLE001
        st.error(f"❌ Error loading {table_name}: {e!s}")
        st.session_state.processing_status = "error"


def render_sidebar():
    """Render the sidebar with setup controls."""
    with st.sidebar:
        st.title("⚙️ Setup")

        st.markdown(
            """
            <style>
            [data-testid="stFileUploader"] button[aria-label="Add files"] {
                display: none !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

        # File uploader
        uploaded_files = st.file_uploader(
            "Upload Document",
            type=["pdf", "docx"],
            accept_multiple_files=False,
            help="Upload PDF or Word (DOCX)",
        )

        # Show uploaded files count
        if uploaded_files:
            st.info("📊 File uploaded successfully")

            # List uploaded files
            with st.expander("📁 Uploaded Files"):
                # for file in uploaded_files:
                st.write(f"- {uploaded_files.name} ({uploaded_files.type})")

            # Process button
            process_images = st.checkbox(
                "🖼️ Process images",
                value=False,
                help="Also extract and process images when indexing (slower).",
            )

            # Process button
            if st.button("🚀 Process & Index", use_container_width=True):
                st.session_state.uploaded_files = [uploaded_files]
                process_and_index([uploaded_files], process_images=process_images)

        # Indexed documents
        st.divider()
        st.subheader("📁 Indexed Documents")

        tables = get_vs_manager().list_tables()
        if not tables:
            st.caption("No indexed documents yet.")
        for name in tables:
            is_active = name == st.session_state.active_table
            if st.button(
                f"{'✅ ' if is_active else '📄 '}{name}",
                key=f"load_{name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                load_existing_table(name)
                st.rerun()
        # Status indicator
        st.divider()
        st.subheader("📊 Status")

        if st.session_state.processing_status == "not_started":
            st.info("Ready to start")
        elif st.session_state.processing_status == "completed":
            st.success("✅ Ready to chat!")
        elif st.session_state.processing_status == "error":
            st.error("❌ Error occurred")


def render_structure_viz():
    """Render document structure visualization."""
    st.title("📊 Document Structure")

    if not st.session_state.docling_docs:
        st.info(
            "👈 Please upload and process your documents first to see their structure!"
        )
        return

    # Document selector
    doc_names = [doc["filename"] for doc in st.session_state.docling_docs]
    selected_doc_name = st.selectbox("Select document to analyze:", doc_names)

    # Get selected document
    selected_doc_data = next(
        (
            doc
            for doc in st.session_state.docling_docs
            if doc["filename"] == selected_doc_name
        ),
        None,
    )

    if not selected_doc_data:
        return

    # Create visualizer
    visualizer = DocumentStructureVisualizer(
        selected_doc_data["doc"], st.session_state.pdf_bytes
    )

    # Display structure in tabs
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📑 Summary", "🏗️ Hierarchy", "📊 Tables", "🖼️ Images"]
    )

    with tab1:
        st.subheader("Document Summary")
        summary = visualizer.get_document_summary()

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Pages", summary["num_pages"])
        with col2:
            st.metric("Tables", summary["num_tables"])
        with col3:
            st.metric("Images", summary["num_pictures"])
        with col4:
            st.metric("Text Items", summary["num_texts"])

        st.subheader("Content Types")
        text_types_df = pd.DataFrame(
            [
                {"Type": k, "Count": v}
                for k, v in sorted(summary["text_types"].items(), key=lambda x: -x[1])
            ]
        )
        st.dataframe(text_types_df, use_container_width=True)

    with tab2:
        st.subheader("Document Hierarchy")
        hierarchy = visualizer.get_document_hierarchy()

        if hierarchy:
            for item in hierarchy:
                indent = "  " * (item["level"] - 1)
                st.markdown(f"{indent}**{item['text']}** _(Page {item['page']})_")
        else:
            st.info("No hierarchical structure detected")

    with tab3:
        st.subheader("Tables")
        tables_info = visualizer.get_tables_info(st.session_state.pdf_bytes)

        if tables_info:
            for table_data in tables_info:
                st.markdown(
                    f"### Table {table_data['table_number']} (Page {table_data['pages']})"
                )

                if table_data["caption"]:
                    st.caption(table_data["caption"])

                if not table_data["is_empty"]:
                    st.dataframe(table_data["dataframe"], use_container_width=True)
                else:
                    st.info("Table is empty")

                st.divider()
        else:
            st.info("No tables found in this document")

    with tab4:
        st.subheader("Images")
        pictures_info = visualizer.get_pictures_info()

        if pictures_info:
            for pic_data in pictures_info:
                st.markdown(
                    f"**Image {pic_data['picture_number']}** (Page {pic_data['page']})"
                )

                if pic_data["caption"]:
                    st.caption(pic_data["caption"])

                # Display the actual image if available
                if pic_data["pil_image"] is not None:
                    st.image(pic_data["pil_image"], use_container_width=True)
                else:
                    st.info("Image data not available")

                # Show bounding box info
                if pic_data["bounding_box"]:
                    bbox = pic_data["bounding_box"]
                    with st.expander("📐 Position Details"):
                        st.text(
                            f"Position: ({bbox['left']:.1f}, {bbox['top']:.1f}) - ({bbox['right']:.1f}, {bbox['bottom']:.1f})"
                        )

                st.divider()
        else:
            st.info("No images found in this document")


def render_chat():
    """Render the chat interface."""
    # Check if agent is ready
    if st.session_state.agent is None:
        st.info("👈 Please upload and process your documents in the sidebar first!")
        st.markdown(
            """
        ### How to use:
        1. Upload your documents in the sidebar (PDF, DOCX, PPTX, or HTML)
        2. Click "Process & Index" and wait for processing
        3. Start asking questions about your documents!

        ### What you can do:
        - Ask questions about document content
        - Compare information across multiple documents
        - Extract specific data or insights
        - Summarize document sections
        """
        )
        return

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                st.empty()  # matches status_placeholder
                with st.empty().container():  # matches message_placeholder.container()
                    st.markdown(message["content"])
            else:
                st.markdown(message["content"])

    # Chat input in bottom container (attempt to fix positioning in tabs)
    with bottom():
        prompt = st.chat_input("Ask a question about your documents...")

    if prompt:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get agent response
        with st.chat_message("assistant"):
            # Create status and message placeholders
            status_placeholder = st.empty()
            message_placeholder = st.empty()

            try:
                # Create config with thread ID for conversation memory
                config = {"configurable": {"thread_id": st.session_state.thread_id}}

                # Generator function for real-time streaming
                def generate_response():
                    """Generator that yields tokens from LangGraph stream."""
                    status_placeholder.markdown("🤔 **Thinking...**")
                    first_content_token = True
                    tool_call_detected = False
                    final_answer_started = False

                    # Stream with "messages" mode for real LLM tokens
                    for msg, metadata in st.session_state.agent.stream(
                        {"messages": [HumanMessage(content=prompt)]},
                        config=config,
                        stream_mode="messages",
                    ):
                        # Check which node is streaming
                        langgraph_node = metadata.get("langgraph_node", "")

                        # Skip tool outputs entirely (they contain the search results, not answer tokens)
                        if (
                            "tools" in langgraph_node.lower()
                            or "tool" in langgraph_node.lower()
                        ):
                            if not tool_call_detected:
                                status_placeholder.markdown(
                                    "🔍 **Searching documents...**"
                                )
                                tool_call_detected = True
                            continue  # Skip all tool messages

                        # Only stream content from the "agent" node (the LLM's response)
                        if (
                            "agent" in langgraph_node.lower()
                            and msg.content
                            and tool_call_detected
                            and hasattr(msg, "content")
                        ):
                            content = extract_text(msg.content)

                            # Only yield non-empty content tokens
                            if content:
                                # Update status on first content token
                                if first_content_token:
                                    status_placeholder.markdown(
                                        "💬 Generating answer..."
                                    )
                                    first_content_token = False
                                    final_answer_started = True

                                # Yield the token only if we're in final answer mode
                                if final_answer_started:
                                    yield content

                    # Clear status when streaming is complete
                    status_placeholder.empty()

                # Use st.write_stream for automatic token-by-token display
                with message_placeholder.container():
                    full_response = st.write_stream(generate_response())

            except Exception as e:  # noqa: BLE001
                import traceback

                error_details = traceback.format_exc()
                print(f"Chat error: {error_details}")  # Log to console
                error_msg = f"❌ Error: {e!s}"
                status_placeholder.empty()
                message_placeholder.markdown(error_msg)
                full_response = error_msg

        # Add assistant response to history
        st.session_state.messages.append(
            {"role": "assistant", "content": full_response}
        )


def require_login():
    """Show a centered login box until the password is correct."""
    pw = os.getenv("APP_PASSWORD")
    if not pw or st.session_state.get("authenticated"):
        return

    st.write("")  # small top spacer
    st.write("")
    _, col, _ = st.columns([1, 1, 1])
    with col:
        st.markdown("### 🔒 Sign in")
        with st.form("login_form"):
            entered = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log in", use_container_width=True)
        if submitted:
            if hmac.compare_digest(entered.encode(), pw.encode()):
                st.session_state.authenticated = True
                st.rerun()  # redraw without the login box
            else:
                st.error("Wrong password")
    st.stop()  # nothing below renders until logged in


def main():
    """Main application function."""
    require_login()
    initialize_session_state()
    render_sidebar()

    # Create tabs for different views
    tab1, tab2 = st.tabs(["💬 Chat", "📊 Document Structure"])

    with tab1:
        render_chat()

    with tab2:
        render_structure_viz()


if __name__ == "__main__":
    main()
