import hmac
import os
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from agent import create_documentation_agent
from document_processor import DocumentProcessor
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from structure_visualizer import DocumentStructureVisualizer
from table_validator import RULES_PATH, validate_document, validate_indexed
from tools import create_search_tool
from utils.pdf_helper import linkify_pages, save_pdf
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


def process_and_index(
    uploaded_files, process_images: bool = False, validate: bool = False
):
    try:
        with st.spinner("📄 Processing document..."):
            processor = get_processor()
            documents, docling_docs, pdf_bytes = processor.process_uploaded_files(
                uploaded_files
            )
            st.session_state.active_pdf = save_pdf(uploaded_files[0])
            st.session_state.docling_docs = docling_docs
            st.session_state.pdf_bytes = pdf_bytes

        if not documents:
            st.error(
                "No documents were processed. Please check the files and try again."
            )
            return

        # vs_manager = get_vs_manager()
        if validate:
            if Path(RULES_PATH).exists():
                with st.spinner("⚖️ Validating data..."):
                    report = validate_document(docling_docs[0]["doc"], pdf_bytes)

                if any(r["violations"] for r in report):
                    st.session_state.pending = {
                        "report": report,
                        "docling_docs": docling_docs,
                        "pdf_bytes": pdf_bytes,
                        "process_images": process_images,
                    }
                    st.rerun()
            else:
                st.warning("No rules table found, skipping validation.")

        index_documents(docling_docs, pdf_bytes, process_images)

    except Exception as e:  # noqa: BLE001
        st.error(f"❌ Error: {e!s}")
        st.session_state.processing_status = "error"


def index_documents(docling_docs, pdf_bytes, process_images):
    try:
        with timed("chunk -> vector store (total)"):
            with st.spinner("✂️ Chunking documents..."):
                vs_manager = get_vs_manager()
                chunks, filename = vs_manager.chunk_documents(
                    docling_docs, pdf_bytes, process_images
                )

            with st.spinner("🔢 Creating vector store..."):
                vectorstore = vs_manager.create_vectorstore(chunks, filename)
                st.session_state.vectorstore = vectorstore

        with st.spinner("🤖 Creating agent..."):
            search_tool = create_search_tool(vectorstore)
            st.session_state.agent = create_documentation_agent([search_tool])

        st.session_state.processing_status = "completed"
        st.session_state.active_table = filename
        notify("success", "✅ Documents indexed! You can now chat with them below.")

    except Exception as e:  # noqa: BLE001
        notify("error", f"❌ Error: {e!s}")
        st.session_state.processing_status = "error"


def load_existing_table(table_name: str):
    """Load an already-indexed table into the vector store and rebuild the agent."""
    try:
        with st.spinner(f"📂 Loading {table_name}..."):
            st.session_state.active_pdf = None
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

            # # List uploaded files
            # with st.expander("📁 Uploaded Files"):
            #     # for file in uploaded_files:
            #     st.write(f"- {uploaded_files.name} ({uploaded_files.type})")

            # Process button
            process_images = st.checkbox(
                "🖼️ Process images",
                value=False,
                help="Also extract and process images when indexing (slower).",
            )

            if st.button("🚀 Process with Validation", use_container_width=True):
                st.session_state.pop("notice", None)
                st.session_state.processing_status = "not_started"
                st.session_state.uploaded_files = [uploaded_files]
                st.session_state.process_request = (
                    [uploaded_files],
                    process_images,
                    True,
                )
                st.rerun()

            if st.button("🚀 Process without validation", use_container_width=True):
                st.session_state.pop("notice", None)
                st.session_state.processing_status = "not_started"
                st.session_state.uploaded_files = [uploaded_files]
                st.session_state.process_request = (
                    [uploaded_files],
                    process_images,
                    False,
                )
                st.rerun()
        slot = st.container()  # live steps appear here

        # job = st.session_state.pop("index_job", None)
        # if job:
        #     index_documents(
        #         job["docling_docs"], job["pdf_bytes"], job["process_images"]
        #     )

        req = st.session_state.pop("process_request", None)
        with slot:
            if req:
                process_and_index(*req)  # spinners and errors draw here
            notice = st.session_state.get("notice")
            if notice:
                getattr(st, notice[0])(notice[1])

        # Indexed documents
        st.divider()
        st.subheader("📁 Indexed Documents")

        tables = get_vs_manager().list_tables()
        if not tables:
            st.caption("No indexed documents yet.")
        for name in tables:
            is_active = name == st.session_state.active_table
            c_icon, c_name = st.columns([2, 8])
            if c_name.button(
                f"{'✅ ' if is_active else '📄 '}{name}",
                key=f"load_{name}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                load_existing_table(name)
            if c_icon.button("🔁", key=f"revalidate_{name}", help="Re-run validation"):
                revalidate(name)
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

        return slot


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
        1. Upload your documents in the sidebar (PDF, DOCX)
        2. Click "Process" and wait for processing
        3. Start asking questions about your documents!

        ### What you can do:
        - Ask questions about document content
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
                with st.empty().container():
                    st.markdown(
                        linkify_pages(
                            message["content"],
                            st.session_state.get("active_pdf")
                            or st.session_state.active_table,
                        ),
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(message["content"])

    # Chat input in bottom container (attempt to fix positioning in tabs)
    with st.bottom:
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

                # replace the streamed text with the linked version
                message_placeholder.markdown(
                    linkify_pages(full_response, st.session_state.active_table),
                    unsafe_allow_html=True,
                )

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


def _decide(choice: str):
    st.session_state.decision = choice


def render_validation_gate():
    panel = st.empty()  # created on every run, so it replaces the old panel at once

    decision = st.session_state.pop("decision", None)
    pending = st.session_state.get("pending")
    if not pending:
        return

    if decision == "close":
        st.session_state.pending = None
        return
    if decision == "continue":
        st.session_state.pending = None
        st.session_state.index_job = pending
        return
    if decision == "abort":
        st.session_state.pending = None
        st.session_state.docling_docs = []
        st.session_state.pdf_bytes = []
        notify("info", "Indexing aborted. Nothing was saved.")
        return

    with panel.container():
        broken = [r for r in pending["report"] if r["violations"]]
        st.warning(f"⚠️ {len(broken)} table(s) break rules.")

        for r in broken:
            label = f"Table {r['table_number']} (pages {r['pages']})"
            if r["heading"]:
                label += f" — {r['heading']}"
            with st.expander(label, expanded=True):
                for v in r["violations"]:
                    st.markdown(f"**Broken rule:** {v['rule']}")
                    st.markdown(f"**Evidence:** `{v['evidence']}`")
                    st.markdown(f"**Why:** {v['explanation']}")
                    st.divider()

        if pending.get("review"):
            csv_name = Path(pending["filename"]).stem + ".csv"
        else:
            csv_name = Path(pending["docling_docs"][0]["filename"]).stem + ".csv"

        if pending.get("review"):
            c1, c2 = st.columns(2)
            c1.download_button(
                "⬇️ Export CSV",
                data=report_to_csv(pending["report"]),
                file_name=Path(pending["filename"]).stem + ".csv",
                mime="text/csv",
                width="stretch",
            )
            c2.button("✖ Close", on_click=_decide, args=("close",), width="stretch")

        else:
            c1, c2, c3 = st.columns(3)
            c1.button(
                "✅ Continue indexing",
                on_click=_decide,
                args=("continue",),
                width="stretch",
            )
            c2.download_button(
                "⬇️ Export CSV",
                data=report_to_csv(pending["report"]),
                file_name=csv_name,
                mime="text/csv",
                width="stretch",
            )
            c3.button("🛑 Abort", on_click=_decide, args=("abort",), width="stretch")


def report_to_csv(report) -> bytes:
    rows = [
        {
            "table": r["table_number"],
            "pages": ", ".join(str(p) for p in r["pages"]),
            "section": r["heading"],
            "broken_rule": v["rule"],
            "evidence": v["evidence"],
            "explanation": v["explanation"],
        }
        for r in report
        for v in r["violations"]
    ]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")


def run_index_job(slot):
    job = st.session_state.pop("index_job", None)
    if not job:
        return
    with slot:
        index_documents(job["docling_docs"], job["pdf_bytes"], job["process_images"])
    st.rerun()


def revalidate(table_name: str):
    st.session_state.pop("notice", None)
    vs = get_vs_manager()

    def done(kind, text):
        notify(kind, text)
        st.rerun()

    if not Path(RULES_PATH).exists():
        done("error", "❌ Rules table not found.")
    chunks = vs.get_table_chunks(table_name)
    if not chunks:
        done(
            "info",
            "No table data found in this index. Re-upload the file to validate it.",
        )

    with st.spinner("⚖️ Validating data..."):
        report = validate_indexed(chunks)

    if any(r["violations"] for r in report):
        st.session_state.pending = {
            "report": report,
            "review": True,
            "filename": table_name,
        }
        st.rerun()
    done("success", "⚖️ No rule violations found.")


def render_rules_editor():
    st.title("📋 Validation Rules")
    vs = get_vs_manager()
    if not Path(RULES_PATH).exists():
        st.info("Rules table not found. Index your rules document first.")
        return

    # done = st.session_state.pop("rules_saved", None)
    # if done:
    #     st.success(f"✅ Saved {done} rule group(s). New validations use them.")

    ver = st.session_state.get("rules_ver", 0)  # new widget keys after each save
    rules = vs.get_rules(RULES_PATH)

    with st.form(f"rules_form_{ver}"):
        edited = []
        for i, text in enumerate(rules):
            edited.append(
                st.text_area(
                    f"Rule group {i + 1}",
                    text,
                    height=260,
                    key=f"rule_{ver}_{i}",
                    label_visibility="collapsed",
                )
            )
        saved = st.form_submit_button("💾 Save rules", width="stretch")

    status = st.empty()

    if saved:
        try:
            with status, st.spinner("💾 Saving rules and updating embeddings..."):
                n = vs.save_rules(RULES_PATH, edited)
            st.session_state.rules_ver = ver + 1
            st.session_state.rules_saved = n
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"❌ Could not save rules: {e!s}")


def main():
    """Main application function."""
    require_login()
    render_validation_gate()
    initialize_session_state()
    slot = render_sidebar()

    if st.session_state.get("pending"):
        return  # hide Chat and Document Structure while the user decides

    # Create tabs for different views
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "📊 Document Structure", "Rules Editor"])

    with tab1:
        render_chat()

    with tab2:
        render_structure_viz()

    with tab3:
        render_rules_editor()

    run_index_job(slot)


def notify(kind: str, text: str):
    """Queue a message for the sidebar status area."""
    st.session_state.notice = (kind, text)


if __name__ == "__main__":
    main()
