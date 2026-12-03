from pathlib import Path
import sys

import streamlit as st

# Always make this app's own folder importable, even when Streamlit is
# launched from a different current working directory.
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# Streamlit imports Python modules (.py), not Jupyter notebooks (.ipynb).
required_modules = ["ingest.py", "rag_pipeline.py"]
missing_modules = [name for name in required_modules if not (PROJECT_DIR / name).is_file()]
if missing_modules:
    st.error(
        "Missing required Python files in the project folder: "
        + ", ".join(missing_modules)
        + ". Keep app.py, ingest.py, and rag_pipeline.py in the same folder."
    )
    st.stop()

from ingest import ingest_pdf, list_documents
from rag_pipeline import ask_university

st.set_page_config(
    page_title="University AI Assistant",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 University AI Assistant")
st.caption("Document-based University Knowledge System")

# Sidebar: document management
with st.sidebar:
    st.header("📚 Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload university PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process Documents", type="primary"):
        if uploaded_files:
            progress = st.progress(0)

            for i, uploaded_file in enumerate(uploaded_files):
                try:
                    with st.spinner(f"Processing {uploaded_file.name}..."):
                        message = ingest_pdf(uploaded_file)
                    st.success(message)
                except Exception as exc:
                    st.error(f"Failed: {uploaded_file.name} - {exc}")

                progress.progress((i + 1) / len(uploaded_files))
        else:
            st.warning("Please select PDF files first.")

    st.divider()
    st.subheader("Stored Documents")
    documents = list_documents()

    if documents:
        st.write(f"PDF files: {len(documents)}")
        for document in documents:
            st.write(f"📄 {document.name}")
    else:
        st.info("No PDFs stored yet.")

# Chat interface
st.header("💬 Ask the University Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("View Retrieved Sources"):
                for i, source in enumerate(message["sources"], start=1):
                    st.write(
                        f"[Source {i}] {source['document']} — Page {source['page']}"
                    )

question = st.chat_input("Ask a question about the university...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching university documents..."):
            try:
                result = ask_university(question)
                st.markdown(result["answer"])

                if result["sources"]:
                    with st.expander("View Retrieved Sources"):
                        for i, source in enumerate(result["sources"], start=1):
                            st.write(
                                f"[Source {i}] {source['document']} — Page {source['page']}"
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"]
                })
            except Exception as exc:
                st.error(f"Error: {exc}")
