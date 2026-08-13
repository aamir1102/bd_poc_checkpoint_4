import os
import tempfile
import uuid
import streamlit as st

from agent_graph import ask
from rag_core import (
    GOOGLE_EMBED_MODEL,
    GROQ_API_KEY,
    GROQ_CHAT_MODEL,
    QDRANT_COLLECTION,
    VECTOR_SIZE,
    add_documents,
    chunk_file,
)

# --------------------------------------------------------------- Page Setup ---
st.set_page_config(
    page_title="Multimodal RAG Assistant",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------------------------------------------- Custom Light Theme ---
st.markdown(
    """
    <style>
    /* Main Background & Base Typography */
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Page Header Badge */
    .badge-container {
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 0.75rem;
    }
    .badge {
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
        color: #ffffff;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.5px;
    }

    /* Auth Card (Sign-In Screen) */
    .auth-card {
        max-width: 450px;
        margin: 4rem auto 1.5rem auto;
        padding: 2.5rem;
        border-radius: 16px;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05);
    }

    /* Sidebar Customization */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    
    /* User Profile Card in Sidebar */
    .user-profile-box {
        background: #f1f5f9;
        padding: 14px 16px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        margin-bottom: 12px;
    }

    /* Source Pill Tags */
    .source-tag {
        display: inline-block;
        background-color: #f1f5f9;
        border: 1px solid #cbd5e1;
        color: #334155;
        border-radius: 6px;
        padding: 4px 10px;
        font-size: 0.8rem;
        margin: 3px 4px 3px 0;
        font-family: monospace;
    }

    /* Input & Button Refinements */
    .stButton>button {
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    
    /* Chat Message Padding & Borders */
    div[data-testid="stChatMessage"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02);
    }

    /* Tab Layout Fixes */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 40px;
        border-radius: 8px;
        padding: 0 16px;
        background-color: #f1f5f9;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2563eb !important;
        color: #ffffff !important;
    }
    </style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------- Auth Flow ---
if "user_id" not in st.session_state:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(
            """
            <div class="auth-card">
                <h2 style="text-align: center; margin-bottom: 0.5rem; color: #0f172a;">✨ Welcome</h2>
                <p style="text-align: center; color: #64748b; font-size: 0.9rem; margin-bottom: 1.5rem;">
                    Sign in with your User ID to load your personal document index and chat history.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.form("login_form", clear_on_submit=False):
            uid = st.text_input("User ID", placeholder="e.g. alex_dev")
            submitted = st.form_submit_button(
                "Continue →", use_container_width=True, type="primary"
            )
            if submitted:
                uid = uid.strip()
                if uid:
                    st.session_state.user_id = uid
                    st.session_state.thread_id = str(uuid.uuid4())
                    st.session_state.chat_log = []
                    st.rerun()
                else:
                    st.error("Please enter a valid User ID.")
    st.stop()

# ------------------------------------------------------- Sidebar Navigation ---
with st.sidebar:
    st.markdown("### ✨ **RAG Studio**")

    # User Profile Header
    st.markdown(
        f"""
        <div class="user-profile-box">
            <div style="font-size: 0.72rem; color: #64748b; font-weight: 600; letter-spacing: 0.5px;">ACTIVE USER</div>
            <div style="font-size: 1rem; font-weight: 600; color: #2563eb;">👤 {st.session_state.user_id}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("🚪 Switch Account", use_container_width=True):
        for k in ("user_id", "thread_id", "chat_log"):
            st.session_state.pop(k, None)
        st.rerun()

    st.divider()

    # Navigation Selection
    page = st.radio(
        "Navigation",
        ["💬 Chat Studio", "📥 Document Ingestion"],
        index=0,
        label_visibility="collapsed",
    )

    st.divider()

    # System Information
    st.markdown("**System Metadata**")
    st.caption(f"📦 **Collection:** `{QDRANT_COLLECTION}`")
    st.caption(f"🧠 **Embeddings:** `{GOOGLE_EMBED_MODEL}`")
    st.caption(f"🤖 **LLM Engine:** `{GROQ_CHAT_MODEL}`")

    if not GROQ_API_KEY:
        st.warning("⚠️ `GROQ_API_KEY` missing from `.env`")

    st.divider()

    if st.button("➕ New Conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chat_log = []
        st.toast("New chat session started!", icon="✨")
        st.rerun()

# ----------------------------------------------------- Session Setup ---
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "chat_log" not in st.session_state:
    st.session_state.chat_log = []

SUPPORTED_TYPES = [
    "pdf", "docx", "txt", "pptx", "csv", "xlsx", "xls", "png", "jpg",
    "jpeg", "bmp", "tiff", "webp", "py", "js", "ts", "java", "cpp",
    "c", "go", "rb", "php", "html", "css", "json", "sql",
]

# ------------------------------------------------ MAIN PAGE: INGEST ---
if "Document Ingestion" in page:
    st.markdown(
        """
        <div class="badge-container">
            <span class="badge">INGESTION PIPELINE</span>
        </div>
        <h2 style="margin-top:0; color: #0f172a;">Add Knowledge Base Documents</h2>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        f"Indexed items are isolated and tagged specifically for **'{st.session_state.user_id}'**. "
        "Other user sessions will not have access to these files."
    )

    uploaded_files = st.file_uploader(
        "Upload documents, images, or code",
        accept_multiple_files=True,
        type=SUPPORTED_TYPES,
        help="Supported: PDFs, Office Documents, Code files, Images (OCR)",
    )

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🚀 Process & Index Data", type="primary"):
        all_chunks = []
        tmp_dir = tempfile.mkdtemp()

        # Upload processing
        if uploaded_files:
            for uf in uploaded_files:
                fp = os.path.join(tmp_dir, uf.name)
                with open(fp, "wb") as f:
                    f.write(uf.getbuffer())
                with st.spinner(f"Processing `{uf.name}`..."):
                    try:
                        chunks = chunk_file(fp)
                        all_chunks.extend(chunks)
                        st.toast(
                            f"Parsed {uf.name} ({len(chunks)} chunks)", icon="✅"
                        )
                    except Exception as e:
                        st.error(f"Failed to process `{uf.name}`: {e}")

        # Vector Indexing
        if all_chunks:
            with st.spinner(
                f"Embedding {len(all_chunks)} chunks into Qdrant..."
            ):
                try:
                    add_documents(
                        all_chunks, user_id=st.session_state.user_id
                    )
                    st.success(
                        f"🎉 Indexed **{len(all_chunks)} chunk(s)** into "
                        f"`{QDRANT_COLLECTION}` for user **'{st.session_state.user_id}'**."
                    )
                except Exception as e:
                    msg = str(e)
                    if (
                        "dimension" in msg.lower()
                        or "vector size" in msg.lower()
                    ):
                        st.error(
                            f"**Vector Dimension Error:** {msg}\n\n"
                            f"The current collection `{QDRANT_COLLECTION}` dimensions do not match "
                            f"`{GOOGLE_EMBED_MODEL}` ({VECTOR_SIZE} dims). "
                            "Change the `QDRANT_COLLECTION` name in your `.env` to start a new vector space."
                        )
                    else:
                        st.error(f"Qdrant Indexing Error: {msg}")

            with st.expander("🔍 Preview Chunk Extracts"):
                for i, c in enumerate(all_chunks[:30]):
                    doc_type = c.metadata.get("type", "unknown")
                    page_num = c.metadata.get("page", None)
                    meta_info = f"Type: `{doc_type}`" + (
                        f" | Page: `{page_num}`" if page_num else ""
                    )

                    st.markdown(f"**Chunk #{i+1}** ({meta_info})")
                    st.code(
                        c.page_content[:300] + "..."
                        if len(c.page_content) > 300
                        else c.page_content,
                        language="text",
                    )
        else:
            st.warning("Please upload at least one file.")

# ------------------------------------------------- MAIN PAGE: CHAT ---
else:
    st.markdown(
        """
        <div class="badge-container">
            <span class="badge">AGENTIC MULTIMODAL RAG</span>
        </div>
        <h2 style="margin-top:0; margin-bottom: 0.25rem; color: #0f172a;">Chat Assistant Studio</h2>
        <p style="color: #64748b; font-size: 0.9rem; margin-bottom: 1.75rem;">
            Powered by multi-agent workflows: <code>Router → Retrieval/SQL/OCR → Synthesis</code>
        </p>
        """,
        unsafe_allow_html=True,
    )

    # Render Chat History
    for role, content, sources in st.session_state.chat_log:
        avatar = "👤" if role == "user" else "✨"
        with st.chat_message(role, avatar=avatar):
            st.markdown(content)
            if sources:
                with st.expander("📌 View Referenced Sources"):
                    for s in sources:
                        st.markdown(
                            f"<span class='source-tag'>📄 {s}</span>",
                            unsafe_allow_html=True,
                        )

    # ------------------ ON-THE-FLY CHAT ATTACHMENT WIDGET ------------------
    chat_images = st.file_uploader(
        "📎 Attach image(s) for a direct live question (Optional, bypasses vector database)",
        type=["png", "jpg", "jpeg", "webp", "tiff", "bmp"],
        accept_multiple_files=True,
        key="chat_image_uploader",
    )

    # Chat Input Field
    question = st.chat_input("Ask a question about your uploaded context or attached image(s)...")

    if question:
        # Append User Question
        st.session_state.chat_log.append(("user", question, None))
        with st.chat_message("user", avatar="👤"):
            st.markdown(question)

        # Handle temporary image writing if user attached live image(s)
        tmp_image_paths = []
        if chat_images:
            tmp_dir = tempfile.mkdtemp()
            for img in chat_images:
                img_fp = os.path.join(tmp_dir, img.name)
                with open(img_fp, "wb") as f:
                    f.write(img.getbuffer())
                tmp_image_paths.append(img_fp)

        # Generate Assistant Answer
        with st.chat_message("assistant", avatar="✨"):
            with st.status("Thinking & querying agent network...", expanded=False) as status:
                st.write("🔍 Routing query across agent nodes...")
                try:
                    result = ask(
                        question,
                        thread_id=st.session_state.thread_id,
                        user_id=st.session_state.user_id,
                        image_paths=tmp_image_paths,  # Passed directly to OCR node
                    )
                    status.update(
                        label="Response complete!",
                        state="complete",
                    )
                except Exception as e:
                    status.update(
                        label="Execution failed", state="error"
                    )
                    result = {
                        "answer": f"⚠️ **An error occurred:** {e}",
                        "sources": [],
                    }

            st.markdown(result["answer"])
            if result.get("sources"):
                with st.expander("📌 View Referenced Sources"):
                    for s in result["sources"]:
                        st.markdown(
                            f"<span class='source-tag'>📄 {s}</span>",
                            unsafe_allow_html=True,
                        )

        # Store in Log and Rerun
        st.session_state.chat_log.append(
            ("assistant", result["answer"], result["sources"])
        )
        st.rerun()