import streamlit as st
import os
import json
import datetime
from dotenv import load_dotenv
from src.loader import load_pdf
from src.chunking import split_documents
from src.embeddings import get_embedding_model
from src.retrieval import build_vectorstore, search_docs
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-PDF RAG Chatbot",
    page_icon="📚",
    layout="wide"
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.feature-badge {
    background: #1f77b4; color: white; padding: 2px 8px;
    border-radius: 10px; font-size: 12px; margin: 2px;
}
.stat-box {
    background: #f0f2f6; border-radius: 8px;
    padding: 10px; text-align: center; margin: 4px;
}
</style>
""", unsafe_allow_html=True)

st.title("📚 Multi-PDF RAG Chatbot")
st.markdown("Upload **multiple PDFs** and ask questions with **Memory**, **Summarization** & **Export**.")

# ─── Session State ─────────────────────────────────────────────────────────────
defaults = {
    "vectorstore": None,
    "chat_history": [],
    "pdf_processed": False,
    "processed_files": [],
    "embedding_model": None,
    "total_chunks": 0,
    "memory": {"messages": []},
    "total_questions": 0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Google API Key", type="password", value=os.getenv("GOOGLE_API_KEY", ""))

    st.markdown("---")
    st.header("📁 Upload PDFs")
    uploaded_files = st.file_uploader(
        "Choose PDF files (multiple allowed)",
        type=["pdf"],
        accept_multiple_files=True
    )

    chunk_size = st.slider("Chunk Size", 500, 2000, 1000, 100)
    chunk_overlap = st.slider("Chunk Overlap", 0, 500, 200, 50)
    top_k = st.slider("Top K Results", 1, 10, 3)

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        process_btn = st.button("🔄 Process PDFs", use_container_width=True)
    with col2:
        add_btn = st.button("➕ Add to KB", use_container_width=True)

    if st.session_state.pdf_processed:
        st.markdown("---")
        if st.button("🗑️ Clear All & Reset", use_container_width=True):
            for k, v in defaults.items():
                st.session_state[k] = v
            st.session_state.memory = {"messages": []}
            st.rerun()

    if st.session_state.processed_files:
        st.markdown("---")
        st.markdown("### 📂 Loaded Files")
        for fname in st.session_state.processed_files:
            st.markdown(f"✅ {fname}")
        st.info(f"🧩 Total chunks: {st.session_state.total_chunks}")


# ─── Helper: Process Files ─────────────────────────────────────────────────────
def process_uploaded_files(files, chunk_size, chunk_overlap, merge_with_existing=False):
    all_chunks = []
    loaded_names = []
    progress = st.sidebar.progress(0)
    status = st.sidebar.empty()

    for i, uploaded_file in enumerate(files):
        if uploaded_file.name in st.session_state.processed_files:
            st.sidebar.warning(f"⚠️ '{uploaded_file.name}' already loaded, skipping.")
            continue

        status.write(f"📖 Loading {uploaded_file.name}...")
        os.makedirs("data", exist_ok=True)
        pdf_path = f"data/{uploaded_file.name}"
        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        documents = load_pdf(pdf_path)
        for doc in documents:
            doc.metadata["filename"] = uploaded_file.name

        status.write(f"✂️ Chunking {uploaded_file.name}...")
        chunks = split_documents(documents, chunk_size, chunk_overlap)
        all_chunks.extend(chunks)
        loaded_names.append(uploaded_file.name)
        progress.progress((i + 1) / len(files))

    progress.empty()
    status.empty()

    if not all_chunks:
        return False

    status.write("🧠 Creating embeddings...")
    if st.session_state.embedding_model is None:
        st.session_state.embedding_model = get_embedding_model()

    if merge_with_existing and st.session_state.vectorstore is not None:
        st.session_state.vectorstore.add_documents(all_chunks)
    else:
        st.session_state.vectorstore = build_vectorstore(all_chunks, st.session_state.embedding_model)

    st.session_state.processed_files.extend(loaded_names)
    st.session_state.total_chunks += len(all_chunks)
    st.session_state.pdf_processed = True
    if not merge_with_existing:
        st.session_state.chat_history = []
        st.session_state.memory = {"messages": []}
        st.session_state.total_questions = 0
    status.empty()
    return True, loaded_names, len(all_chunks)


# ─── Process Button ────────────────────────────────────────────────────────────
if process_btn:
    if not api_key:
        st.sidebar.error("❌ Please enter your Google API Key.")
    elif not uploaded_files:
        st.sidebar.error("❌ Please upload at least one PDF.")
    else:
        os.environ["GOOGLE_API_KEY"] = api_key
        st.session_state.vectorstore = None
        st.session_state.processed_files = []
        st.session_state.total_chunks = 0
        st.session_state.embedding_model = None
        with st.sidebar:
            with st.spinner("Processing PDFs..."):
                try:
                    result = process_uploaded_files(uploaded_files, chunk_size, chunk_overlap, merge_with_existing=False)
                    if result:
                        _, names, chunks = result
                        st.success(f"✅ Processed {len(names)} file(s), {chunks} chunks indexed!")
                except Exception as e:
                    st.error(f"❌ Error: {e}")

if add_btn:
    if not api_key:
        st.sidebar.error("❌ Please enter your Google API Key.")
    elif not uploaded_files:
        st.sidebar.error("❌ Please upload PDF(s) to add.")
    elif not st.session_state.pdf_processed:
        st.sidebar.error("❌ Process at least one PDF first.")
    else:
        os.environ["GOOGLE_API_KEY"] = api_key
        with st.sidebar:
            with st.spinner("Adding to knowledge base..."):
                try:
                    result = process_uploaded_files(uploaded_files, chunk_size, chunk_overlap, merge_with_existing=True)
                    if result:
                        _, names, chunks = result
                        st.success(f"✅ Added {len(names)} file(s), {chunks} new chunks!")
                except Exception as e:
                    st.error(f"❌ Error: {e}")


# ─── Main Area ─────────────────────────────────────────────────────────────────
if st.session_state.pdf_processed and st.session_state.vectorstore:

    # ── Stats Row ──
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📄 PDFs Loaded", len(st.session_state.processed_files))
    c2.metric("🧩 Total Chunks", st.session_state.total_chunks)
    c3.metric("💬 Questions Asked", st.session_state.total_questions)
    c4.metric("🧠 Memory Messages", len(st.session_state.memory["messages"]))

    st.markdown("---")

    # ── Tabs: Chat | Summarize | Export ──
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "📝 Summarize PDF", "📥 Export Chat"])

    # ════════════════════════════════════════
    # TAB 1 — CHAT WITH MEMORY
    # ════════════════════════════════════════
    with tab1:
        st.markdown("#### 💬 Chat — Ask questions across all loaded PDFs")
        st.caption("🧠 Memory is ON — the chatbot remembers your previous questions in this session.")

        # Display chat history
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input(f"Ask a question across {len(st.session_state.processed_files)} PDF(s)...")

        if question:
            if not api_key:
                st.error("❌ API Key missing.")
            else:
                os.environ["GOOGLE_API_KEY"] = api_key
                st.session_state.chat_history.append({"role": "user", "content": question})
                st.session_state.total_questions += 1

                with st.chat_message("user"):
                    st.markdown(question)

                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            # Retrieve relevant chunks
                            docs = search_docs(st.session_state.vectorstore, question, k=top_k)
                            context = "\n\n".join([
                                f"[Source: {doc.metadata.get('filename', 'unknown')} | Page {doc.metadata.get('page', 0) + 1}]\n{doc.page_content}"
                                for doc in docs
                            ])

                            # Build conversation history string
                            history_messages = st.session_state.memory["messages"]
                            history_str = ""
                            if history_messages:
                                history_str = "Previous conversation:\n"
                                for msg in history_messages[-6:]:  # last 3 exchanges
                                    if isinstance(msg, HumanMessage):
                                        history_str += f"Human: {msg.content}\n"
                                    elif isinstance(msg, AIMessage):
                                        history_str += f"Assistant: {msg.content}\n"
                                history_str += "\n"

                            prompt = f"""You are a helpful assistant that answers questions based on document context.
The context may come from multiple PDF documents.
Use the context and conversation history to give accurate, detailed answers.
Mention which document the information comes from when relevant.

{history_str}
Document Context:
{context}

Current Question: {question}

Answer:"""

                            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
                            response = llm.invoke(prompt)
                            answer = response.content

                            st.markdown(answer)

                            # Save to memory
                            st.session_state.memory["messages"].append(HumanMessage(content=question))
                            st.session_state.memory["messages"].append(AIMessage(content=answer))

                            with st.expander("📚 Source Chunks Used"):
                                for i, doc in enumerate(docs):
                                    fname = doc.metadata.get('filename', 'unknown')
                                    page = doc.metadata.get('page', 0) + 1
                                    st.markdown(f"**Chunk {i+1}** — 📄 `{fname}` | Page {page}")
                                    st.text(doc.page_content[:300] + "...")
                                    st.divider()

                            st.session_state.chat_history.append({"role": "assistant", "content": answer})
                            st.rerun()

                        except Exception as e:
                            error_msg = f"❌ Error: {e}"
                            st.error(error_msg)

    # ════════════════════════════════════════
    # TAB 2 — SUMMARIZE PDF
    # ════════════════════════════════════════
    with tab2:
        st.markdown("#### 📝 Summarize any loaded PDF in one click")

        selected_file = st.selectbox(
            "Choose a PDF to summarize",
            st.session_state.processed_files
        )

        summary_type = st.radio(
            "Summary Type",
            ["Brief (3-5 sentences)", "Detailed (Key topics & points)", "Bullet Points"],
            horizontal=True
        )

        if st.button("✨ Generate Summary", use_container_width=True):
            if not api_key:
                st.error("❌ API Key missing.")
            else:
                os.environ["GOOGLE_API_KEY"] = api_key
                with st.spinner(f"Summarizing {selected_file}..."):
                    try:
                        # Get chunks from the selected file
                        all_docs = search_docs(
                            st.session_state.vectorstore,
                            f"summary overview introduction conclusion of {selected_file}",
                            k=8
                        )
                        file_docs = [d for d in all_docs if d.metadata.get("filename") == selected_file]
                        if not file_docs:
                            file_docs = all_docs

                        context = "\n\n".join([doc.page_content for doc in file_docs])

                        if summary_type == "Brief (3-5 sentences)":
                            style = "Write a brief 3-5 sentence summary."
                        elif summary_type == "Detailed (Key topics & points)":
                            style = "Write a detailed summary covering all key topics, main points, and important details."
                        else:
                            style = "Write a summary as clear bullet points covering all main topics."

                        summary_prompt = f"""You are an expert document summarizer.
{style}
Based on the following content from '{selected_file}':

{context}

Summary:"""

                        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
                        response = llm.invoke(summary_prompt)

                        st.success(f"✅ Summary of **{selected_file}**")
                        st.markdown(response.content)

                        # Download summary button
                        summary_text = f"Summary of: {selected_file}\nGenerated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}\nType: {summary_type}\n\n{response.content}"
                        st.download_button(
                            "⬇️ Download Summary as TXT",
                            data=summary_text,
                            file_name=f"summary_{selected_file.replace('.pdf','')}.txt",
                            mime="text/plain"
                        )

                    except Exception as e:
                        st.error(f"❌ Error: {e}")

    # ════════════════════════════════════════
    # TAB 3 — EXPORT CHAT HISTORY
    # ════════════════════════════════════════
    with tab3:
        st.markdown("#### 📥 Export your chat history")

        if not st.session_state.chat_history:
            st.info("No chat history yet. Ask some questions in the Chat tab first!")
        else:
            st.success(f"✅ {len([m for m in st.session_state.chat_history if m['role'] == 'user'])} questions in history")

            # Preview
            with st.expander("👁️ Preview Chat History"):
                for msg in st.session_state.chat_history:
                    icon = "🧑" if msg["role"] == "user" else "🤖"
                    st.markdown(f"**{icon} {msg['role'].capitalize()}:** {msg['content']}")
                    st.divider()

            st.markdown("##### Choose export format:")
            col1, col2 = st.columns(2)

            # ── Export as TXT ──
            with col1:
                lines = [
                    "=" * 60,
                    "PDF RAG CHATBOT — CONVERSATION EXPORT",
                    f"Exported: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                    f"PDFs Used: {', '.join(st.session_state.processed_files)}",
                    "=" * 60, ""
                ]
                for msg in st.session_state.chat_history:
                    icon = "YOU" if msg["role"] == "user" else "BOT"
                    lines.append(f"[{icon}]: {msg['content']}")
                    lines.append("")
                txt_content = "\n".join(lines)

                st.download_button(
                    "⬇️ Download as TXT",
                    data=txt_content,
                    file_name=f"chat_export_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )

            # ── Export as JSON ──
            with col2:
                export_data = {
                    "exported_at": datetime.datetime.now().isoformat(),
                    "pdfs_used": st.session_state.processed_files,
                    "total_chunks": st.session_state.total_chunks,
                    "conversation": st.session_state.chat_history
                }
                json_content = json.dumps(export_data, indent=2)

                st.download_button(
                    "⬇️ Download as JSON",
                    data=json_content,
                    file_name=f"chat_export_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.json",
                    mime="application/json",
                    use_container_width=True
                )

            # ── Clear chat only ──
            st.markdown("---")
            if st.button("🗑️ Clear Chat History Only", use_container_width=True):
                st.session_state.chat_history = []
                st.session_state.memory = {"messages": []}

                st.session_state.total_questions = 0
                st.success("✅ Chat history cleared. PDFs are still loaded.")
                st.rerun()

# ─── Welcome Screen ────────────────────────────────────────────────────────────
elif not st.session_state.pdf_processed:
    st.info("👈 Upload one or more PDFs and click **Process PDFs** in the sidebar to get started.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 🧠 Memory\nChatbot remembers your previous questions within the session for follow-up conversations.")
    with col2:
        st.markdown("### 📝 Summarize\nOne-click summary of any loaded PDF — brief, detailed, or bullet points.")
    with col3:
        st.markdown("### 📥 Export\nDownload your full conversation as TXT or JSON for sharing or review.")

    with st.expander("🏗️ How It Works"):
        st.markdown("""
        ```
        Multiple PDFs
         ↓
        Text Extraction + Filename Tagging
         ↓
        Chunking (RecursiveCharacterTextSplitter)
         ↓
        Embeddings (MiniLM all-MiniLM-L6-v2)
         ↓
        FAISS Vector Database
         ↓
        User Question + Conversation History
         ↓
        Similarity Search
         ↓
        Relevant Chunks + Memory Context
         ↓
        Gemini 2.5 Flash
         ↓
        Answer with Source Attribution
        ```
        """)
