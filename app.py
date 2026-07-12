import streamlit as st

from utils.loader import load_uploaded_files, remove_temp_files
from utils.rag import (
    load_model,
    load_embeddings,
    vectorstore_exists,
    create_chunks,
    create_vector_store,
    load_vector_store,
    search_documents,
    prepare_context_and_sources,
    generate_answer
)
from utils.prompts import build_prompt


st.set_page_config(
    page_title="Document Chatbot",
)


@st.cache_resource
def get_model():
    return load_model()


@st.cache_resource
def get_embeddings():
    return load_embeddings()


llm = get_model()
embeddings = get_embeddings()


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

if "pages_count" not in st.session_state:
    st.session_state.pages_count = 0

if "chunks_count" not in st.session_state:
    st.session_state.chunks_count = 0


with st.sidebar:
    st.title("Document Chatbot")

    st.markdown(
        "Upload documents, ask questions, view sources, and download your chat history."
    )

    st.markdown("---")

    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

    chat_text = ""

    for chat in st.session_state.chat_history:
        chat_text += f"Question: {chat['question']}\n"
        chat_text += f"Answer: {chat['answer']}\n"

        if "sources" in chat:
            chat_text += "Sources:\n"
            for source in chat["sources"]:
                chat_text += f"- {source}\n"

        chat_text += "\n"

    st.download_button(
        "Download Chat History",
        chat_text,
        file_name="chat_history.txt",
        disabled=not bool(chat_text)
    )

    if st.button("Load Saved Vector DB"):
        if vectorstore_exists():
            st.session_state.vector_store = load_vector_store(embeddings)
            st.success("Saved vector database loaded.")
        else:
            st.warning("No saved vector database found.")

    if st.session_state.vector_store is not None:
        st.success("Vector DB ready")
    else:
        st.warning("Upload documents or load saved Vector DB")

    st.markdown("---")

    st.subheader("Project Stats")

    st.metric("Files", len(st.session_state.processed_files))
    st.metric("Pages", st.session_state.pages_count)
    st.metric("Chunks", st.session_state.chunks_count)

    st.markdown("---")

    st.subheader("Features")

    st.markdown(
        """
        - PDF, DOCX, TXT Upload
        - Semantic Search
        - Source References
        - Chat History
        - Download Chat
        - Persistent Vector DB
        - Local Hugging Face Model
        """
    )

    st.markdown("---")

    st.subheader("Architecture")

    st.markdown(
        """
        Document Upload  
        ↓  
        Text Extraction  
        ↓  
        Chunking  
        ↓  
        Embeddings  
        ↓  
        FAISS Vector DB  
        ↓  
        Retrieval  
        ↓  
        Qwen Model  
        ↓  
        Answer
        """
    )


st.title("AI Document Chatbot")

st.caption("RAG ,LangChain , Hugging Face , FAISS , Qwen")

st.markdown(
    """
    Upload PDF, DOCX, or TXT documents and ask questions.
    The chatbot will give answers.
    """
)


uploaded_files = st.file_uploader(
    "Upload Documents",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True
)


if uploaded_files:

    with st.spinner("Reading documents..."):
        all_documents, temp_paths, file_names = load_uploaded_files(uploaded_files)

    chunks = create_chunks(all_documents)

    with st.spinner("Creating vector database..."):
        vector_store = create_vector_store(chunks, embeddings)

    st.session_state.vector_store = vector_store
    st.session_state.processed_files = file_names
    st.session_state.pages_count = len(all_documents)
    st.session_state.chunks_count = len(chunks)

    st.success("Documents processed successfully")

    col1, col2, col3 = st.columns(3)

    col1.metric("Files", len(file_names))
    col2.metric("Pages", len(all_documents))
    col3.metric("Chunks", len(chunks))

    st.subheader("Uploaded Documents")

    for file_name in file_names:
        st.write(f"• {file_name}")

    remove_temp_files(temp_paths)


for chat in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(chat["question"])

    with st.chat_message("assistant"):
        st.write(chat["answer"])

        if "sources" in chat:
            with st.expander("Sources"):
                for source in chat["sources"]:
                    st.write(source)


question = st.chat_input("Ask a question from the document")


if question:

    if st.session_state.vector_store is None:
        st.warning("Please upload and process documents first, or load saved Vector DB.")
        st.stop()

    with st.chat_message("user"):
        st.write(question)

    related_docs = search_documents(
        st.session_state.vector_store,
        question,
        k=3
    )

    context, sources = prepare_context_and_sources(related_docs)

    prompt = build_prompt(context, question)

    with st.spinner("Generating answer..."):
        answer = generate_answer(llm, prompt)

    with st.chat_message("assistant"):
        st.write(answer)

        with st.expander("Sources"):
            for source in sources:
                st.write(source)

    st.session_state.chat_history.append(
        {
            "question": question,
            "answer": answer,
            "sources": sources
        }
    )