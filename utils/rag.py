import os
import torch

from transformers import pipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


VECTORSTORE_PATH = "vectorstore"


def load_model():
    return pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        torch_dtype=torch.float32,
        max_new_tokens=180,
        do_sample=False
    )


def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def vectorstore_exists():
    return (
        os.path.exists(os.path.join(VECTORSTORE_PATH, "index.faiss"))
        and os.path.exists(os.path.join(VECTORSTORE_PATH, "index.pkl"))
    )


def create_chunks(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80
    )

    return splitter.split_documents(documents)


def create_vector_store(chunks, embeddings):
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(VECTORSTORE_PATH)

    return vector_store


def load_vector_store(embeddings):
    return FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )


def search_documents(vector_store, question, k=3):
    return vector_store.similarity_search(question, k=k)


def prepare_context_and_sources(related_docs):
    context = ""
    sources = []

    for doc in related_docs:
        context += doc.page_content + "\n\n"

        file_name = doc.metadata.get("source", "Uploaded document")
        page_number = doc.metadata.get("page", 0) + 1

        sources.append(f"{file_name} - Page {page_number}")

    context = context[:2200]

    return context, list(dict.fromkeys(sources))


def generate_answer(llm, prompt):
    response = llm(prompt)

    full_answer = response[0]["generated_text"]

    if "Answer:" in full_answer:
        return full_answer.split("Answer:")[-1].strip()

    return full_answer.strip()