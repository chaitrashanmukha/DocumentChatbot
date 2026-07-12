import tempfile
import os

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from docx import Document as DocxDocument


def load_pdf(uploaded_file):
    temp_paths = []

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(uploaded_file.read())
        file_path = temp_file.name
        temp_paths.append(file_path)

    loader = PyPDFLoader(file_path)
    documents = loader.load()

    for doc in documents:
        doc.metadata["source"] = uploaded_file.name

    return documents, temp_paths


def load_txt(uploaded_file):
    text = uploaded_file.read().decode("utf-8", errors="ignore")

    document = Document(
        page_content=text,
        metadata={
            "source": uploaded_file.name,
            "page": 0
        }
    )

    return [document], []


def load_docx(uploaded_file):
    temp_paths = []

    with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as temp_file:
        temp_file.write(uploaded_file.read())
        file_path = temp_file.name
        temp_paths.append(file_path)

    docx_file = DocxDocument(file_path)

    text = ""

    for paragraph in docx_file.paragraphs:
        if paragraph.text.strip():
            text += paragraph.text + "\n"

    document = Document(
        page_content=text,
        metadata={
            "source": uploaded_file.name,
            "page": 0
        }
    )

    return [document], temp_paths


def load_uploaded_files(uploaded_files):
    all_documents = []
    temp_paths = []
    file_names = []

    for uploaded_file in uploaded_files:
        file_names.append(uploaded_file.name)

        file_extension = uploaded_file.name.split(".")[-1].lower()

        if file_extension == "pdf":
            documents, paths = load_pdf(uploaded_file)

        elif file_extension == "txt":
            documents, paths = load_txt(uploaded_file)

        elif file_extension == "docx":
            documents, paths = load_docx(uploaded_file)

        else:
            documents, paths = [], []

        all_documents.extend(documents)
        temp_paths.extend(paths)

    return all_documents, temp_paths, file_names


def remove_temp_files(temp_paths):
    for path in temp_paths:
        if os.path.exists(path):
            os.remove(path)