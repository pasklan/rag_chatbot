"""Ingestão de documentos: leitura de PDFs e divisão em trechos (chunks)."""

import os
import tempfile
from typing import BinaryIO

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 400


def process_pdf(file: BinaryIO) -> list[Document]:
    """Lê um PDF enviado pelo usuário e o divide em trechos.

    O ``PyPDFLoader`` só aceita caminhos de arquivo, então o conteúdo é gravado
    num arquivo temporário, que é removido mesmo se a leitura falhar.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
        tmp_file.write(file.read())
        tmp_file_path = tmp_file.name

    try:
        docs = PyPDFLoader(tmp_file_path).load()
    finally:
        os.remove(tmp_file_path)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return text_splitter.split_documents(documents=docs)
