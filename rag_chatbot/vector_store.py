"""Base vetorial persistente (ChromaDB) e cliente de embeddings."""

import os

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from rag_chatbot.config import Settings

PERSIST_DIRECTORY = 'db'


def create_embeddings(settings: Settings) -> OpenAIEmbeddings:
    """Cria o cliente de embeddings apontando para a API do OpenCode Go."""
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.api_key,
        base_url=settings.base_url,
        # Envia texto puro em vez de tokens do tiktoken (necessário fora da OpenAI)
        check_embedding_ctx_length=False,
    )


def load_existing_vector_store(embedding: OpenAIEmbeddings) -> Chroma | None:
    """Abre a base vetorial salva em disco, ou retorna ``None`` se ela ainda não existir."""
    if os.path.exists(PERSIST_DIRECTORY):
        return Chroma(
            persist_directory=PERSIST_DIRECTORY,
            embedding_function=embedding,
        )
    return None


def add_to_vector_store(
    chunks: list[Document],
    embedding: OpenAIEmbeddings,
    vector_store: Chroma | None = None,
) -> Chroma:
    """Adiciona trechos à base vetorial, criando-a no disco se ainda não existir."""
    if vector_store:
        vector_store.add_documents(chunks)
        return vector_store

    return Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=PERSIST_DIRECTORY,
    )
