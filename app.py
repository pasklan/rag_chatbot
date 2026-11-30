"""Interface Streamlit do chatbot RAG.

Execute com ``streamlit run app.py``. A lógica de RAG fica no pacote ``rag_chatbot``;
este arquivo cuida apenas da tela, do estado da sessão e da orquestração.
"""

import logging
import uuid

import streamlit as st

from rag_chatbot.chain import ask_question
from rag_chatbot.config import load_settings
from rag_chatbot.documents import process_pdf
from rag_chatbot.vector_store import (
    add_to_vector_store,
    create_embeddings,
    load_existing_vector_store,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
logger = logging.getLogger(__name__)

# set_page_config precisa ser o primeiro comando do Streamlit no script
st.set_page_config(
    page_title="Chat PyGPT",
    page_icon="🦾",
)

settings = load_settings()


@st.cache_resource
def get_embeddings():
    """Cria o cliente de embeddings uma única vez por processo (o Streamlit reexecuta o script a cada interação)."""
    return create_embeddings(settings)


embedding = get_embeddings()
vector_store = load_existing_vector_store(embedding)

st.header("🤖 Chat com seus documentos (RAG)")

# --- Barra lateral: upload de arquivos e escolha do modelo ---
with st.sidebar:
    st.header("Upload de arquivos")
    uploaded_files = st.file_uploader(
        label='Faça o upload de arquivos PDF',
        type=['pdf'],
        accept_multiple_files=True,
    )

    if uploaded_files:
        with st.spinner('Processando documentos...'):
            all_chunks = []
            for upfile in uploaded_files:
                chunks = process_pdf(file=upfile)
                all_chunks.extend(chunks)
                logger.info('%s: %d trechos gerados', upfile.name, len(chunks))

            vector_store = add_to_vector_store(
                chunks=all_chunks,
                embedding=embedding,
                vector_store=vector_store,
            )

    selected_model = st.selectbox(
        label="Selecione o modelo LLM",
        options=settings.chat_models,
        index=0,
    )

# --- Estado da sessão ---
if 'messages' not in st.session_state:
    st.session_state['messages'] = []
if 'session_id' not in st.session_state:
    # ID estável por conversa, exigido pela API do OpenCode Go (cabeçalho x-opencode-session)
    st.session_state['session_id'] = str(uuid.uuid4())

question = st.chat_input("Como posso ajudar?")

# --- Pergunta e resposta ---
if vector_store and question:
    for message in st.session_state['messages']:
        st.chat_message(message.get('role')).write(message.get('content'))

    st.chat_message('user').write(question)
    st.session_state.messages.append({'role': 'user', 'content': question})

    with st.spinner('Gerando resposta...'):
        response = ask_question(
            settings=settings,
            model=selected_model,
            query=question,
            vector_store=vector_store,
            history=st.session_state['messages'],
            session_id=st.session_state['session_id'],
        )

        st.chat_message('ai').write(response)
        st.session_state.messages.append({'role': 'ai', 'content': response})
