"""Cadeia de perguntas e respostas: busca trechos relevantes e consulta o LLM."""

from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from rag_chatbot.config import Settings

USER_AGENT = 'rag-chatbot-poc/1.0'

SYSTEM_PROMPT = '''
    Use o contexto para responder as perguntas.
    Se não encontrar uma resposta no contexto,
    explique que não há informações disponíveis.
    Responda em formato de markdown e com
    visualizações elaboradas e interativas.
    Contexto: {context}
    '''


def create_llm(settings: Settings, model: str, session_id: str) -> ChatOpenAI:
    """Cria o cliente de chat do OpenCode Go.

    A API do OpenCode Go recusa requisições de chat sem o cabeçalho
    ``x-opencode-session`` (um ID estável por conversa) e pede um User-Agent próprio.
    """
    return ChatOpenAI(
        model=model,
        api_key=settings.api_key,
        base_url=settings.base_url,
        default_headers={
            'x-opencode-session': session_id,
            'User-Agent': USER_AGENT,
        },
    )


def ask_question(
    settings: Settings,
    model: str,
    query: str,
    vector_store: Chroma,
    history: list[dict[str, str]],
    session_id: str,
) -> str:
    """Responde à pergunta usando os trechos mais relevantes da base vetorial.

    ``history`` é a lista de mensagens anteriores (``{'role': ..., 'content': ...}``),
    incluída no prompt para dar contexto da conversa ao modelo.
    """
    llm = create_llm(settings, model, session_id)
    retriever = vector_store.as_retriever()

    messages = [('system', SYSTEM_PROMPT)]
    for message in history:
        messages.append((message.get('role'), message.get('content')))
    messages.append(('human', '{input}'))

    prompt = ChatPromptTemplate.from_messages(messages)

    question_answer_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
    chain = create_retrieval_chain(
        retriever=retriever,
        combine_docs_chain=question_answer_chain,
    )
    response = chain.invoke({'input': query})
    return response.get('answer')
