# Chat PyGPT: chat com seus documentos (RAG)

Chatbot em **Streamlit** que responde perguntas sobre os seus PDFs usando **RAG (Retrieval-Augmented Generation)**. Os documentos são divididos em trechos, guardados numa base vetorial (**ChromaDB**), e os trechos mais relevantes para cada pergunta são enviados a um modelo de linguagem do **OpenCode Go**, que gera a resposta.

Projeto de prova de conceito (POC), pensado para demonstrações.

<img width="1910" height="873" alt="msedge_jR3kvIg8Ct" src="https://github.com/user-attachments/assets/e40f7af4-0183-40b6-8a67-f29042c4a9be" />


## Funcionalidades principais

```mermaid
flowchart LR
    PDF[PDF enviado] --> Split[Divisão em trechos<br/>1000 caracteres, 400 de sobreposição]
    Split --> Emb[Embeddings<br/>OpenCode Go]
    Emb --> DB[(ChromaDB<br/>pasta db/)]
    Q[Pergunta] --> Busca[Busca dos trechos<br/>mais parecidos]
    DB --> Busca
    Busca --> LLM[Modelo de chat<br/>OpenCode Go]
    LLM --> R[Resposta em Markdown]
```

1. **Ingestão:** cada PDF enviado pela barra lateral é lido e dividido em trechos.
2. **Indexação:** cada trecho vira um vetor (embedding) e é salvo na pasta `db/`, que persiste entre execuções.
3. **Pergunta:** a pergunta é comparada com os trechos salvos e os mais relevantes entram no prompt como contexto, junto com o histórico da conversa.
4. **Resposta:** o modelo escolhido na barra lateral responde com base nesse contexto.

## Estrutura do projeto

```
.
├── app.py                  # Interface Streamlit (ponto de entrada)
├── rag_chatbot/            # Lógica de RAG, independente do Streamlit
│   ├── config.py           # Leitura das variáveis do .env
│   ├── documents.py        # Leitura de PDFs e divisão em trechos
│   ├── vector_store.py     # Embeddings e base vetorial (ChromaDB)
│   └── chain.py            # Prompt, modelo de chat e cadeia de perguntas
├── .env.example            # Modelo do arquivo de configuração
├── requirements.txt        # Dependências com versões fixas
└── db/                     # Base vetorial gerada pelo app (não versionada)
```

## Pré-requisitos

- Python 3.12
- Uma assinatura do **OpenCode Go** e uma chave de API ([console](https://opencode.ai/console/go))

* O armazenamento vetorial é persistido na pasta `db`.
* As credenciais do Google devem estar no arquivo `credentials.json`.
* O sistema foi projetado para ser simples de usar e facilmente adaptável para outros tipos de documentos ou modelos LLM.
* Desenvolvido para facilitar a consulta e análise de informações em grandes volumes de documentos PDF, integrando IA generativa e busca semântica.
