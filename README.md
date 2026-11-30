# Chat PyGPT: chat com seus documentos (RAG)

Chatbot em **Streamlit** que responde perguntas sobre os seus PDFs usando **RAG (Retrieval-Augmented Generation)**. Os documentos são divididos em trechos, guardados numa base vetorial (**ChromaDB**), e os trechos mais relevantes para cada pergunta são enviados a um modelo de linguagem do **OpenCode Go**, que gera a resposta.

Projeto de prova de conceito (POC), pensado para demonstrações.

## Como funciona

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

## Instalação

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # depois preencha OPENCODE_API_KEY
```

## Configuração

Todas as variáveis ficam no `.env` e são **obrigatórias**. Se alguma faltar, o app não sobe e o erro diz qual é.

| Variável | Descrição | Exemplo |
|---|---|---|
| `OPENCODE_API_KEY` | Chave de API do OpenCode Go | |
| `OPENCODE_BASE_URL` | Endpoint compatível com a OpenAI | `https://opencode.ai/inference/go/openai/v1` |
| `OPENCODE_CHAT_MODELS` | Modelos exibidos na barra lateral, separados por vírgula. O primeiro é o padrão | `deepseek-v4.1-flash,mimo-v2.6-flash,glm-5.3-flash` |
| `OPENCODE_EMBEDDING_MODEL` | Modelo usado para gerar os embeddings | `qwen3-embedding-8b` |

Para ver os modelos disponíveis na sua assinatura, com preços e qual API cada um usa:

```bash
curl -H "Authorization: Bearer $OPENCODE_API_KEY" https://opencode.ai/inference/go/v1/models
```

Os modelos de chat precisam aceitar a API `chat-completions` (campo `recommended_api` na resposta acima). Modelos que usam `messages` ou `responses` exigiriam outro cliente no código.

## Uso

```bash
streamlit run app.py
```

1. Envie um ou mais PDFs pela barra lateral e aguarde o processamento.
2. Escolha o modelo.
3. Faça perguntas no campo de chat.

Os PDFs ficam indexados na pasta `db/`. Nas próximas execuções, já dá para perguntar sem enviar os arquivos de novo.

## Solução de problemas

| Erro | Causa e solução |
|---|---|
| `UndefinedValueError: OPENCODE_... not found` | Falta essa variável no `.env`. Use o `.env.example` como modelo. |
| `401` | Chave de API ausente ou inválida. |
| `403` | A chave não tem uma assinatura Go ativa que cubra o modelo. |
| `MissingSessionID` | O cabeçalho `x-opencode-session` não foi enviado. O app já envia; se aparecer, verifique alterações em `rag_chatbot/chain.py`. |
| Respostas sem relação com os documentos ou erro de dimensão no Chroma | O modelo de embeddings foi trocado depois de a base ser criada. Apague a pasta `db/` e envie os PDFs de novo. |

## Limitações conhecidas

- **PDFs reindexados a cada interação:** enquanto os arquivos continuam selecionados no campo de upload, o Streamlit reprocessa e adiciona os mesmos trechos à base a cada pergunta. Isso gera trechos duplicados e custo extra de embeddings. Depois de indexar, remova os arquivos do campo de upload.
- **Pergunta duplicada no prompt:** a pergunta atual entra no histórico antes de ser enviada, então aparece duas vezes no prompt.
- **Chaves `{` e `}` nas mensagens:** o histórico é tratado como template, então uma mensagem com chaves (por exemplo, um trecho de código ou JSON) pode causar erro.
- **Uma base para todos:** não há separação por usuário ou por documento. Todos os PDFs enviados ficam na mesma base.
