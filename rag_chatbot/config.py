"""Leitura das configurações do projeto a partir do arquivo ``.env``.

Todas as variáveis são obrigatórias: se alguma estiver ausente, ``python-decouple``
lança ``UndefinedValueError`` informando qual delas falta.
"""

from dataclasses import dataclass

from decouple import Csv, config


@dataclass(frozen=True)
class Settings:
    """Configurações de acesso à API do OpenCode Go."""

    api_key: str
    base_url: str
    embedding_model: str
    chat_models: list[str]


def load_settings() -> Settings:
    """Carrega as configurações do ``.env`` (ou das variáveis de ambiente)."""
    return Settings(
        api_key=config('OPENCODE_API_KEY'),
        base_url=config('OPENCODE_BASE_URL'),
        embedding_model=config('OPENCODE_EMBEDDING_MODEL'),
        # Csv() separa por vírgula, remove espaços e descarta itens vazios
        chat_models=config('OPENCODE_CHAT_MODELS', cast=Csv()),
    )
