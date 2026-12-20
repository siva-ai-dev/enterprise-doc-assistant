"""Factory for chat models and embeddings (OpenAI or Azure OpenAI)."""
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_openai import (
    AzureChatOpenAI,
    AzureOpenAIEmbeddings,
    ChatOpenAI,
    OpenAIEmbeddings,
)

from app.config import get_settings


def get_chat_model(temperature: float = 0.0) -> BaseChatModel:
    s = get_settings()
    if s.llm_provider == "azure":
        return AzureChatOpenAI(
            azure_endpoint=s.azure_openai_endpoint,
            api_key=s.azure_openai_api_key,
            api_version=s.azure_openai_api_version,
            azure_deployment=s.azure_chat_deployment,
            temperature=temperature,
            max_retries=3,
        )
    return ChatOpenAI(
        model=s.openai_chat_model,
        api_key=s.openai_api_key,
        temperature=temperature,
        max_retries=3,
    )


def get_embeddings() -> Embeddings:
    s = get_settings()
    if s.llm_provider == "azure":
        return AzureOpenAIEmbeddings(
            azure_endpoint=s.azure_openai_endpoint,
            api_key=s.azure_openai_api_key,
            api_version=s.azure_openai_api_version,
            azure_deployment=s.azure_embedding_deployment,
        )
    return OpenAIEmbeddings(model=s.openai_embedding_model, api_key=s.openai_api_key)
