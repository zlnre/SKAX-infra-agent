"""Read deployment information once per session without logging credentials."""
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", override=False)


def env(*names: str, default: str = "") -> str:
    return next((os.environ[n].strip() for n in names if os.getenv(n, "").strip()), default)


def deployment(*variants: str) -> str:
    prefixes = ("AOAI_DEPLOY_", "AOAI_DEPLOYMENT_", "AZURE_OPENAI_DEPLOYMENT_",
                "AZURE_OPENAI_DEPLOY_", "AZURE_OPENAI_", "AOAI_")
    names = [p + v + s for v in variants for p in prefixes for s in ("", "_DEPLOYMENT", "_DEPLOYMENT_NAME")]
    return env(*names)


@dataclass(frozen=True)
class Settings:
    endpoint: str = field(repr=False)
    key: str = field(repr=False)
    chat: str
    embedding: str
    version: str
    local: bool = False

    @classmethod
    def read(cls):
        url = env("AZURE_OPENAI_ENDPOINT", "AOAI_ENDPOINT", "AZURE_OPENAI_API_ENDPOINT",
                  "AZURE_OPENAI_API_BASE", "AOAI_API_BASE", "AOAI_API_ENDPOINT").rstrip("/")
        url = url.removesuffix("/openai/v1").removesuffix("/openai")
        chat = env("ORBIT_CHAT_DEPLOYMENT", "AZURE_OPENAI_CHAT_DEPLOYMENT",
                   "AZURE_OPENAI_DEPLOYMENT", "AZURE_OPENAI_DEPLOYMENT_NAME",
                   "AOAI_CHAT_DEPLOYMENT", "AOAI_DEPLOYMENT", "OPENAI_API_DEPLOYMENT_NAME", "AZURE_OPENAI_CHAT_DEPLOYMENT_NAME")
        emb = env("ORBIT_EMBED_DEPLOYMENT", "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
                  "AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT", "AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME",
                  "AOAI_EMBEDDING_DEPLOYMENT")
        return cls(
            url, env("AZURE_OPENAI_API_KEY", "AOAI_API_KEY", "AOAI_KEY", "AZURE_OPENAI_KEY"),
            chat or deployment("GPT4O_MINI", "GPT_4O_MINI", "GPT4OMINI", "GPT41_MINI",
                               "GPT4_1_MINI", "GPT_4_1_MINI", "GPT41MINI", "GPT4O", "GPT_4O",
                               "GPT41", "GPT4_1", "GPT_4_1"),
            emb or deployment("EMBED_3_SMALL", "EMBEDDING_3_SMALL", "EMBEDDING3_SMALL",
                              "EMBED3_SMALL", "EMBED_3_LARGE", "EMBEDDING_3_LARGE",
                              "EMBEDDING3_LARGE", "EMBED3_LARGE", "EMBED_ADA_002",
                              "EMBED_ADA", "EMBEDDING_ADA_002", "EMBEDDING_ADA"),
            env("AZURE_OPENAI_API_VERSION", "AOAI_API_VERSION", "OPENAI_API_VERSION",
                default="2024-10-21"), env("ORBIT_MODE").lower() == "local")

    @property
    def ready(self):
        return bool(not self.local and self.key and self.endpoint and
                    urlparse(self.endpoint).scheme == "https")

    def model(self):
        if self.ready and self.chat:
            from langchain_openai import AzureChatOpenAI
            return AzureChatOpenAI(azure_endpoint=self.endpoint, api_key=self.key,
                azure_deployment=self.chat, api_version=self.version, temperature=0,
                max_retries=0, timeout=22, max_tokens=500)

    def embedder(self):
        if self.ready and self.embedding:
            from langchain_openai import AzureOpenAIEmbeddings
            return AzureOpenAIEmbeddings(azure_endpoint=self.endpoint, api_key=self.key,
                azure_deployment=self.embedding, model=self.embedding, api_version=self.version,
                check_embedding_ctx_length=False, max_retries=0, chunk_size=64, request_timeout=22)
