import httpx

from app.contracts.llm import LLMClient, Message
from app.core.config import get_settings


class OllamaLLMClient(LLMClient):
    def __init__(self, model: str, base_url: str):
        self._model = model
        self._client = httpx.Client(base_url=base_url, timeout=120.0)

    def chat(self, messages: list[Message]) -> str:
        response = self._client.post(
            "/api/chat",
            json={
                "model": self._model,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "stream": False,
            },
        )
        response.raise_for_status()
        return response.json()["message"]["content"]


def get_llm_client() -> OllamaLLMClient:
    settings = get_settings()
    return OllamaLLMClient(model=settings.llm_model, base_url=settings.llm_base_url)
