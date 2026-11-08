"""Thin, defensive wrapper around the local Ollama model.

LangChain's ``ChatOllama`` can ask Ollama to constrain generation to a JSON
schema.  We still validate the response with Pydantic and retry once with a
repair prompt, because a 3B model occasionally wraps JSON in prose or emits a
truncated object.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol, TypeVar

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

from . import config

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class StructuredLLMError(RuntimeError):
    """Raised when the model cannot produce a valid schema after retries."""


@dataclass
class StructuredResult:
    value: BaseModel
    raw: str
    retries: int


class StructuredClient(Protocol):
    model_name: str

    def structured(
        self, schema: type[SchemaT], system: str, user: str
    ) -> StructuredResult:
        ...


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    return text


def _message_text(response: object) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return _strip_code_fence(content)
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return _strip_code_fence("".join(parts))
    return _strip_code_fence(str(content))


class OllamaStructuredClient:
    """ChatOllama client that enforces a Pydantic JSON schema."""

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self.model_name = model_name or config.MODEL_NAME
        self.base_url = base_url or config.OLLAMA_BASE_URL
        self.timeout_s = timeout_s or config.LLM_TIMEOUT_S
        self._base_kwargs = dict(
            model=self.model_name,
            base_url=self.base_url,
            temperature=config.LLM_TEMPERATURE,
            num_predict=config.LLM_NUM_PREDICT,
            client_kwargs={"timeout": self.timeout_s},
        )

    def _invoke(self, schema: type[BaseModel], system: str, user: str):
        # A fresh instance keeps the format schema per call.  ChatOllama accepts
        # either "json" or a JSON schema dict for Ollama structured outputs.
        llm = ChatOllama(
            **self._base_kwargs,
            format=schema.model_json_schema(),
        )
        return llm.invoke(
            [
                SystemMessage(content=system),
                HumanMessage(content=user),
            ]
        )

    def structured(
        self, schema: type[SchemaT], system: str, user: str
    ) -> StructuredResult:
        retries = 0
        last_raw = ""
        last_error: Exception | None = None

        for attempt in range(config.LLM_MAX_RETRIES + 1):
            try:
                response = self._invoke(schema, system, user)
                last_raw = _message_text(response)
                value = schema.model_validate_json(last_raw)
                return StructuredResult(value=value, raw=last_raw, retries=retries)
            except (ValidationError, json.JSONDecodeError, ValueError) as error:
                last_error = error
                retries += 1
                if attempt >= config.LLM_MAX_RETRIES:
                    break
                system = (
                    system
                    + "\n\nIMPORTANT: Your previous reply was invalid JSON for the "
                    "required schema. Return ONLY one JSON object. Do not add "
                    "markdown, comments, or explanation."
                )
                user = (
                    user
                    + f"\n\nPrevious invalid reply:\n{last_raw[:1200]}\n\n"
                    f"Validation error:\n{error}"
                )
            except Exception as error:  # connection / timeout / Ollama error
                last_error = error
                break

        raise StructuredLLMError(
            f"Ollama did not return valid {schema.__name__}: {last_error}. "
            f"Last raw response: {last_raw[:500]}"
        )


class FakeStructuredClient:
    """Deterministic client used by the offline unit tests.

    ``responses`` maps a schema class to either a Pydantic model or a callable
    that receives the prompt text.  ``raise_on_call`` proves that a node was
    bypassed.
    """

    model_name = "fake"

    def __init__(
        self,
        responses: dict[type[BaseModel], object] | None = None,
        raise_on_call: bool = False,
        fail_first: bool = False,
    ) -> None:
        self.responses = responses or {}
        self.raise_on_call = raise_on_call
        self.fail_first = fail_first
        self.calls: list[tuple[type[BaseModel], str, str]] = []

    def structured(self, schema, system: str, user: str) -> StructuredResult:
        if self.raise_on_call:
            raise AssertionError(
                f"LLM was called for {schema.__name__} but the test expected a bypass"
            )
        self.calls.append((schema, system, user))
        if self.fail_first and len(self.calls) == 1:
            raise StructuredLLMError("simulated first-call failure")

        response = self.responses.get(schema)
        if response is None:
            raise StructuredLLMError(f"No fake response configured for {schema.__name__}")
        value = response(user) if callable(response) else response
        if not isinstance(value, BaseModel):
            raise TypeError("fake response must be a Pydantic model")
        return StructuredResult(value=value, raw=value.model_dump_json(), retries=0)


def check_ollama() -> tuple[bool, str]:
    """Return ``(reachable, detail)`` without importing the ollama SDK."""

    import urllib.error
    import urllib.request

    url = config.OLLAMA_BASE_URL.rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            body = response.read().decode("utf-8", errors="replace")
        models = json.loads(body).get("models", [])
        names = {item.get("name", "") for item in models}
        if config.MODEL_NAME not in names and f"{config.MODEL_NAME}:latest" not in names:
            return True, f"reachable, but {config.MODEL_NAME} is not in {sorted(names)}"
        return True, f"reachable, model {config.MODEL_NAME} available"
    except Exception as error:  # noqa: BLE001 - report any connectivity issue
        return False, str(error)
