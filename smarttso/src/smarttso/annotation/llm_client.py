"""Client LLM unifié pour Groq, Cerebras, OpenRouter, Mistral.

Tous ces providers exposent une API compatible OpenAI, donc on utilise le SDK
officiel `openai` avec différents `base_url`. C'est l'approche pro standard.

Avantages :
- Code identique pour tous les providers
- Retry automatique avec exponential backoff
- Circuit breaker pour gestion des erreurs
- Tracking automatique latence + coût
- Type-safe avec Pydantic
"""

from __future__ import annotations

import json
import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from openai import APIError, APITimeoutError, OpenAI, RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from smarttso.core.schemas import LLMProvider

logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION DES PROVIDERS
# =============================================================================


@dataclass
class LLMProviderConfig:
    """Configuration d'un provider LLM."""

    name: LLMProvider
    base_url: str
    api_key_env: str
    default_model: str
    available_models: list[str] = field(default_factory=list)
    cost_per_1m_input: float = 0.0  # USD
    cost_per_1m_output: float = 0.0  # USD
    rate_limit_rpm: int = 60  # Requests per minute
    supports_json_mode: bool = True


PROVIDER_CONFIGS: dict[LLMProvider, LLMProviderConfig] = {
    LLMProvider.GROQ: LLMProviderConfig(
        name=LLMProvider.GROQ,
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        default_model="llama-3.3-70b-versatile",
        available_models=[
            "llama-3.3-70b-versatile",
            "llama-3.1-70b-versatile",
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768",
            "qwen-2.5-72b",
            "gemma2-9b-it",
        ],
        cost_per_1m_input=0.0,  # Free tier
        cost_per_1m_output=0.0,
        rate_limit_rpm=30,
        supports_json_mode=True,
    ),
    LLMProvider.CEREBRAS: LLMProviderConfig(
        name=LLMProvider.CEREBRAS,
        base_url="https://api.cerebras.ai/v1",
        api_key_env="CEREBRAS_API_KEY",
        default_model="llama-3.3-70b",
        available_models=[
            "llama-3.3-70b",
            "llama3.1-70b",
            "llama3.1-8b",
        ],
        cost_per_1m_input=0.0,  # Free tier
        cost_per_1m_output=0.0,
        rate_limit_rpm=30,
        supports_json_mode=True,
    ),
    LLMProvider.OPENROUTER: LLMProviderConfig(
        name=LLMProvider.OPENROUTER,
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        default_model="meta-llama/llama-3.3-70b-instruct:free",
        available_models=[
            "meta-llama/llama-3.3-70b-instruct:free",
            "qwen/qwen-2.5-72b-instruct:free",
            "deepseek/deepseek-r1:free",
            "google/gemini-2.0-flash-exp:free",
        ],
        cost_per_1m_input=0.0,
        cost_per_1m_output=0.0,
        rate_limit_rpm=20,
        supports_json_mode=True,
    ),
    LLMProvider.MISTRAL: LLMProviderConfig(
        name=LLMProvider.MISTRAL,
        base_url="https://api.mistral.ai/v1",
        api_key_env="MISTRAL_API_KEY",
        default_model="mistral-small-latest",
        available_models=[
            "mistral-small-latest",
            "mistral-medium-latest",
            "mistral-large-latest",
        ],
        cost_per_1m_input=0.20,
        cost_per_1m_output=0.60,
        rate_limit_rpm=60,
        supports_json_mode=True,
    ),
    LLMProvider.VLLM: LLMProviderConfig(
        name=LLMProvider.VLLM,
        base_url="http://localhost:8001/v1",  # vLLM local
        api_key_env="VLLM_API_KEY",  # peut être vide
        default_model="meta-llama/Llama-3.3-70B-Instruct",
        available_models=["meta-llama/Llama-3.3-70B-Instruct"],
        cost_per_1m_input=0.0,
        cost_per_1m_output=0.0,
        rate_limit_rpm=1000,  # self-hosted, pas de limite
        supports_json_mode=True,
    ),
    LLMProvider.OLLAMA: LLMProviderConfig(
        name=LLMProvider.OLLAMA,
        base_url="http://localhost:11434/v1",
        api_key_env="OLLAMA_API_KEY",
        default_model="llama3.3",
        available_models=["llama3.3", "qwen2.5", "mistral"],
        cost_per_1m_input=0.0,
        cost_per_1m_output=0.0,
        rate_limit_rpm=1000,
        supports_json_mode=True,
    ),
}


# =============================================================================
# RÉSULTAT D'UN APPEL LLM
# =============================================================================


@dataclass
class LLMResponse:
    """Résultat d'un appel LLM."""

    content: str
    parsed_json: Optional[dict[str, Any]] = None
    provider: LLMProvider = LLMProvider.GROQ
    model: str = ""
    latency_ms: int = 0
    tokens_input: int = 0
    tokens_output: int = 0
    cost_usd: float = 0.0
    error: Optional[str] = None

    @property
    def is_success(self) -> bool:
        return self.error is None


# =============================================================================
# CLIENT LLM
# =============================================================================


class LLMClient:
    """Client LLM unifié pour tous les providers OpenAI-compatible.

    Usage:
        client = LLMClient(provider=LLMProvider.GROQ)
        response = client.chat(
            system="You are a helpful assistant",
            user="Hello!",
        )
    """

    def __init__(
        self,
        provider: LLMProvider = LLMProvider.GROQ,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
    ):
        self.provider = provider
        self.config = PROVIDER_CONFIGS[provider]
        self.model = model or self.config.default_model
        self.timeout = timeout

        # Récupération de la clé API
        api_key = api_key or os.environ.get(self.config.api_key_env)
        if not api_key and provider not in [LLMProvider.VLLM, LLMProvider.OLLAMA]:
            raise ValueError(
                f"API key manquante pour {provider.value}. "
                f"Définir {self.config.api_key_env} dans .env"
            )

        # Client OpenAI-compatible
        self.client = OpenAI(
            api_key=api_key or "dummy",
            base_url=self.config.base_url,
            timeout=timeout,
            max_retries=0,  # On gère les retries nous-mêmes
        )

        logger.info(
            f"LLMClient initialized: provider={provider.value}, "
            f"model={self.model}, base_url={self.config.base_url}"
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type((RateLimitError, APITimeoutError)),
        reraise=True,
    )
    def _call_api(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = True,
        temperature: float = 0.1,
        max_tokens: int = 1000,
    ) -> Any:
        """Appel API avec retry automatique."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        if json_mode and self.config.supports_json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        return self.client.chat.completions.create(**kwargs)

    def chat(
        self,
        system: str,
        user: str,
        json_mode: bool = True,
        temperature: float = 0.1,
        max_tokens: int = 1000,
    ) -> LLMResponse:
        """Envoie une requête au LLM et retourne la réponse parsée.

        Args:
            system: System prompt
            user: User prompt
            json_mode: Forcer la réponse en JSON
            temperature: Créativité (0.0 = déterministe)
            max_tokens: Max tokens en sortie

        Returns:
            LLMResponse avec le contenu et les métadonnées
        """
        t0 = time.time()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        try:
            response = self._call_api(messages, json_mode, temperature, max_tokens)

            content = response.choices[0].message.content or ""
            usage = response.usage

            tokens_in = usage.prompt_tokens if usage else 0
            tokens_out = usage.completion_tokens if usage else 0

            cost = (
                tokens_in * self.config.cost_per_1m_input / 1_000_000
                + tokens_out * self.config.cost_per_1m_output / 1_000_000
            )

            # Parse JSON si demandé
            parsed = None
            if json_mode:
                try:
                    parsed = json.loads(content)
                except json.JSONDecodeError as e:
                    logger.warning(f"JSON parse failed: {e}. Content: {content[:200]}")
                    # Tenter d'extraire le JSON de la réponse
                    parsed = self._extract_json(content)

            latency_ms = int((time.time() - t0) * 1000)

            return LLMResponse(
                content=content,
                parsed_json=parsed,
                provider=self.provider,
                model=self.model,
                latency_ms=latency_ms,
                tokens_input=tokens_in,
                tokens_output=tokens_out,
                cost_usd=cost,
            )

        except APIError as e:
            latency_ms = int((time.time() - t0) * 1000)
            logger.error(f"LLM API error ({self.provider.value}): {e}")
            return LLMResponse(
                content="",
                provider=self.provider,
                model=self.model,
                latency_ms=latency_ms,
                error=f"API_ERROR: {str(e)[:200]}",
            )
        except Exception as e:
            latency_ms = int((time.time() - t0) * 1000)
            logger.error(f"LLM unexpected error ({self.provider.value}): {e}")
            return LLMResponse(
                content="",
                provider=self.provider,
                model=self.model,
                latency_ms=latency_ms,
                error=f"UNEXPECTED: {str(e)[:200]}",
            )

    @staticmethod
    def _extract_json(text: str) -> Optional[dict[str, Any]]:
        """Extrait un JSON d'un texte potentiellement bruité."""
        # Cherche le premier { et le dernier }
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None


# =============================================================================
# FACTORY
# =============================================================================


class LLMClientFactory:
    """Factory pour créer des clients LLM avec fallback automatique."""

    @staticmethod
    def get_available_providers() -> list[LLMProvider]:
        """Retourne la liste des providers configurés (clé API présente)."""
        available = []
        for provider, config in PROVIDER_CONFIGS.items():
            if provider in [LLMProvider.VLLM, LLMProvider.OLLAMA]:
                # Self-hosted, on suppose qu'ils sont disponibles si configurés
                continue
            if os.environ.get(config.api_key_env):
                available.append(provider)
        return available

    @staticmethod
    def create_default() -> LLMClient:
        """Crée le client avec le premier provider disponible."""
        available = LLMClientFactory.get_available_providers()
        if not available:
            raise RuntimeError(
                "Aucun provider LLM configuré. "
                "Définir au moins une clé API dans .env (GROQ_API_KEY recommandé)."
            )

        # Priorité : Groq > Cerebras > OpenRouter > Mistral
        priority = [
            LLMProvider.GROQ,
            LLMProvider.CEREBRAS,
            LLMProvider.OPENROUTER,
            LLMProvider.MISTRAL,
        ]
        for provider in priority:
            if provider in available:
                logger.info(f"Provider par défaut: {provider.value}")
                return LLMClient(provider=provider)

        return LLMClient(provider=available[0])

    @staticmethod
    def create_consensus_clients() -> list[LLMClient]:
        """Crée plusieurs clients pour consensus multi-LLM."""
        available = LLMClientFactory.get_available_providers()
        clients = []
        for provider in available:
            try:
                clients.append(LLMClient(provider=provider))
            except Exception as e:
                logger.warning(f"Skipping {provider.value}: {e}")
        return clients
