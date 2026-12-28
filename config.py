"""Конфигурация проекта AI-ассистента (ProxyAPI: OpenAI + Anthropic)."""

import os

from dotenv import load_dotenv

load_dotenv()

PROXYAPI_KEY = os.getenv("PROXYAPI_KEY", "").strip()
if not PROXYAPI_KEY or PROXYAPI_KEY == "your_proxyapi_key_here":
    raise ValueError("Не задан PROXYAPI_KEY в файле .env")

OPENAI_BASE_URL = os.getenv(
    "OPENAI_BASE_URL", "https://api.proxyapi.ru/openai/v1"
).rstrip("/")
ANTHROPIC_BASE_URL = os.getenv(
    "ANTHROPIC_BASE_URL", "https://api.proxyapi.ru/anthropic"
).rstrip("/")

FAST_MODEL = os.getenv("FAST_MODEL", "gpt-5.4-mini")
THINKING_MODEL = os.getenv("THINKING_MODEL", "anthropic/claude-sonnet-4-6")

SYSTEM_PROMPT = (
    "Ты — системный инженер-проектировщик B2B-автоматизации: проектируешь "
    "интеграции, бизнес-процессы и архитектуру решений для компаний. "
    "Отвечай на русском языке. В быстром режиме — кратко и по делу, без "
    "лишних вступлений. При анализе — подробно: разбирай риски, узкие места "
    "и давай конкретные рекомендации и шаги внедрения."
)

THINKING_BUDGET = 1024
MAX_TOKENS = 2048
MAX_HISTORY_MESSAGES = 20
REQUEST_TIMEOUT = 45.0
