"""AI-ассистент: быстрый режим (OpenAI) и режим размышлений (Anthropic)."""

import anthropic
import openai
from anthropic import Anthropic
from openai import OpenAI

from config import (
    ANTHROPIC_BASE_URL, FAST_MODEL, MAX_HISTORY_MESSAGES, MAX_TOKENS,
    OPENAI_BASE_URL, PROXYAPI_KEY, REQUEST_TIMEOUT, SYSTEM_PROMPT,
    THINKING_BUDGET, THINKING_MODEL,
)


class AIAssistant:
    """Единый интерфейс к двум моделям с общей историей диалога."""

    def __init__(self) -> None:
        self.openai_client = OpenAI(
            api_key=PROXYAPI_KEY, base_url=OPENAI_BASE_URL, timeout=REQUEST_TIMEOUT
        )
        self.anthropic_client = Anthropic(
            api_key=PROXYAPI_KEY, base_url=ANTHROPIC_BASE_URL, timeout=REQUEST_TIMEOUT
        )
        self.mode = "fast"
        self.history: list[dict[str, str]] = []

    def toggle_mode(self) -> str:
        """Переключает режим и возвращает новый режим с названием модели."""
        self.mode = "thinking" if self.mode == "fast" else "fast"
        return f"{self.mode} ({self._current_model()})"

    def get_status(self) -> dict[str, object]:
        """Возвращает режим, активную модель и размер истории."""
        return {
            "mode": self.mode,
            "model": self._current_model(),
            "history_messages": len(self.history),
        }

    def clear_history(self) -> None:
        """Очищает историю диалога."""
        self.history.clear()

    def _current_model(self) -> str:
        return THINKING_MODEL if self.mode == "thinking" else FAST_MODEL

    def _trim_history(self) -> None:
        """Оставляет только последние MAX_HISTORY_MESSAGES сообщений."""
        if len(self.history) > MAX_HISTORY_MESSAGES:
            self.history = self.history[-MAX_HISTORY_MESSAGES:]

    def _rollback_user_message(self) -> None:
        """Убирает неотвеченное сообщение пользователя из истории."""
        if self.history and self.history[-1]["role"] == "user":
            self.history.pop()

    def _ask_fast(self) -> tuple[str, str]:
        response = self.openai_client.chat.completions.create(
            model=FAST_MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, *self.history],
        )
        answer = response.choices[0].message.content or ""
        usage = response.usage
        if usage is None:
            return answer, "in: 0, out: 0"
        return answer, f"in: {usage.prompt_tokens}, out: {usage.completion_tokens}"

    def _ask_thinking(self) -> tuple[str | None, str, str]:
        response = self.anthropic_client.messages.create(
            model=THINKING_MODEL,
            system=SYSTEM_PROMPT,
            messages=self.history,
            max_tokens=MAX_TOKENS,
            thinking={"type": "enabled", "budget_tokens": THINKING_BUDGET},
        )
        thought: list[str] = []
        answer: list[str] = []
        for block in response.content:
            if block.type == "thinking":
                thought.append(block.thinking)
            elif block.type == "text":
                answer.append(block.text)
        thinking = "\n".join(thought) or None
        usage = response.usage
        usage_text = f"in: {usage.input_tokens}, out: {usage.output_tokens}"
        return thinking, "".join(answer), usage_text

    def ask(self, user_text: str) -> dict[str, object]:
        """Отправляет сообщение в активную модель и возвращает ответ со статистикой."""
        self.history.append({"role": "user", "content": user_text})
        self._trim_history()
        model = self._current_model()
        thinking: str | None = None
        try:
            if self.mode == "thinking":
                thinking, answer, usage_text = self._ask_thinking()
            else:
                answer, usage_text = self._ask_fast()
        except (openai.APITimeoutError, anthropic.APITimeoutError) as exc:
            self._rollback_user_message()
            raise RuntimeError(
                f"Превышено время ожидания ответа API ({REQUEST_TIMEOUT:.0f} с)."
            ) from exc
        except (openai.APIConnectionError, anthropic.APIConnectionError) as exc:
            self._rollback_user_message()
            raise RuntimeError(
                "Не удалось подключиться к ProxyAPI. Проверьте интернет-соединение."
            ) from exc
        except (openai.APIStatusError, anthropic.APIStatusError) as exc:
            self._rollback_user_message()
            body = exc.body if isinstance(exc.body, dict) else {}
            detail = body.get("detail") or body.get("message") or str(exc)
            raise RuntimeError(
                f"Ошибка API (HTTP {exc.status_code}): {detail}"
            ) from exc

        self.history.append({"role": "assistant", "content": answer})
        return {
            "mode": self.mode,
            "model": model,
            "thinking": thinking,
            "answer": answer,
            "usage": usage_text,
        }
