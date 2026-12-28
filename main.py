"""Консольный интерфейс ИИ-ассистента (ProxyAPI: OpenAI + Anthropic)."""

import sys

try:
    from llm_client import AIAssistant
except ValueError as exc:
    print(f"❌ Ошибка настройки: {exc}")
    sys.exit(1)

EXIT_COMMANDS = {"exit", "quit", "выход"}
MODE_LABELS = {"fast": "быстрый", "thinking": "думающий"}
HELP_TEXT = """Команды:
  /mode   — переключить режим (быстрый OpenAI ↔ думающий Claude)
  /status — показать текущую модель и размер истории
  /clear  — очистить историю диалога
  exit / quit / выход — завершить работу"""


def mode_label(mode: object) -> str:
    return MODE_LABELS.get(str(mode), str(mode))


def print_startup(assistant: AIAssistant) -> None:
    status = assistant.get_status()
    print("✅ ИИ-ассистент успешно запущен.")
    print(f"Текущий режим: {mode_label(status['mode'])} ({status['model']})")
    print(HELP_TEXT)


def print_status(assistant: AIAssistant) -> None:
    status = assistant.get_status()
    print(
        f"📊 Режим: {mode_label(status['mode'])} ({status['mode']}) "
        f"| Модель: {status['model']} "
        f"| Сообщений в истории: {status['history_messages']}"
    )


def print_answer(result: dict[str, object]) -> None:
    thinking = result.get("thinking")
    if thinking:
        print("\n--- 💭 Размышления модели ---")
        print(thinking)
        print("---------------------------")
    print(f"\n🤖 Ассистент:\n{result['answer']}")
    print(
        f"[Режим: {result['mode']} | Модель: {result['model']} "
        f"| Токены: {result['usage']}]"
    )


def print_summary(history: list[dict[str, str]]) -> None:
    if history:
        print("\n📋 Сводка диалога:")
        print("-" * 40)
        for message in history:
            speaker = "Вы" if message["role"] == "user" else "Ассистент"
            print(f"{speaker}: {message['content']}")
        print("-" * 40)
    print("👋 Работа завершена.")


def run_dialog(assistant: AIAssistant) -> None:
    try:
        while True:
            try:
                user_input = input("\nВы: ").strip()
            except (KeyboardInterrupt, EOFError):
                print()
                break
            if not user_input:
                continue
            command = user_input.lower()
            if command in EXIT_COMMANDS:
                break
            if command == "/mode":
                assistant.toggle_mode()
                status = assistant.get_status()
                print(
                    f"🔄 Режим переключён: {mode_label(status['mode'])} "
                    f"({status['model']})"
                )
            elif command == "/status":
                print_status(assistant)
            elif command == "/clear":
                assistant.clear_history()
                print("🧹 История диалога очищена.")
            else:
                indicator = "⏳ Думаю..." if assistant.mode == "thinking" else "⏳ Отвечаю..."
                print(indicator, flush=True)
                try:
                    result = assistant.ask(user_input)
                except RuntimeError as exc:
                    print(f"⚠️ {exc}")
                    continue
                print_answer(result)
    except KeyboardInterrupt:
        print("\n⏹️ Запрос прерван пользователем.")


def main() -> None:
    assistant = AIAssistant()
    print_startup(assistant)
    run_dialog(assistant)
    print_summary(assistant.history)


if __name__ == "__main__":
    main()
