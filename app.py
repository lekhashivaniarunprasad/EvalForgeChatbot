from chat_service import DEFAULT_SYSTEM_PROMPT
from chat_service import ChatService
from chat_service import format_error
from settings import settings


def print_banner() -> None:
    print(settings.APP_NAME)
    print(f"Model: {settings.PWC_GENAI_MODEL}")
    print(f"Base URL: {settings.normalized_pwc_base_url}")
    print("Commands: /reset to start a new chat, /exit to quit")
    print()


def main() -> None:
    service = ChatService()
    session_id = service.reset_session(system_prompt=DEFAULT_SYSTEM_PROMPT)
    evaluation_url: str | None = None

    print_banner()

    while True:
        try:
            user_message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_message:
            continue

        if user_message.lower() == "/exit":
            print("Goodbye!")
            break

        if user_message.lower() == "/reset":
            session_id = service.reset_session(system_prompt=DEFAULT_SYSTEM_PROMPT)
            print("Assistant: Started a new conversation.")
            continue

        if user_message.lower().startswith("/eval "):
            evaluation_url = user_message[6:].strip() or None
            if evaluation_url:
                print(f"Assistant: Evaluation URL set to {evaluation_url}")
            else:
                print("Assistant: Evaluation URL cleared.")
            continue

        if user_message.lower() == "/eval":
            current = evaluation_url or "not set"
            print(f"Assistant: Current evaluation URL: {current}")
            continue

        try:
            session_id, answer, _retrieved_context, evaluation_result = service.chat(
                message=user_message,
                session_id=session_id,
                evaluation_url=evaluation_url,
            )
            print(f"Assistant: {answer}")
            if evaluation_result:
                print(f"Assistant: Evaluation: {evaluation_result}")
        except Exception as exc:
            print(f"Assistant: Error: {format_error(exc)}")


if __name__ == "__main__":
    main()
