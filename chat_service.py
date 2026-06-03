from threading import Lock
from urllib import error as urllib_error
from urllib import request as urllib_request
from uuid import uuid4
import json
import re

from openai import APIConnectionError
from openai import OpenAI

from settings import settings


DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful chatbot. Answer the user directly. "
    "When document context is provided, answer using only that context."
)

MODEL_CONTEXT_SUMMARY_PROMPT = (
    "No uploaded document context is available for this question. "
    "Based on the model's general knowledge and the user's question, write a short "
    "question-specific context summary that captures the exact supporting facts needed "
    "for the answer. "
    "Do not mention hidden reasoning, chain-of-thought, or internal analysis. "
    "Keep it concise and grounded in broadly accepted facts. "
    "Avoid generic topic introductions that could apply to many related questions. "
    "Prefer 2 to 4 sentences that directly match the scope of the user's question. "
    "For definition questions, include the precise definition, the main components, "
    "and the purpose or benefit. "
    "For factual questions, include the exact identifying facts needed to support the answer. "
    "If the answer names a person, place, date, number, or entity, explicitly include that same fact in the context. "
    "Do not return only category-level background when a specific fact is required. "
    "The first sentence should directly support the answer.\n\n"
    "If the answer depends on assumptions, mention them briefly.\n\n"
    "User question: {message}\n"
    "Assistant answer: {answer}\n\n"
    "Return only the context summary text."
)

DOCUMENT_CONTEXT_SUMMARY_PROMPT = (
    "You are given a user question, the assistant's answer, and uploaded document excerpts. "
    "Write a short context summary that includes only the information from the excerpts that is "
    "most relevant to the question and answer. "
    "Do not copy large passages. Do not include irrelevant details. "
    "If the excerpts only partially support the answer, say that briefly. "
    "Keep it concise and factual.\n\n"
    "User question: {message}\n"
    "Assistant answer: {answer}\n\n"
    "Document excerpts:\n{context}\n\n"
    "Return only the context summary text."
)

DOCUMENT_GROUNDED_PROMPT = (
    "Answer the user's question using only the uploaded document context below. "
    "Do not use outside knowledge. "
    "If the answer is not present in the uploaded document context, reply exactly: "
    "question is irrelavant\n\n"
    "Uploaded document context:\n{context}\n\n"
    "Question: {message}"
)

IRRELEVANT_DOCUMENT_ANSWER = "question is irrelavant"

MAX_DOCUMENT_CONTEXT_CHARS = 48000
MAX_RETRIEVED_CONTEXT_CHUNKS = 12
MAX_RETRIEVED_CHUNKS_PER_DOCUMENT = 3
DOCUMENT_CHUNK_SIZE = 1600
DOCUMENT_CHUNK_OVERLAP = 250
MAX_CONTEXT_SUMMARY_INPUT_CHARS = 8000
QUESTION_STOP_WORDS = {
    "about",
    "also",
    "and",
    "are",
    "can",
    "could",
    "did",
    "does",
    "for",
    "from",
    "has",
    "have",
    "how",
    "into",
    "is",
    "the",
    "this",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "would",
}


def tokenize(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-zA-Z0-9]+", value.lower())
        if len(token) > 2 and token not in QUESTION_STOP_WORDS
    }


def chunk_document_context(document_context: list[str] | None) -> list[dict[str, object]]:
    chunks = []
    for document_index, document in enumerate(document_context or []):
        text = " ".join(str(document).split())
        if not text:
            continue

        start = 0
        chunk_index = 0
        while start < len(text):
            end = min(start + DOCUMENT_CHUNK_SIZE, len(text))
            chunks.append(
                {
                    "document_index": document_index,
                    "chunk_index": chunk_index,
                    "text": text[start:end],
                }
            )
            if end == len(text):
                break
            start = max(0, end - DOCUMENT_CHUNK_OVERLAP)
            chunk_index += 1

    return chunks


def retrieve_document_context(message: str, document_context: list[str] | None) -> list[str]:
    chunks = chunk_document_context(document_context)
    if not chunks:
        return []

    query_terms = tokenize(message)
    if not query_terms:
        return [
            str(chunk["text"])
            for chunk in chunks[:MAX_RETRIEVED_CONTEXT_CHUNKS]
        ]

    scored_chunks = []
    for index, chunk in enumerate(chunks):
        chunk_text = str(chunk["text"])
        chunk_terms = tokenize(chunk_text)
        overlap = query_terms.intersection(chunk_terms)
        score = len(overlap)
        if score:
            scored_chunks.append(
                (
                    score,
                    int(chunk["document_index"]),
                    int(chunk["chunk_index"]),
                    index,
                    chunk_text,
                )
            )

    if not scored_chunks:
        return []

    scored_chunks.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))

    selected_chunks = []
    selected_indexes = set()
    chunks_by_document: dict[int, list[tuple[int, int, int, int, str]]] = {}
    for item in scored_chunks:
        chunks_by_document.setdefault(item[1], []).append(item)

    # First take the strongest matches per document so multi-PDF uploads are represented.
    for document_index in sorted(chunks_by_document):
        for item in chunks_by_document[document_index][:MAX_RETRIEVED_CHUNKS_PER_DOCUMENT]:
            if len(selected_chunks) >= MAX_RETRIEVED_CONTEXT_CHUNKS:
                break
            selected_chunks.append(item)
            selected_indexes.add(item[3])
        if len(selected_chunks) >= MAX_RETRIEVED_CONTEXT_CHUNKS:
            break

    selected_documents = {item[1] for item in selected_chunks}
    for index, chunk in enumerate(chunks):
        if len(selected_chunks) >= MAX_RETRIEVED_CONTEXT_CHUNKS:
            break
        document_index = int(chunk["document_index"])
        if document_index in selected_documents:
            continue
        selected_chunks.append(
            (
                0,
                document_index,
                int(chunk["chunk_index"]),
                index,
                str(chunk["text"]),
            )
        )
        selected_documents.add(document_index)

    # Fill any remaining budget with globally strongest matches.
    for item in scored_chunks:
        if len(selected_chunks) >= MAX_RETRIEVED_CONTEXT_CHUNKS:
            break
        if item[3] in selected_indexes:
            continue
        selected_chunks.append(item)
        selected_indexes.add(item[3])

    selected_chunks.sort(key=lambda item: (item[1], item[2], item[3]))
    return [item[4] for item in selected_chunks]


def has_document_context(document_context: list[str] | None) -> bool:
    return any(
        isinstance(document, str) and bool(document.strip())
        for document in document_context or []
    )


def is_irrelevant_document_answer(answer: str) -> bool:
    normalized = answer.strip().lower().strip(".! ")
    if normalized == IRRELEVANT_DOCUMENT_ANSWER:
        return True
    return any(
        phrase in normalized
        for phrase in (
            "document does not contain enough information",
            "document doesn't contain enough information",
            "answer is not present in the uploaded document",
            "not present in the uploaded document",
            "cannot answer using the uploaded document",
        )
    )


def build_client() -> OpenAI:
    if not settings.PWC_GENAI_API_KEY:
        raise RuntimeError(
            "PWC_GENAI_API_KEY is not set. Add it to your .env file or environment."
        )
    return OpenAI(
        api_key=settings.PWC_GENAI_API_KEY,
        base_url=settings.normalized_pwc_base_url,
        default_headers={"api-key": settings.PWC_GENAI_API_KEY}  # Some Azure setups require this
    )


def ask_llm(client: OpenAI, messages: list[dict[str, str]]) -> str:
    response = client.chat.completions.create(
        model=settings.PWC_GENAI_MODEL,
        messages=messages,
        temperature=0.7,
    )
    text = response.choices[0].message.content
    if not text:
        raise RuntimeError("The model returned an empty response.")
    return text.strip()


def format_error(exc: Exception) -> str:
    if isinstance(exc, APIConnectionError):
        cause = getattr(exc, "__cause__", None)
        if cause:
            return f"Connection error: {type(cause).__name__}: {cause}"
        return "Connection error: could not reach the PWC GenAI endpoint."
    if isinstance(exc, urllib_error.HTTPError):
        detail = exc.read().decode("utf-8", errors="ignore")
        return f"HTTPError: {exc.code} {exc.reason}. {detail}".strip()
    if isinstance(exc, urllib_error.URLError):
        return f"URLError: {exc.reason}"
    return f"{type(exc).__name__}: {exc}"


def trigger_evaluation(
    evaluation_url: str,
    *,
    message: str,
    response_text: str,
    session_id: str,
    context: list[str] | None = None,
    expected_output: str | None = None,
    session_label: str | None = None,
) -> dict:
    payload = {
        "session_label": session_label or f"Chat Session {session_id}",
        "conversation": [
            {
                "user_input": message,
                "llm_output": response_text,
                "context": context or [],
                "expected_output": expected_output,
            }
        ],
    }

    req = urllib_request.Request(
        evaluation_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib_request.urlopen(req, timeout=settings.EVALUATION_TIMEOUT_SECONDS) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        if not body:
            return {}
        return json.loads(body)


def build_document_grounded_message(message: str, document_context: list[str] | None) -> str:
    if not document_context:
        return message

    joined_context = "\n\n".join(
        chunk.strip()
        for chunk in document_context
        if isinstance(chunk, str) and chunk.strip()
    )
    if not joined_context:
        return message

    if len(joined_context) > MAX_DOCUMENT_CONTEXT_CHARS:
        joined_context = f"{joined_context[:MAX_DOCUMENT_CONTEXT_CHARS]}\n\n[Document context truncated.]"

    return DOCUMENT_GROUNDED_PROMPT.format(
        context=joined_context,
        message=message,
    )


def generate_model_context_summary(client: OpenAI, message: str, answer: str) -> list[str]:
    summary_prompt = MODEL_CONTEXT_SUMMARY_PROMPT.format(
        message=message.strip(),
        answer=answer.strip(),
    )
    summary = ask_llm(
        client,
        [
            {
                "role": "system",
                "content": (
                    "You write highly question-specific supporting context. "
                    "Include only the facts most relevant to the exact question, "
                    "and explicitly restate the core answer-bearing fact."
                ),
            },
            {"role": "user", "content": summary_prompt},
        ],
    )
    cleaned_summary = " ".join(summary.split())
    return [cleaned_summary] if cleaned_summary else []


def summarize_relevant_document_context(
    client: OpenAI,
    message: str,
    answer: str,
    retrieved_context: list[str],
) -> list[str]:
    joined_context = "\n\n".join(
        chunk.strip()
        for chunk in retrieved_context
        if isinstance(chunk, str) and chunk.strip()
    )
    if not joined_context:
        return []

    if len(joined_context) > MAX_CONTEXT_SUMMARY_INPUT_CHARS:
        joined_context = joined_context[:MAX_CONTEXT_SUMMARY_INPUT_CHARS]

    summary_prompt = DOCUMENT_CONTEXT_SUMMARY_PROMPT.format(
        message=message.strip(),
        answer=answer.strip(),
        context=joined_context,
    )
    summary = ask_llm(
        client,
        [
            {"role": "system", "content": "You extract only question-relevant context from documents."},
            {"role": "user", "content": summary_prompt},
        ],
    )
    cleaned_summary = " ".join(summary.split())
    return [cleaned_summary] if cleaned_summary else []


class ChatService:
    def __init__(self) -> None:
        self.client = build_client()
        self._lock = Lock()
        self._sessions: dict[str, list[dict[str, str]]] = {}

    def _initial_messages(self, system_prompt: str | None = None) -> list[dict[str, str]]:
        prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        return [{"role": "system", "content": prompt}]

    def reset_session(self, session_id: str | None = None, system_prompt: str | None = None) -> str:
        new_session_id = session_id or str(uuid4())
        with self._lock:
            self._sessions[new_session_id] = self._initial_messages(system_prompt)
        return new_session_id

    def chat(
        self,
        message: str,
        session_id: str | None = None,
        system_prompt: str | None = None,
        reset: bool = False,
        evaluation_url: str | None = None,
        evaluation_context: list[str] | None = None,
        expected_output: str | None = None,
        evaluation_session_label: str | None = None,
        document_context: list[str] | None = None,
    ) -> tuple[str, str, list[str], dict | None]:
        if not message.strip():
            raise ValueError("Message cannot be empty.")

        current_session_id = session_id or str(uuid4())
        has_uploaded_document = has_document_context(document_context)
        retrieved_context = retrieve_document_context(message, document_context)
        print(f"\n[Chatbot] Retrieved context for question: {message}", flush=True)
        if retrieved_context:
            for index, chunk in enumerate(retrieved_context, start=1):
                print(f"[Chatbot] Context chunk {index}:\n{chunk}\n", flush=True)
        else:
            print("[Chatbot] No document context retrieved.\n", flush=True)

        if has_uploaded_document and not retrieved_context:
            answer = IRRELEVANT_DOCUMENT_ANSWER
            response_context = []
            with self._lock:
                if reset or current_session_id not in self._sessions:
                    self._sessions[current_session_id] = self._initial_messages(system_prompt)
                self._sessions[current_session_id] = [
                    *self._sessions[current_session_id],
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": answer},
                ]

            evaluation_result = None
            if evaluation_url:
                evaluation_result = trigger_evaluation(
                    evaluation_url,
                    message=message,
                    response_text=answer,
                    session_id=current_session_id,
                    context=evaluation_context or response_context,
                    expected_output=expected_output,
                    session_label=evaluation_session_label,
                )

            return current_session_id, answer, response_context, evaluation_result

        grounded_message = build_document_grounded_message(message, retrieved_context)

        with self._lock:
            if reset or current_session_id not in self._sessions:
                self._sessions[current_session_id] = self._initial_messages(system_prompt)
            messages = [*self._sessions[current_session_id]]
            messages.append({"role": "user", "content": grounded_message})

        answer = ask_llm(self.client, messages)
        if has_uploaded_document and is_irrelevant_document_answer(answer):
            answer = IRRELEVANT_DOCUMENT_ANSWER

        if has_uploaded_document and answer == IRRELEVANT_DOCUMENT_ANSWER:
            response_context = list(retrieved_context)
        elif retrieved_context:
            response_context = summarize_relevant_document_context(
                self.client,
                message,
                answer,
                retrieved_context,
            )
            if response_context:
                print(
                    f"[Chatbot] Generated question-focused document context:\n{response_context[0]}\n",
                    flush=True,
                )
            else:
                response_context = list(retrieved_context)
        elif not has_uploaded_document:
            response_context = generate_model_context_summary(self.client, message, answer)
            if response_context:
                print(
                    f"[Chatbot] Generated fallback model context:\n{response_context[0]}\n",
                    flush=True,
                )
        else:
            response_context = list(retrieved_context)

        with self._lock:
            self._sessions[current_session_id] = [
                *messages,
                {"role": "assistant", "content": answer},
            ]

        evaluation_result = None
        if evaluation_url:
            evaluation_result = trigger_evaluation(
                evaluation_url,
                message=message,
                response_text=answer,
                session_id=current_session_id,
                context=evaluation_context or response_context,
                expected_output=expected_output,
                session_label=evaluation_session_label,
            )

        return current_session_id, answer, response_context, evaluation_result


chat_service = ChatService()
