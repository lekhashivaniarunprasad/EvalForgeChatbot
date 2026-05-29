from io import BytesIO

from fastapi import HTTPException
from fastapi import FastAPI
from fastapi import Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from pydantic import BaseModel, Field
from pypdf import PdfReader

from chat_service import DEFAULT_SYSTEM_PROMPT
from chat_service import chat_service
from chat_service import format_error
from settings import settings


app = FastAPI(title=settings.APP_NAME)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User message to send to the LLM.")
    session_id: str | None = Field(
        default=None,
        description="Optional conversation id to continue an existing chat session.",
    )
    reset: bool = Field(
        default=False,
        description="When true, starts a fresh session before sending the message.",
    )
    system_prompt: str | None = Field(
        default=None,
        description="Optional system prompt used when a new session is created.",
    )
    evaluation_url: str | None = Field(
        default=None,
        description="Optional evaluation endpoint URL. If provided, the chatbot will submit the completed turn for evaluation.",
    )
    evaluation_context: list[str] | None = Field(
        default=None,
        description="Optional context chunks to include in the evaluation payload.",
    )
    expected_output: str | None = Field(
        default=None,
        description="Optional expected output to include in the evaluation payload.",
    )
    evaluation_session_label: str | None = Field(
        default=None,
        description="Optional label for the evaluation run.",
    )


class ChatResponse(BaseModel):
    session_id: str
    response: str
    model: str
    context: list[str] = Field(
        default_factory=list,
        description="Retrieved document chunks or generated fallback background context used to generate the response.",
    )
    evaluation: dict | None = None


def parse_bool(value: object, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def extract_pdf_text(file_name: str, content: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(content))
    except Exception as exc:
        raise ValueError(f"Could not read PDF '{file_name}'.") from exc

    pages = []
    for index, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        page_text = page_text.strip()
        if page_text:
            pages.append(f"{file_name} - page {index}\n{page_text}")

    if not pages:
        raise ValueError(f"PDF '{file_name}' did not contain extractable text.")

    return "\n\n".join(pages)


async def parse_chat_request(request: Request) -> tuple[ChatRequest, list[str]]:
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" not in content_type:
        try:
            return ChatRequest.model_validate(await request.json()), []
        except UnicodeDecodeError as exc:
            raise ValueError(
                "The chat request body is not valid UTF-8 JSON. "
                "PDF uploads must be sent as multipart/form-data with the file field named 'files'."
            ) from exc
        except ValidationError as exc:
            raise ValueError(str(exc)) from exc
        except Exception as exc:
            raise ValueError("Invalid chat request body.") from exc

    form = await request.form()
    message = str(form.get("message") or "").strip()
    if not message:
        raise ValueError("Message cannot be empty.")

    pdf_texts = []
    for uploaded_file in form.getlist("files"):
        file_name = getattr(uploaded_file, "filename", "") or "uploaded.pdf"
        content_type = getattr(uploaded_file, "content_type", "") or ""
        if content_type != "application/pdf" and not file_name.lower().endswith(".pdf"):
            raise ValueError(f"Only PDF uploads are supported. '{file_name}' is not a PDF.")

        content = await uploaded_file.read()
        if not content:
            raise ValueError(f"PDF '{file_name}' is empty.")
        pdf_texts.append(extract_pdf_text(file_name, content))

    chat_request = ChatRequest(
        message=message,
        session_id=form.get("session_id") or None,
        reset=parse_bool(form.get("reset")),
        system_prompt=form.get("system_prompt") or None,
        evaluation_url=form.get("evaluation_url") or None,
        expected_output=form.get("expected_output") or None,
        evaluation_session_label=form.get("evaluation_session_label") or None,
        evaluation_context=pdf_texts or None,
    )
    return chat_request, pdf_texts

@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Chatbot backend is running",
        "app_name": settings.APP_NAME,
    }

@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "app_name": settings.APP_NAME,
        "model": settings.PWC_GENAI_MODEL,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: Request) -> ChatResponse:
    try:
        chat_request, document_context = await parse_chat_request(request)
        session_id, response_text, retrieved_context, evaluation_result = chat_service.chat(
            message=chat_request.message,
            session_id=chat_request.session_id,
            system_prompt=chat_request.system_prompt or DEFAULT_SYSTEM_PROMPT,
            reset=chat_request.reset,
            evaluation_url=chat_request.evaluation_url,
            evaluation_context=chat_request.evaluation_context,
            expected_output=chat_request.expected_output,
            evaluation_session_label=chat_request.evaluation_session_label,
            document_context=document_context,
        )
        print(
            f"[Chatbot API] Returning {len(retrieved_context)} retrieved context chunk(s).",
            flush=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=format_error(exc)) from exc

    return ChatResponse(
        session_id=session_id,
        response=response_text,
        model=settings.PWC_GENAI_MODEL,
        context=retrieved_context,
        evaluation=evaluation_result,
    )
