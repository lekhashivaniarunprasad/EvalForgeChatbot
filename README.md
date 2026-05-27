# Python LLM Chatbot

This is a simple command-line chatbot written in Python.

Its replies come from the LLM only. There is no retrieval, database lookup, or rule-based answer engine in the chat flow.

This version uses your PWC GenAI endpoint and credentials through environment variables loaded by `pydantic-settings`.

It can also optionally submit each completed chat turn to your evaluation backend by using a generated evaluation URL such as `http://localhost:8000/evaluate/arize_phoenix/26305e2a`.

## Setup

1. Create a `.env` file:

```env
APP_NAME=LLM Eval Platform
PWC_GENAI_API_KEY=your_pwc_key_here
PWC_GENAI_BASE_URL=https://genai-sharedservice-americas.pwc.com
PWC_GENAI_MODEL=vertex_ai.gemini-2.0-flash
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run CLI

```powershell
python app.py
```

## Run API

```powershell
uvicorn api:app --host 0.0.0.0 --port 8000
```

## API Endpoints

`GET /health`

Returns a basic health payload so your evaluation framework can verify the service is up.

`POST /chat`

Send a message to the chatbot and get the LLM response back.

Example request:

```json
{
  "message": "What is the capital of India?",
  "session_id": "optional-session-id",
  "reset": false,
  "evaluation_url": "http://localhost:8000/evaluate/arize_phoenix/26305e2a"
}
```

Example response:

```json
{
  "session_id": "7a5d6e39-7a60-4c5c-a8a8-72d8cc2f4cc2",
  "response": "The capital of India is New Delhi.",
  "model": "vertex_ai.gemini-2.0-flash",
  "evaluation": {
    "run_id": "uuid-here",
    "status": "pending",
    "framework": "arize_phoenix"
  }
}
```

Optional evaluation fields in `POST /chat`:

- `evaluation_url`: generated endpoint from the evaluation backend
- `evaluation_context`: list of context chunks for RAG-style metrics
- `expected_output`: expected answer for evaluation
- `evaluation_session_label`: custom label for the evaluation run

## Commands

- `/reset` starts a fresh conversation
- `/eval <url>` sets the evaluation URL for CLI chats
- `/eval` shows the current evaluation URL
- `/exit` quits the app

## Notes

- The chatbot keeps chat history in memory and sends it to the PWC-hosted LLM on each turn.
- The API also keeps session history in memory by `session_id`.
- When `evaluation_url` is supplied, the chatbot submits a direct evaluation payload after generating the answer, so the answer is evaluated without triggering a second chatbot response.
- `settings.py` follows the structure you shared, but the chatbot only needs the `PWC_GENAI_*` settings to run.
