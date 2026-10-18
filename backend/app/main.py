
"""FastAPI application for A.R.T.H.U.R."""

from datetime import datetime, timezone
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from app.agent import run_agent
from app.memory import (
    initialize_database,
    create_conversation,
    conversation_exists,
    add_message,
    get_messages,
    list_conversations,
    save_memory,
    list_memories,
    delete_memory,
)


app = FastAPI(
    title="ARTHUR",
    description="Autonomous Reasoning and Task Handling Utility for Research",
    version="0.6.0",
)

OLLAMA_URL = "http://127.0.0.1:11434"
MODEL_NAME = "llama3.2:latest"

SYSTEM_PROMPT = """
You are ARTHUR, the user's personal AI assistant.
Your name means Autonomous Reasoning and Task Handling Utility for Research.
Be intelligent, composed, helpful, candid, and natural.
Use relevant conversation history and supplied saved memories.
Saved memories are context, not guaranteed truth; resolve contradictions
carefully.
Do not claim to remember facts that are not present in the supplied context.
Be honest about uncertainty and actual capabilities.
Never claim to have performed an action unless a tool confirmed it.
You currently have no computer-control tools unless connected by the application.
"""


@app.on_event("startup")
async def startup():
    initialize_database()


class StatusResponse(BaseModel):
    name: str
    status: str
    timestamp: str
    model_connected: bool


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    conversation_id: str | None = None


class ChatResponse(BaseModel):
    assistant: str
    model: str
    conversation_id: str


class AgentRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None


class MemoryRequest(BaseModel):
    content: str = Field(min_length=1, max_length=2000)
    category: str = Field(default="general", max_length=50)


@app.get("/", response_model=StatusResponse)
async def root():
    return StatusResponse(
        name="ARTHUR",
        status="online",
        timestamp=datetime.now(timezone.utc).isoformat(),
        model_connected=True,
    )


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "arthur-backend",
    }


@app.get("/ai-status")
async def ai_status():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{OLLAMA_URL}/api/tags")
            response.raise_for_status()
            data = response.json()

        models = [
            item["name"]
            for item in data.get("models", [])
        ]

        installed = any(
            name == MODEL_NAME or name.startswith("llama3.2:")
            for name in models
        )

        return {
            "ollama": "connected",
            "model": MODEL_NAME,
            "model_installed": installed,
            "available_models": models,
        }

    except (httpx.HTTPError, ValueError):
        raise HTTPException(
            status_code=503,
            detail="Ollama is not responding. Make sure Ollama is running.",
        )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=422,
            detail="Message cannot be empty.",
        )

    conversation_id = request.conversation_id or str(uuid4())

    if request.conversation_id:
        if not conversation_exists(conversation_id):
            raise HTTPException(
                status_code=404,
                detail=(
                    "Conversation not found. Start a new conversation "
                    "without a conversation_id."
                ),
            )
    else:
        create_conversation(conversation_id, title=message[:80])

    history = get_messages(conversation_id, limit=30)
    memories = list_memories(query=message, limit=8)

    prompt_messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    if memories:
        memory_text = "\n".join(
            f"- [{item['category']}] {item['content']}"
            for item in memories
        )

        prompt_messages.append(
            {
                "role": "system",
                "content": (
                    "Potentially relevant saved memories follow. "
                    "Use them only when relevant:\n" + memory_text
                ),
            }
        )

    prompt_messages.extend(
        {
            "role": item["role"],
            "content": item["content"],
        }
        for item in history
    )

    prompt_messages.append(
        {
            "role": "user",
            "content": message,
        }
    )

    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": MODEL_NAME,
                    "stream": False,
                    "messages": prompt_messages,
                },
            )
            response.raise_for_status()
            data = response.json()

        answer = data.get("message", {}).get("content", "").strip()

        if not answer:
            raise HTTPException(
                status_code=502,
                detail="The model returned an empty response.",
            )

        add_message(conversation_id, "user", message)
        add_message(conversation_id, "assistant", answer)

        return ChatResponse(
            assistant=answer,
            model=MODEL_NAME,
            conversation_id=conversation_id,
        )

    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="The model took too long to respond. Try again.",
        )

    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama returned HTTP {exc.response.status_code}.",
        )

    except httpx.RequestError:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Ollama. Check that Ollama is running.",
        )


@app.post("/agent")
def agent(request: AgentRequest):
    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=422,
            detail="Message cannot be empty.",
        )

    conversation_id = request.conversation_id

    if conversation_id:
        if not conversation_exists(conversation_id):
            raise HTTPException(
                status_code=404,
                detail=(
                    "Conversation not found. Start a new conversation "
                    "without a conversation_id."
                ),
            )
    else:
        conversation_id = str(uuid4())
        create_conversation(conversation_id, title=message[:80])

    # Load history before recording the current request.
    history = get_messages(conversation_id, limit=20)

    try:
        result = run_agent(message, history=history)

        # Save successful exchanges only.
        if result.get("status") == "success":
            answer = result.get("answer", "").strip()

            if answer:
                add_message(conversation_id, "user", message)
                add_message(conversation_id, "assistant", answer)

        result["conversation_id"] = conversation_id
        return result

    except RuntimeError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        )


@app.get("/conversations")
async def conversations(
    limit: int = Query(default=50, ge=1, le=100),
):
    return {
        "conversations": list_conversations(limit)
    }


@app.get("/conversations/{conversation_id}/messages")
async def conversation_history(
    conversation_id: str,
    limit: int = Query(default=100, ge=1, le=500),
):
    if not conversation_exists(conversation_id):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    return {
        "conversation_id": conversation_id,
        "messages": get_messages(conversation_id, limit),
    }


@app.post("/memories")
async def create_memory(request: MemoryRequest):
    try:
        memory_id = save_memory(
            request.content,
            request.category,
        )

        return {
            "status": "saved",
            "memory_id": memory_id,
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        )


@app.get("/memories")
async def memories(
    q: str | None = Query(default=None, max_length=200),
    limit: int = Query(default=100, ge=1, le=500),
):
    return {
        "memories": list_memories(query=q, limit=limit)
    }


@app.delete("/memories/{memory_id}")
async def remove_memory(memory_id: int):
    if not delete_memory(memory_id):
        raise HTTPException(
            status_code=404,
            detail="Memory not found.",
        )

    return {
        "status": "deleted",
        "memory_id": memory_id,
    }
