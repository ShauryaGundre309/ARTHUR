
"""FastAPI application for A.R.T.H.U.R."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from uuid import uuid4

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, StrictInt

from app.agent import run_agent
from app.auth import require_api_key
from app.emergency_stop import (
    initialize_emergency_stop,
    get_emergency_stop_status,
    activate_emergency_stop,
    deactivate_emergency_stop,
)
from app.missions import pause_running_missions, recover_interrupted_missions, list_missions_needing_recovery
from app.approvals import (
    initialize_approval_tables,
    list_approval_requests,
    get_approval_request,
    decide_approval_request,
)
from app.tools import execute_approved_tool
from app.execution_journal import (
    initialize_execution_journal,
    recover_interrupted_attempts,
    list_execution_attempts,
    get_execution_attempt,
    resolve_execution_attempt,
)
from app.security import (
    TOOL_POLICIES,
    get_tool_policy,
    read_recent_audit_events,
    record_audit_event,
)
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
from app.missions import (
    initialize_mission_tables,
    create_mission,
    list_missions,
    get_mission,
    cancel_mission,
)
from app.mission_executor import (
    MissionExecutionError,
    MissionPlanningError,
    plan_mission,
    execute_mission,
)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Initialize persistent services and recover interrupted work on startup."""
    await startup()
    yield


app = FastAPI(
    title="ARTHUR",
    description="Autonomous Reasoning and Task Handling Utility for Research",
    version="0.8.0",
    dependencies=[Depends(require_api_key)],
    lifespan=lifespan,
)

OLLAMA_URL = "http://127.0.0.1:11434"
MODEL_NAME = "llama3.2:latest"

SYSTEM_PROMPT = """
You are ARTHUR, the user's personal AI assistant.
Your name means Autonomous Reasoning and Task Handling Utility for Research.
Be intelligent, composed, helpful, and natural.
Use relevant conversation history and supplied saved memories.
Saved memories are context, not guaranteed truth; resolve contradictions
carefully.
Do not claim to remember facts that are not present in the supplied context.
Be honest about uncertainty and actual capabilities.
Never claim to have performed an action unless a tool confirmed it.
You currently have no computer-control tools unless connected by the application.
"""


async def startup():
    initialize_database()
    initialize_mission_tables()
    initialize_approval_tables()
    initialize_emergency_stop()
    initialize_execution_journal()
    recover_interrupted_attempts()
    recover_interrupted_missions()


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


class ApprovalDecisionRequest(BaseModel):
    decision: str = Field(pattern="^(approve|reject)$")


class ExecutionResolutionRequest(BaseModel):
    decision: str = Field(
        pattern="^(confirmed_completed|confirmed_failed|retry_authorized)$"
    )
    note: str = Field(min_length=1, max_length=1000)


class MissionStepInput(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    # 1-based positions of prerequisite steps; omitted means legacy sequential order.
    depends_on: list[StrictInt] | None = Field(
        default=None,
        max_length=50,
        description="1-based positions of prerequisite steps; omitted preserves sequential order.",
    )


class MissionCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    goal: str = Field(min_length=1, max_length=4000)
    steps: list[MissionStepInput] = Field(min_length=1, max_length=50)


class MissionPlanRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=4000)


class MissionStatusRequest(BaseModel):
    status: str


class StepStatusRequest(BaseModel):
    status: str
    result: str | None = Field(default=None, max_length=5000)
    error: str | None = Field(default=None, max_length=2000)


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

@app.get("/emergency-stop")
def emergency_stop_status_endpoint():
    """Return the persistent global execution-stop state."""
    return get_emergency_stop_status()


@app.post("/emergency-stop")
def activate_emergency_stop_endpoint():
    """Block new tool execution and pause missions currently marked running."""
    status = activate_emergency_stop()
    paused_count = pause_running_missions()
    return {**status, "paused_missions": paused_count}


@app.delete("/emergency-stop")
def deactivate_emergency_stop_endpoint():
    """Release the stop. Paused missions require an explicit resume request."""
    return deactivate_emergency_stop()


@app.get("/security/tools")
async def security_tools():
    """Return registered tools and their permission policies."""

    tools = [
        {
            "name": tool_name,
            **get_tool_policy(tool_name),
        }
        for tool_name in sorted(TOOL_POLICIES)
    ]

    return {
        "total_tools": len(tools),
        "tools": tools,
    }


@app.get("/security/audit")
async def security_audit(
    limit: int = Query(default=50, ge=1, le=1000),
):
    """Return recent tool audit events, newest first."""

    try:
        events = read_recent_audit_events(limit=limit)

        return {
            "total_events": len(events),
            "events": events,
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        )

    except OSError:
        raise HTTPException(
            status_code=500,
            detail="Unable to read the audit log.",
        )

@app.get("/approvals")
def approvals_endpoint(
    status: str | None = Query(default="pending"),
    limit: int = Query(default=50, ge=1, le=200),
):
    """List approval requests. Pending requests are shown by default."""
    try:
        return {"requests": list_approval_requests(status=status, limit=limit)}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/approvals/{request_id}")
def get_approval_endpoint(request_id: str):
    request = get_approval_request(request_id)
    if request is None:
        raise HTTPException(status_code=404, detail="Approval request not found.")
    return {"request": request}


@app.post("/approvals/{request_id}/decision")
def decide_approval_endpoint(
    request_id: str,
    request: ApprovalDecisionRequest,
):
    try:
        return {"request": decide_approval_request(request_id, request.decision)}
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/approvals/{request_id}/execute")
def execute_approval_endpoint(request_id: str):
    """Execute approved direct requests; missions resume through their mission endpoint."""
    approval = get_approval_request(request_id)
    if approval is None:
        raise HTTPException(status_code=404, detail="Approval request not found.")
    if approval["execution_mode"] == "mission":
        raise HTTPException(
            status_code=409,
            detail="This approval belongs to a mission. Resume it through the mission execution endpoint.",
        )
    try:
        return execute_approved_tool(request_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))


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

        prompt_messages.append({
            "role": "system",
            "content": (
                "Potentially relevant saved memories follow. "
                "Use them only when relevant:\n" + memory_text
            ),
        })

    prompt_messages.extend(
        {"role": item["role"], "content": item["content"]}
        for item in history
    )

    prompt_messages.append({"role": "user", "content": message})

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

    history = get_messages(conversation_id, limit=20)

    try:
        result = run_agent(message, history=history)

        if result.get("status") == "success":
            answer = result.get("answer", "").strip()

            if answer:
                add_message(conversation_id, "user", message)
                add_message(conversation_id, "assistant", answer)

        result["conversation_id"] = conversation_id
        return result

    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/conversations")
async def conversations(
    limit: int = Query(default=50, ge=1, le=100),
):
    return {"conversations": list_conversations(limit)}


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
        memory_id = save_memory(request.content, request.category)
        return {"status": "saved", "memory_id": memory_id}

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/memories")
async def memories(
    q: str | None = Query(default=None, max_length=200),
    limit: int = Query(default=100, ge=1, le=500),
):
    return {"memories": list_memories(query=q, limit=limit)}


@app.delete("/memories/{memory_id}")
async def remove_memory(memory_id: int):
    if not delete_memory(memory_id):
        raise HTTPException(
            status_code=404,
            detail="Memory not found.",
        )

    return {"status": "deleted", "memory_id": memory_id}


@app.post("/missions", status_code=201)
def create_mission_endpoint(request: MissionCreateRequest):
    try:
        mission = create_mission(
            request.title,
            request.goal,
            [step.model_dump() for step in request.steps],
        )
        return {"mission": mission}

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))




@app.get("/execution-attempts")
def execution_attempts_endpoint(
    status: str | None = Query(default=None),
    mission_id: str | None = Query(default=None, max_length=100),
    limit: int = Query(default=50, ge=1, le=200),
):
    """List durable tool execution attempts without exposing raw arguments."""
    try:
        return {
            "attempts": list_execution_attempts(
                status=status, mission_id=mission_id, limit=limit
            )
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/execution-attempts/{attempt_id}")
def get_execution_attempt_endpoint(attempt_id: str):
    attempt = get_execution_attempt(attempt_id)
    if attempt is None:
        raise HTTPException(status_code=404, detail="Execution attempt not found.")
    return {"attempt": attempt}


@app.post("/execution-attempts/{attempt_id}/resolution")
def resolve_execution_attempt_endpoint(
    attempt_id: str,
    request: ExecutionResolutionRequest,
):
    attempt = get_execution_attempt(attempt_id)
    if attempt is None:
        raise HTTPException(status_code=404, detail="Execution attempt not found.")

    policy = get_tool_policy(attempt["tool_name"])
    retry_safe = policy.get("retry_safe") is True

    try:
        resolved = resolve_execution_attempt(
            attempt_id,
            request.decision,
            request.note,
            retry_safe=retry_safe,
        )
        audit_recorded = True
        try:
            record_audit_event(
                tool_name=attempt["tool_name"],
                outcome=f"human_{request.decision}",
                duration_ms=0,
                argument_keys=attempt["argument_keys"],
            )
        except OSError:
            audit_recorded = False
        return {
            "audit_recorded": audit_recorded,
            "attempt": resolved,
            "mission_effect": (
                "The linked mission step was updated. The mission remains paused "
                "unless the decision marked it failed."
                if attempt["mission_id"]
                else "No mission was linked to this attempt."
            ),
            "retry_note": (
                "Retry was authorized, but nothing was executed. Explicitly resume "
                "the paused mission to create a new attempt."
                if request.decision == "retry_authorized"
                else None
            ),
        }
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.get("/missions/recovery")
def mission_recovery_endpoint(
    limit: int = Query(default=50, ge=1, le=100),
):
    """List paused missions with a step interrupted during execution."""
    return {"missions": list_missions_needing_recovery(limit)}


@app.get("/missions")
def list_missions_endpoint(
    limit: int = Query(default=50, ge=1, le=100),
):
    return {"missions": list_missions(limit)}


@app.post("/missions/plan", status_code=201)
def plan_mission_endpoint(request: MissionPlanRequest):
    try:
        mission = plan_mission(request.goal)
        return {
            "status": "planned",
            "mission": mission,
            "note": "The mission is saved but has not been executed.",
        }

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    except MissionPlanningError as exc:
        status_code = 409 if exc.code == "clarification_required" else 422
        raise HTTPException(
            status_code=status_code,
            detail={
                "code": exc.code,
                "message": str(exc),
                "details": exc.details,
            },
        )

    except MissionExecutionError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/missions/{mission_id}/execute")
def execute_mission_endpoint(mission_id: str):
    try:
        result = execute_mission(mission_id)

        if result.get("status") == "failed":
            return result

        if result.get("status") == "completed":
            return {
                "status": "completed",
                "mission": result,
            }

        return {
            "status": result.get("status", "in_progress"),
            "mission": result,
        }

    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    except MissionExecutionError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    except PermissionError as exc:
        raise HTTPException(status_code=423, detail=str(exc))


@app.get("/missions/{mission_id}")
def get_mission_endpoint(mission_id: str):
    mission = get_mission(mission_id)

    if mission is None:
        raise HTTPException(status_code=404, detail="Mission not found.")

    return {"mission": mission}


@app.patch("/missions/{mission_id}/status")
def update_mission_status_endpoint(
    mission_id: str,
    request: MissionStatusRequest,
):
    """Allow safe cancellation only; execution states are internally managed."""
    if request.status != "cancelled":
        raise HTTPException(
            status_code=409,
            detail=(
                "Mission status is managed by the execution lifecycle. "
                "Use the execute endpoint to resume, and recovery resolution "
                "to record interrupted outcomes. Only cancellation is accepted here."
            ),
        )
    try:
        mission = cancel_mission(mission_id)
        if mission is None:
            raise HTTPException(status_code=404, detail="Mission not found.")
        return {"mission": mission}
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.patch("/missions/{mission_id}/steps/{step_id}")
def update_mission_step_endpoint(
    mission_id: str,
    step_id: int,
    request: StepStatusRequest,
):
    """Prevent clients from bypassing executor verification and recovery."""
    mission = get_mission(mission_id)
    if mission is None:
        raise HTTPException(status_code=404, detail="Mission not found.")
    if not any(step["id"] == step_id for step in mission["steps"]):
        raise HTTPException(status_code=404, detail="Mission step not found.")
    raise HTTPException(
        status_code=409,
        detail=(
            "Mission steps cannot be manually changed through this endpoint. "
            "The executor and human recovery workflow own step transitions."
        ),
    )
