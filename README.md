# A.R.T.H.U.R. 🤖
### Autonomous Reasoning and Task Handling Utility for Research

**An ambitious, locally powered AI assistant designed to evolve from a conversational system into a capable personal AI agent.**

A.R.T.H.U.R. is a personal AI assistant project focused on combining local language models, persistent memory, research capabilities, and controlled tool execution into one extensible system.

Inspired by the idea of a genuinely useful personal AI assistant, ARTHUR aims to go beyond answering questions: it is being developed toward planning tasks, working with information, executing approved actions, and learning from useful context over time.

> **Current stage:** Early development — the FastAPI backend, Ollama integration, conversation storage, and foundational persistent-memory functionality are implemented. More advanced agent capabilities are planned.

---

## ✨ Vision

The long-term goal is to build an AI assistant that can:

- 🧠 **Reason and plan** — break complex requests into manageable steps.
- 💾 **Remember useful context** — maintain persistent conversations and selected long-term memories.
- 🔎 **Research information** — gather, organize, and synthesize information from approved sources.
- 🛠️ **Use tools** — execute permitted tasks through controlled, extensible tool integrations.
- 💻 **Assist with development** — help write, run, debug, and test code within explicitly configured permissions.
- 📂 **Work with files** — organize, inspect, and process files when authorized.
- 🗣️ **Support natural interaction** — evolve toward voice interaction and a distinctive assistant interface.
- 🔌 **Remain extensible** — support future integrations, model experiments, and specialized capabilities.

These are development goals, not claims that every capability is already available.

## 🏗️ Current Architecture

The current backend uses a small, modular architecture intended to grow alongside the project.

| Component | Technology | Purpose |
|---|---|---|
| Backend API | Python, FastAPI | Exposes assistant and memory endpoints |
| Language model runtime | Ollama | Runs compatible local language models |
| Current model | `llama3.2:latest` | Generates responses and supports memory extraction |
| Persistent storage | SQLite | Stores conversations, messages, and memories |
| API server | Uvicorn | Runs the FastAPI application |

### Current capabilities

- Chat requests through a REST API.
- Integration with a locally running Ollama model.
- Persistent conversation and message storage.
- Conversation listing and message retrieval.
- Memory creation, listing, and deletion.
- Basic keyword-based memory recall.
- Automated extraction of potentially useful long-term memories from user messages.

Memory extraction is model-assisted and may be imperfect. It should not be treated as guaranteed factual recall.

## 🧰 Tech Stack

- **Language:** Python
- **API framework:** FastAPI
- **ASGI server:** Uvicorn
- **Local inference:** Ollama
- **Database:** SQLite
- **Data validation and configuration:** Pydantic / Pydantic Settings

## 🚀 Getting Started

### Prerequisites

Install the following:

- Python 3.11 or a compatible version supported by your dependencies.
- [Ollama](https://ollama.com/)
- Git
- A compatible local language model.

### 1. Clone the repository

```bash
git clone https://github.com/ShauryaGundre309/ARTHUR.git
cd ARTHUR
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
py -m venv backend\.venv
.\backend\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can run the environment's Python executable directly instead.

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
```

### 4. Start Ollama

Make sure Ollama is installed and running. Download the current development model if needed:

```powershell
ollama pull llama3.2
```

Check that the model is available:

```powershell
ollama list
```

### 5. Start the backend

From the repository root:

```powershell
Set-Location backend
python -m uvicorn app.main:app --reload
```

The API should be available at:

- **API base:** http://127.0.0.1:8000
- **Interactive API documentation:** http://127.0.0.1:8000/docs
- **Health endpoint:** http://127.0.0.1:8000/health

Keep Ollama running while using the assistant.

## 🔌 API Overview

The initial backend exposes these endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Root endpoint |
| `GET` | `/health` | Basic health check |
| `GET` | `/ai-status` | Check model service status |
| `POST` | `/chat` | Send a chat request |
| `GET` | `/conversations` | List conversations |
| `GET` | `/conversations/{conversation_id}/messages` | Retrieve conversation messages |
| `POST` | `/memories` | Create a memory |
| `GET` | `/memories` | List or search memories |
| `DELETE` | `/memories/{memory_id}` | Delete a memory |

For request schemas and response formats, open the interactive documentation at `/docs` after starting the backend.

## 🗺️ Development Roadmap

The roadmap describes intended future work, not completed features.

- [x] Initial FastAPI backend
- [x] Local Ollama integration
- [x] SQLite conversation persistence
- [x] Foundational persistent-memory endpoints
- [x] Basic automatic memory extraction
- [ ] More reliable, context-aware memory retrieval
- [ ] Modular tool-execution framework
- [ ] Permission-controlled file and application operations
- [ ] Web research and source-aware responses
- [ ] Task planning and multi-step execution
- [ ] Automated testing and stronger error handling
- [ ] Voice interaction
- [ ] Distinctive, interactive user interface
- [ ] Expanded model evaluation and experimentation

## 🔐 Security and Privacy

ARTHUR is being developed with local execution and user control in mind.

- Local inference can reduce dependence on hosted model APIs, but does not guarantee that every part of the system is offline.
- Tool execution and file operations should be restricted by explicit permissions.
- Do not commit API keys, passwords, access tokens, private configuration, personal databases, or other sensitive information.
- The local SQLite database contains conversation and memory data and should remain excluded from version control.
- Review generated code and proposed actions before allowing them to affect your system.
- Local models can produce incorrect or unsafe outputs; important actions require validation.

## 📁 Project Structure

```text
ARTHUR/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   └── memory.py
│   ├── requirements.txt
│   └── .env.example
├── .gitignore
└── README.md
```

The structure will evolve as new modules and interfaces are introduced.

## 🧪 Project Status

**Active development.**

ARTHUR is currently a foundational backend project rather than a finished autonomous assistant. Advanced features such as unrestricted computer control, autonomous browsing, voice interaction, and self-training are not currently claimed as implemented.

Contributions, experiments, architecture improvements, and constructive feedback are welcome as the project develops.

## 👨‍💻 Author

**Shaurya Gundre**

GitHub: [@ShauryaGundre309](https://github.com/ShauryaGundre309)

## 📄 License

No open-source license has been selected yet. Until a license is added, the repository should not be assumed to grant general permission to reuse, modify, or redistribute its code.

---

*ARTHUR is a work in progress — built incrementally, tested carefully, and designed to grow into a more capable personal AI assistant.*
