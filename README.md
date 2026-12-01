# TripMate AI — Multi-Agent Travel Planner

**Live Demo:** [https://tripmate-ai-a-multi-agent-travel-planner-dx5r.onrender.com](https://tripmate-ai-a-multi-agent-travel-planner-dx5r.onrender.com)

TripMate AI is an end-to-end **multi-agent AI travel planner** built with **LangGraph**, **FastAPI**, **Groq LLMs**, **Model Context Protocol (MCP)**, and **PostgreSQL**. Given a natural-language travel request, a supervisor agent validates the query, dynamically selects only the required specialist agents, gathers real-time flight, hotel, and weather data via MCP servers, evaluates budget feasibility, and pauses for **Human-in-the-Loop (HITL)** approval or revision before producing the final itinerary.

---

## Key Features

* **Unified Input Guardrail & Supervisor Routing:** Validates travel relevance and extracts trip constraints (`destination`, `origin`, `duration`, `budget`, `travel_style`, `special_preferences`) while routing dynamically to only the necessary specialist agents.
* **Multi-Agent Collaboration (LangGraph `StateGraph`):**
  * **Flight Agent:** Queries AviationStack MCP tools (`list_airports`, `list_airlines`) and generates airport, airline, duration, and booking guidance.
  * **Hotel Agent:** Queries live accommodation results via Tavily MCP (`tavily_search`).
  * **Weather Agent:** Fetches current conditions (`get_current_weather`) and 3-hour forecasts (`get_forecast`) from a custom **FastMCP** OpenWeather server.
  * **Budget Agent:** Evaluates cost categories, budget risks, money-saving tips, and overall feasibility.
  * **Itinerary Agent:** Synthesizes specialist outputs into a structured day-by-day draft.
* **Human-in-the-Loop (HITL) Persistence:** Uses LangGraph `interrupt()` backed by **`PostgresSaver`** (`psycopg`) to pause execution for user approval or revision feedback across requests (`thread_id`).
* **Token-Optimized Pipeline:** Uses tiered Groq models (`qwen/qwen3.8-27b` for lightweight routing/extraction and `openai/gpt-oss-120b` with `reasoning_effort="low"` and explicit `max_tokens` limits for reasoning/synthesis), payload filtering/compaction, and zero-LLM deterministic final assembly upon approval.
* **Interactive Web UI:** FastAPI + Jinja2 frontend with Markdown rendering (`marked.js`), live supervisor/agent status chips, draft review/revision controls, clipboard copy, and one-click PDF export (`html2pdf.js`).

---

## Architecture

```mermaid
flowchart TD
    U[User Request] --> S[Supervisor Agent<br/>Guardrail + Dynamic Routing]
    S -->|Blocked| GB[Guardrail Blocked Response]
    S -->|Allowed| F[Flight Agent<br/>AviationStack MCP]
    F --> H[Hotel Agent<br/>Tavily MCP]
    H --> W[Weather Agent<br/>Custom OpenWeather FastMCP]
    W --> B[Budget Agent]
    B --> I[Itinerary Agent<br/>Draft Plan]
    I --> HITL[Human Approval Interrupt<br/>PostgreSQL Checkpointer]
    HITL -->|Approved| FA1[Final Response<br/>Deterministic Assembly]
    HITL -->|Revision Feedback| FA2[Final Response<br/>LLM Revision]
```

*(Non-selected specialist nodes are skipped dynamically based on the supervisor's plan.)*

---

## Tech Stack

* **Backend & API:** Python 3.12, FastAPI, Uvicorn, Pydantic, Jinja2, `nest-asyncio`
* **Agent Orchestration:** LangGraph (`StateGraph`, `PostgresSaver`, `interrupt`, `Command`), LangChain (`langchain-core`, `langchain-groq`, `langchain-mcp-adapters`)
* **LLM Inference:** Groq Cloud (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`)
* **Model Context Protocol (MCP):** `mcp` (`FastMCP`), `MultiServerMCPClient` over `stdio` and `streamable_http` transports
* **Persistence:** PostgreSQL (`psycopg[binary]`, `psycopg-pool`, `langgraph-checkpoint-postgres`)
* **External APIs:** Tavily Search MCP, AviationStack MCP (`uvx aviationstack-mcp`), OpenWeather API
* **Frontend:** HTML5, CSS3, Vanilla JavaScript, `marked.js`, `html2pdf.js`
* **Deployment & Tooling:** Docker, Astral `uv` / `uvx`, Render

---

## Project Structure

```text
.
├── app.py                        # FastAPI server, UI route, /api/travel & /api/travel/approve endpoints
├── backend.py                    # LangGraph multi-agent workflow, supervisor, HITL, PostgreSQL checkpointer
├── mcp_client.py                 # MultiServerMCPClient setup (Tavily, AviationStack, Weather) & compaction
├── custom_weather_mcp_server.py  # Custom FastMCP stdio server wrapping OpenWeatherMap API
├── templates/
│   └── index.html                # Main web interface
├── static/
│   ├── script.js                 # API calls, HITL workflow UI, Markdown rendering, PDF download
│   └── style.css                 # Styling
├── Dockerfile                    # Python 3.12 container with uv/uvx + uvicorn
├── pyproject.toml                # Project metadata & dependencies (Python >= 3.12)
└── requirements.txt              # Pinned pip dependencies
```

---

## Environment Variables

Create a `.env` file in the project root with the following variables:

```env
GROQ_API_KEY=your_groq_api_key
DATABASE_URL=postgresql://user:password@host:port/dbname
TAVILY_API_KEY=your_tavily_api_key
AVIATION_STACK_API_KEY=your_aviationstack_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
```

> `AVIATIONSTACK_API_KEY` is also accepted as an alias for `AVIATION_STACK_API_KEY`. `sslmode=require` is automatically appended to `DATABASE_URL` if not already present.

---

## Getting Started

### 1. Run Locally with `uv` (Recommended)

Make sure Python 3.12+ and [`uv`](https://docs.astral.sh/uv/) are installed (`uvx` is required for the AviationStack MCP server).

```bash
# Install dependencies
uv sync

# Start the FastAPI app
uv run uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Or using `pip` and a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

### 2. Run with Docker

```bash
docker build -t tripmate-ai .
docker run --env-file .env -p 8000:8000 tripmate-ai
```

Open [http://localhost:8000](http://localhost:8000).

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the TripMate AI web UI (`templates/index.html`) |
| `POST` | `/api/travel` | Starts a travel-planning run (`{"message": "...", "thread_id": "..."}`) and pauses at HITL approval |
| `POST` | `/api/travel/approve` | Resumes a paused thread (`{"thread_id": "...", "approved": true, "feedback": "..."}`) |
| `GET` | `/health` | Returns service health and enabled workflow features |

