import os
import certifi
from dotenv import load_dotenv

load_dotenv()
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

from typing import Any, TypedDict, Annotated
import operator
import uuid
import asyncio
import json
import psycopg
from psycopg.rows import dict_row
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command, interrupt
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langchain_groq import ChatGroq


from mcp_client import (
    tavily_mcp_search,
    aviation_mcp_call,
    extract_destination,
    forecast_mcp_search,
    weather_mcp_search,
)


def get_database_url():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. "
            "Please add your Render PostgreSQL External Database URL to .env"
        )

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")

# =========================
# Tiered LLMs with explicit token budgets
# =========================
router_llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    api_key=GROQ_API_KEY,
    max_tokens=220,
    max_retries=3,
    temperature=0,
)

specialist_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=GROQ_API_KEY,
    max_tokens=450,
    max_retries=3,
    temperature=0.2,
    reasoning_effort="low",
)

planner_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=GROQ_API_KEY,
    max_tokens=900,
    max_retries=3,
    temperature=0.3,
    reasoning_effort="low",
)

# Default alias kept for compatibility
llm = planner_llm

# =========================
# State - original fields kept, new control fields added
# =========================
class TravelState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str

    # Supervisor + guardrail state
    guardrail_allowed: bool
    guardrail_reason: str
    selected_agents: list[str]
    trip_constraints: dict[str, Any]
    supervisor_reasoning: str

    # Original specialist results
    flight_results: str
    hotel_results: str
    weather_results: str
    itinerary: str

    # New budget + HITL state
    budget_results: str
    approval_request: str
    approved: bool
    human_feedback: str
    final_response: str

    llm_calls: int


# =========================
# Shared helpers
# =========================
KNOWN_AGENTS = {
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
}

AGENT_ORDER = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
]


def _llm_text(
    system_prompt: str,
    user_prompt: str,
    model: ChatGroq | None = None,
) -> str:
    active_model = model or planner_llm
    response = active_model.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    return str(response.content)


def _clip_text(value: Any, max_chars: int = 1000) -> str:
    """Normalize text/JSON values and cap length to keep prompts compact."""
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _filter_aviation_data(
    raw_data: Any,
    constraints: dict[str, Any],
    query: str,
    max_chars: int = 1000,
) -> str:
    """Keep only aviation entries/lines relevant to origin/destination when possible."""
    raw_terms = [
        str(constraints.get("origin", "")),
        str(constraints.get("destination", "")),
        query,
    ]
    keywords = {
        word.lower()
        for part in raw_terms
        for word in part.replace(",", " ").split()
        if len(word) >= 3
    }

    if isinstance(raw_data, list) and keywords:
        matched = [
            item
            for item in raw_data
            if any(kw in json.dumps(item, ensure_ascii=False).lower() for kw in keywords)
        ]
        if matched:
            return _clip_text(matched[:10], max_chars)

    text = str(raw_data or "")
    if keywords and "\n" in text:
        matched_lines = [
            line for line in text.splitlines()
            if any(kw in line.lower() for kw in keywords)
        ]
        if matched_lines:
            return _clip_text("\n".join(matched_lines), max_chars)

    return _clip_text(text, max_chars)


def _json_from_llm(text: str) -> dict[str, Any]:
    """Extract the first complete JSON object returned by the model."""
    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("The model did not return a JSON object.")

    return json.loads(text[start : end + 1])


def _empty_constraints() -> dict[str, Any]:
    return {
        "destination": "",
        "origin": "",
        "duration": "",
        "budget": "",
        "travel_style": "",
        "special_preferences": [],
    }


# =========================
# Supervisor Agent + Input Guardrail (single call)
# =========================
def supervisor_agent(state: TravelState):
    query = state["user_query"]
    llm_calls = state.get("llm_calls", 0)

    combined_prompt = f"""
Validate and route this request for a travel-planning app.

1. Guardrail: Set "allowed": true for travel planning/info (destinations, flights, hotels, weather, budgets, visas, transport, sightseeing, food, packing, itineraries). Do not block merely because details are missing. Set "allowed": false only for clearly unrelated or harmful/illegal requests, and explain in "reason".
2. Routing (when allowed=true): Pick only needed agents from:
- flight_agent (flights/airports/airlines/airfare)
- hotel_agent (hotels/stays/neighborhoods)
- weather_agent (weather/season/packing)
- budget_agent (cost/budget feasibility)
- itinerary_agent (integrated plan; always include)
3. Extract constraints into trip_constraints.

Return strict JSON only:
{{
  "allowed": true,
  "reason": "",
  "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
  "trip_constraints": {{
    "destination": "",
    "origin": "",
    "duration": "",
    "budget": "",
    "travel_style": "",
    "special_preferences": []
  }},
  "reasoning": ""
}}

User request:
{query}
"""

    # Fail open on parser/model errors so a temporary JSON-format issue does not
    # break the original travel-planning behavior.
    try:
        raw = _llm_text(
            "You are the guardrail and supervisor router for a travel planner. Return strict JSON only.",
            combined_prompt,
            model=router_llm,
        )
        parsed = _json_from_llm(raw)
        llm_calls += 1
        allowed = bool(parsed.get("allowed", True))
        guardrail_reason = str(parsed.get("reason", "")).strip()
    except Exception as exc:
        print(f"Supervisor/guardrail fallback used: {exc}")
        allowed = True
        guardrail_reason = "Guardrail validation fallback allowed the request."
        parsed = {}

    if not allowed:
        reason = guardrail_reason or (
            "TripMate AI can only help with travel-planning requests. "
            "Please ask about a destination, flight, hotel, weather, budget, "
            "or itinerary."
        )
        return {
            "guardrail_allowed": False,
            "guardrail_reason": reason,
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [AIMessage(content=f"Guardrail blocked request: {reason}")],
            "llm_calls": llm_calls,
        }

    requested_agents = parsed.get("selected_agents", []) if isinstance(parsed, dict) else []
    selected_agents = [
        name for name in AGENT_ORDER
        if name in requested_agents and name in KNOWN_AGENTS
    ]
    if not selected_agents:
        selected_agents = AGENT_ORDER.copy()
    elif "itinerary_agent" not in selected_agents:
        selected_agents.append("itinerary_agent")

    constraints = _empty_constraints()
    parsed_constraints = parsed.get("trip_constraints", {}) if isinstance(parsed, dict) else {}
    if isinstance(parsed_constraints, dict):
        constraints.update(parsed_constraints)

    reasoning = (
        str(parsed.get("reasoning", "")).strip()
        if isinstance(parsed, dict)
        else ""
    ) or "Supervisor created the agent plan."

    return {
        "guardrail_allowed": True,
        "guardrail_reason": guardrail_reason,
        "selected_agents": selected_agents,
        "trip_constraints": constraints,
        "supervisor_reasoning": reasoning,
        "messages": [AIMessage(content="Supervisor created the agent plan.")],
        "llm_calls": llm_calls,
    }


# =========================
# Guardrail blocked response
# =========================
def guardrail_blocked_agent(state: TravelState):
    reason = state.get("final_response") or state.get("guardrail_reason") or (
        "This request was blocked by the travel input guardrail."
    )
    return {
        "final_response": reason,
        "messages": [AIMessage(content=reason)],
    }


# =========================
# Flight Agent
# =========================
FLIGHT_AGENT_PROMPT = """
You are a travel flight expert.

User Query:
{query}

Airport Information:
{airport_data}

Airline Information:
{airline_data}

Provide concise bullet points (<180 words) covering:
1. Likely departure & arrival airports
2. Airlines serving this route
3. Typical duration & estimated airfare range (note if live pricing is unavailable)
4. Peak season pricing warning & booking tip
"""


def flight_agent(state: TravelState):
    print("\nINSIDE FLIGHT AGENT\n")
    query = state["user_query"]
    constraints = state.get("trip_constraints") or {}
    llm_calls = state.get("llm_calls", 0)

    try:
        airports = asyncio.run(aviation_mcp_call("list_airports"))
        airlines = asyncio.run(aviation_mcp_call("list_airlines"))

        prompt = FLIGHT_AGENT_PROMPT.format(
            query=query,
            airport_data=_filter_aviation_data(airports, constraints, query, max_chars=1000),
            airline_data=_filter_aviation_data(airlines, constraints, query, max_chars=1000),
        )

        flight_data = _llm_text(
            "You are an expert travel flight planner. Be concise.",
            prompt,
            model=specialist_llm,
        )
        llm_calls += 1
    except Exception as exc:
        flight_data = f"Flight information unavailable: {exc}"

    return {
        "flight_results": flight_data,
        "messages": [AIMessage(content="Flight recommendations generated")],
        "llm_calls": llm_calls,
    }


# =========================
# Hotel Agent
# =========================
def hotel_agent(state: TravelState):
    query = f"Best hotels for {state['user_query']}"

    try:
        hotel_results = _clip_text(
            asyncio.run(tavily_mcp_search(query)),
            max_chars=1200,
        )

    except Exception as exc:
        print(
            f"HOTEL AGENT MCP ERROR: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

        hotel_results = (
            "Live hotel search is temporarily unavailable. "
            "Provide general accommodation and neighborhood "
            "guidance based on the destination and clearly "
            "label it as non-live advice."
        )

    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(
                content="Hotel information processed."
            )
        ],
    }


# =========================
# Weather Agent
# =========================
def weather_agent(state: TravelState):
    constraints = state.get("trip_constraints") or {}
    city = str(constraints.get("destination", "")).strip()
    llm_calls = state.get("llm_calls", 0)

    if not city:
        city = extract_destination(state["user_query"])
        llm_calls += 1

    try:
        weather_data = _clip_text(asyncio.run(weather_mcp_search(city)), 500)
        forecast_data = _clip_text(asyncio.run(forecast_mcp_search(city)), 700)

        weather_results = (
            f"Current Weather:\n{weather_data}\n\n"
            f"Forecast:\n{forecast_data}"
        )

    except Exception as exc:
        print(
            f"WEATHER AGENT MCP ERROR: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

        weather_results = (
            f"Live weather information for {city} "
            "is temporarily unavailable. Give general "
            "seasonal guidance and advise the traveler "
            "to verify the forecast before departure."
        )

    return {
        "weather_results": weather_results,
        "messages": [
            AIMessage(
                content="Weather information processed."
            )
        ],
        "llm_calls": llm_calls,
    }


# =========================
# Budget Agent
# =========================
def budget_agent(state: TravelState):
    prompt = f"""
Analyze whether this trip is realistic for the user's budget.
Keep your response concise (<180 words) using short bullet points.

User Query:
{state['user_query']}

Trip Constraints:
{_clip_text(state.get('trip_constraints', {}), 400)}

Flight Summary:
{_clip_text(state.get('flight_results', ''), 800)}

Hotel Summary:
{_clip_text(state.get('hotel_results', ''), 800)}

Weather Summary:
{_clip_text(state.get('weather_results', ''), 500)}

Return:
1. Estimated cost categories
2. Budget risk areas
3. Money-saving suggestions
4. Overall feasibility

If exact live prices are unavailable, clearly label estimates as approximate.
"""

    budget_results = _llm_text(
        "You are a practical travel budget analyst. Be concise.",
        prompt,
        model=specialist_llm,
    )

    return {
        "budget_results": budget_results,
        "messages": [AIMessage(content="Budget assessment generated.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# Itinerary Agent
# =========================
def itinerary_agent(state: TravelState):
    prompt = f"""
Create a clear, practical, budget-aware day-by-day travel itinerary draft ready for human review.
Keep formatting compact and readable (concise bullets per day).

User Query:
{state['user_query']}

Trip Constraints:
{_clip_text(state.get('trip_constraints', {}), 400)}

Flight Summary:
{_clip_text(state.get('flight_results', ''), 800)}

Hotel Summary:
{_clip_text(state.get('hotel_results', ''), 800)}

Weather Summary:
{_clip_text(state.get('weather_results', ''), 500)}

Budget Summary:
{_clip_text(state.get('budget_results', ''), 700)}
"""

    itinerary = _llm_text(
        "You are an expert travel planner. Produce a crisp, actionable itinerary.",
        prompt,
        model=planner_llm,
    )

    approval_request = (
        "Please review the generated draft itinerary. Approve it to create the "
        "final polished plan, or provide feedback for revision."
    )

    return {
        "itinerary": itinerary,
        "approval_request": approval_request,
        "messages": [AIMessage(content="Draft itinerary created for human review.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# Human-in-the-Loop approval
# =========================
def human_approval_agent(state: TravelState):
    # Do not wrap interrupt() in try/except. LangGraph uses it to pause execution.
    review = interrupt(
        {
            "question": "Do you approve this itinerary?",
            "draft_itinerary": state.get("itinerary", ""),
            "approval_request": state.get("approval_request", ""),
            "selected_agents": state.get("selected_agents", []),
            "supervisor_reasoning": state.get("supervisor_reasoning", ""),
            "expected_response": {
                "approved": True,
                "feedback": "Optional revision feedback",
            },
        }
    )

    approved = bool(review.get("approved", False))
    human_feedback = str(review.get("feedback", "")).strip()

    return {
        "approved": approved,
        "human_feedback": human_feedback,
        "messages": [AIMessage(content="Human approval step completed.")],
    }


# =========================
# Final Response Agent - skip duplicate LLM call when approved without feedback
# =========================
def _build_approved_final_response(state: TravelState) -> str:
    """Assemble the final 7-section plan directly from approved state (0 LLM tokens)."""
    constraints = state.get("trip_constraints") or {}
    summary_parts = [
        f"- **Request:** {state.get('user_query', '').strip()}",
        f"- **Destination:** {constraints.get('destination') or 'As requested'}",
        f"- **Origin:** {constraints.get('origin') or 'Not specified'}",
        f"- **Duration:** {constraints.get('duration') or 'Not specified'}",
        f"- **Budget:** {constraints.get('budget') or 'Flexible'}",
    ]
    sections = [
        "## 1. Trip Summary\n" + "\n".join(summary_parts),
        "## 2. Flight Information\n"
        + (state.get("flight_results") or "Flight agent was not required for this query. Note: live flight APIs may not return ticket prices."),
        "## 3. Hotel Suggestions\n"
        + (state.get("hotel_results") or "Hotel agent was not required for this query."),
        "## 4. Weather Information\n"
        + (state.get("weather_results") or "Weather agent was not required for this query. Check local forecasts closer to departure."),
        "## 5. Day-by-Day Itinerary\n"
        + (state.get("itinerary") or "No itinerary draft generated."),
        "## 6. Estimated Budget\n"
        + (state.get("budget_results") or "Budget agent was not required for this query."),
        "## 7. Final Recommendations\n"
        "- Verify live airfares and hotel availability before booking.\n"
        "- Recheck the local weather forecast 3–5 days prior to departure and pack accordingly.",
    ]
    return "\n\n".join(sections)


def final_agent(state: TravelState):
    feedback = str(state.get("human_feedback", "")).strip()

    if state.get("approved", False) and not feedback:
        final_content = _build_approved_final_response(state)
        return {
            "final_response": final_content,
            "messages": [AIMessage(content=final_content)],
            "llm_calls": state.get("llm_calls", 0),
        }

    review_instruction = (
        f"The user requested a revision. Apply this feedback carefully:\n"
        f"{feedback or 'Improve the draft before finalizing it.'}"
    )

    final_prompt = f"""
Revise and finalize the travel response using the user's feedback.

Human Review:
{review_instruction}

User Request:
{state['user_query']}

Constraints: {_clip_text(state.get('trip_constraints', {}), 350)}
Flights: {_clip_text(state.get('flight_results', ''), 650)}
Hotels: {_clip_text(state.get('hotel_results', ''), 650)}
Weather: {_clip_text(state.get('weather_results', ''), 450)}
Budget: {_clip_text(state.get('budget_results', ''), 650)}

Draft Itinerary:
{_clip_text(state.get('itinerary', ''), 2000)}

Format concisely with these sections:
1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather Information
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations

Keep it practical, incorporate the feedback, mention when live flight pricing is unavailable, and include weather advice.
"""

    response = planner_llm.invoke(
        [
            SystemMessage(
                content="You are a professional AI travel booking assistant. Be concise."
            ),
            HumanMessage(content=final_prompt),
        ]
    )

    return {
        "final_response": response.content,
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# Dynamic Supervisor Routing
# =========================
ROUTE_MAP = {
    "guardrail_blocked": "guardrail_blocked",
    "flight_agent": "flight_agent",
    "hotel_agent": "hotel_agent",
    "weather_agent": "weather_agent",
    "budget_agent": "budget_agent",
    "itinerary_agent": "itinerary_agent",
}


def _selected_agents(state: TravelState) -> list[str]:
    selected = state.get("selected_agents", [])
    return [agent for agent in AGENT_ORDER if agent in selected]


def route_from_supervisor(state: TravelState) -> str:
    if not state.get("guardrail_allowed", True):
        return "guardrail_blocked"

    selected = _selected_agents(state)
    return selected[0] if selected else "itinerary_agent"


def route_after_agent(current_agent: str):
    def route(state: TravelState) -> str:
        selected = _selected_agents(state)
        current_index = AGENT_ORDER.index(current_agent)

        for next_agent in AGENT_ORDER[current_index + 1 :]:
            if next_agent in selected:
                return next_agent

        return "itinerary_agent"

    return route


# =========================
# Build Graph
# =========================
graph = StateGraph(TravelState)

graph.add_node("supervisor", supervisor_agent)
graph.add_node("guardrail_blocked", guardrail_blocked_agent)
graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("weather_agent", weather_agent)
graph.add_node("budget_agent", budget_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("human_approval", human_approval_agent)
graph.add_node("final_agent", final_agent)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges("supervisor", route_from_supervisor, ROUTE_MAP)

graph.add_conditional_edges(
    "flight_agent", route_after_agent("flight_agent"), ROUTE_MAP
)
graph.add_conditional_edges(
    "hotel_agent", route_after_agent("hotel_agent"), ROUTE_MAP
)
graph.add_conditional_edges(
    "weather_agent", route_after_agent("weather_agent"), ROUTE_MAP
)
graph.add_conditional_edges(
    "budget_agent", route_after_agent("budget_agent"), ROUTE_MAP
)

graph.add_edge("itinerary_agent", "human_approval")
graph.add_edge("human_approval", "final_agent")
graph.add_edge("final_agent", END)
graph.add_edge("guardrail_blocked", END)

# =========================
# PostgreSQL Checkpointer - original persistence kept
# =========================
DATABASE_URL = get_database_url()
_conn = psycopg.connect(
    DATABASE_URL,
    autocommit=True,
    row_factory=dict_row,
)
checkpointer = PostgresSaver(_conn)
checkpointer.setup()

travel_graph = graph.compile(checkpointer=checkpointer)


# =========================
# FastAPI-facing helpers
# =========================
def _interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__", [])
    if not interrupts:
        return None

    first_interrupt = interrupts[0]
    payload = getattr(first_interrupt, "value", first_interrupt)
    return payload if isinstance(payload, dict) else {"value": payload}


def _serialize_result(
    result: dict[str, Any],
    thread_id: str,
) -> dict[str, Any]:
    messages = result.get("messages", [])
    last_message = messages[-1].content if messages else ""
    answer = result.get("final_response") or last_message
    interrupt_payload = _interrupt_payload(result)

    if interrupt_payload:
        answer = interrupt_payload.get("draft_itinerary") or result.get(
            "itinerary", ""
        )

    return {
        "thread_id": thread_id,
        "answer": answer,
        "requires_approval": interrupt_payload is not None,
        "approval_request": (
            interrupt_payload.get("approval_request", "")
            if interrupt_payload
            else result.get("approval_request", "")
        ),
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "budget_results": result.get("budget_results", ""),
        "itinerary": (
            interrupt_payload.get("draft_itinerary", "")
            if interrupt_payload
            else result.get("itinerary", "")
        ),
        "selected_agents": result.get("selected_agents", []),
        "trip_constraints": result.get("trip_constraints", {}),
        "supervisor_reasoning": result.get("supervisor_reasoning", ""),
        "guardrail_allowed": result.get("guardrail_allowed", True),
        "guardrail_reason": result.get("guardrail_reason", ""),
        "approved": result.get("approved"),
        "human_feedback": result.get("human_feedback", ""),
        "llm_calls": result.get("llm_calls", 0),
    }


def run_travel_agent(user_input: str, thread_id: str | None = None):
    """Start a new travel-planning run and pause at human approval."""
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {"configurable": {"thread_id": thread_id}}

    result = travel_graph.invoke(
        {
            "messages": [HumanMessage(content=user_input)],
            "user_query": user_input,
            "guardrail_allowed": True,
            "guardrail_reason": "",
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": "",
            "flight_results": "",
            "hotel_results": "",
            "weather_results": "",
            "budget_results": "",
            "itinerary": "",
            "approval_request": "",
            "approved": False,
            "human_feedback": "",
            "final_response": "",
            "llm_calls": 0,
        },
        config=config,
    )

    return _serialize_result(result, thread_id)


def resume_travel_agent(
    thread_id: str,
    approved: bool,
    feedback: str = "",
):
    """Resume the paused LangGraph thread after human review."""
    if not thread_id:
        raise ValueError("thread_id is required to resume a travel plan.")

    config = {"configurable": {"thread_id": thread_id}}
    result = travel_graph.invoke(
        Command(
            resume={
                "approved": approved,
                "feedback": feedback.strip(),
            }
        ),
        config=config,
    )

    return _serialize_result(result, thread_id)