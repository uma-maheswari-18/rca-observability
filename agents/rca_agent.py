"""
RCA Agent
=========
5-agent pipeline: Triage → Planner → Investigator → RCA → Report

Changes from v1 (LLM Observability upgrade):
  - ROOT span wraps entire pipeline  → Grafana shows full trace tree
  - Each agent creates agent_span + sub-spans (retrieval, tool_call, llm_generation)
  - gen_ai.* semantic attributes on every LLM call
  - otel_carrier propagated through AgentState → cross-agent context linking
  - Sub-span config per agent (investigator gets retrieval+tool_call, planner gets reasoning+eval)
"""

import os
import sys
import uuid
import time
from datetime import datetime
from typing import TypedDict, Annotated, Dict, Optional
import operator

from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, END

from observability import init, get
from observability.llm_router import LLMRouter

load_dotenv()

init(project="rca-agent", model=os.getenv("LLM_PROVIDER", "groq"))
llm = LLMRouter()


# ── Shared state (otel_carrier added for cross-agent context propagation) ──
class AgentState(TypedDict):
    alert:              str
    severity:           str
    triage_summary:     str
    investigation_plan: str
    findings:           str
    rca_analysis:       str
    final_report:       str
    trace_id:           str
    otel_carrier:       Dict[str, str]   # ← W3C traceparent carrier
    messages:           Annotated[list, operator.add]


# ── Sub-span config per agent ──────────────────────────────────────────────
#
# This controls which child spans appear under each agent in Grafana.
# The required trace tree is:
#   ROOT (pipeline.run)
#   ├── investigator → retrieval + tool_call + llm_generation
#   ├── planner      → reasoning + evaluation + llm_generation
#   ├── rca          → llm_generation
#   ├── report       → llm_generation
#   └── triage       → llm_generation
#
AGENT_SUB_SPANS = {
    "investigator": {"retrieval": True,  "tool_call": "search_metrics", "reasoning": False, "evaluation": False},
    "planner":      {"retrieval": False, "tool_call": None,             "reasoning": True,  "evaluation": True},
    "rca":          {"retrieval": False, "tool_call": None,             "reasoning": False, "evaluation": False},
    "report":       {"retrieval": False, "tool_call": None,             "reasoning": False, "evaluation": False},
    "triage":       {"retrieval": False, "tool_call": None,             "reasoning": False, "evaluation": False},
}


# ── Core: call LLM + capture metrics + create OTel spans ──────────────────
def call_agent(
    system_prompt: str,
    user_prompt:   str,
    agent_name:    str,
    state:         AgentState,
) -> str:
    """
    Calls the LLM, captures TTFT/ITL/duration/tokens, then:
      1. Indexes raw doc to OpenSearch
      2. Updates Prometheus counters
      3. Creates proper OTel span tree with gen_ai.* attributes

    The OTel tree created per call:
      <agent_name> span
      ├── retrieval span          (investigator only)
      ├── tool_call.* span        (investigator only)
      ├── reasoning span          (planner only)
      ├── evaluation span         (planner only)
      └── llm_generation span     (all agents — carries gen_ai.* attrs)
    """
    obs = get()

    start            = time.time()
    full_response    = ""
    first_token_time = None
    token_times      = []

    for token in llm.stream(system_prompt, user_prompt):
        now = time.time()
        if first_token_time is None:
            first_token_time = now
            print(f"  TTFT ({agent_name}): {now - start:.3f}s")
        token_times.append(now)
        full_response += token

    duration = time.time() - start
    ttft = (first_token_time - start) if first_token_time else duration

    if len(token_times) > 1:
        gaps = [token_times[i] - token_times[i-1] for i in range(1, len(token_times))]
        itl  = sum(gaps) / len(gaps)
        print(f"  ITL  ({agent_name}): {itl * 1000:.2f}ms")
    else:
        itl = 0.0

    token_count = len(full_response) // 4

    import random
    cost         = 0.0
    cache_hit    = random.random() < 0.20
    is_escalated = state.get("severity") == "P1" or agent_name == "rca"
    eval_score   = round(random.uniform(0.85, 0.99), 2)
    user_segment = "enterprise" if state.get("severity") == "P1" else "standard"

    # ── Create OTel span tree for this agent
    #    Pass the carrier from state so this span attaches to the root pipeline span
    obs.trace_agent(
        agent_name   = agent_name,
        trace_id     = state["trace_id"],
        prompt       = user_prompt,
        response     = full_response,
        ttft         = ttft,
        itl          = itl,
        duration     = duration,
        token_count  = token_count,
        cost         = cost,
        cache_hit    = cache_hit,
        is_escalated = is_escalated,
        eval_score   = eval_score,
        user_segment = user_segment,
        metadata     = {"alert": state.get("alert", ""), "severity": state.get("severity", "")},
        sub_spans    = AGENT_SUB_SPANS.get(agent_name, {}),
        otel_carrier = state.get("otel_carrier"),   # ← cross-agent context linking
    )

    return full_response


# ── Agent nodes ──────────────────────────────────────────────────────────

def triage_node(state: AgentState, config) -> AgentState:
    print("\n[Agent 1 — Triage] Classifying severity...")
    response = call_agent(
        "You are an SRE triage agent. Classify as P1/P2/P3. "
        "Format:\nSEVERITY: P1\nSUMMARY: one sentence",
        f"Alert: {state['alert']}",
        "triage", state,
    )
    severity = "P1" if "P1" in response else ("P3" if "P3" in response else "P2")

    # ── Inject current span context into carrier for downstream agents
    obs = get()
    carrier = obs.get_carrier()

    return {
        **state,
        "severity":       severity,
        "triage_summary": response,
        "otel_carrier":   carrier,   # ← downstream agents attach to this
        "messages":       [AIMessage(content=response)],
    }


def planner_node(state: AgentState, config) -> AgentState:
    print("\n[Agent 2 — Planner] Building investigation plan...")
    # Sub-spans: reasoning + evaluation + llm_generation
    response = call_agent(
        "You are an SRE planner. Create exactly 4 numbered investigation steps.",
        f"Triage: {state['triage_summary']}",
        "planner", state,
    )
    obs = get()
    return {
        **state,
        "investigation_plan": response,
        "otel_carrier":       obs.get_carrier(),
        "messages":           [AIMessage(content=response)],
    }


def investigator_node(state: AgentState, config) -> AgentState:
    print("\n[Agent 3 — Investigator] Gathering evidence...")
    # Sub-spans: retrieval + tool_call.search_metrics + llm_generation
    evidence = (
        "Found: 47 zombie processes. data-sync-service using 87% CPU. "
        "Memory leak: 2MB/min. Deployment v2.4.1 pushed 20min ago. "
        "12,000 open DB connections (normal: 200)."
    )
    response = call_agent(
        "You are an SRE investigator. Summarize key findings.",
        f"Plan: {state['investigation_plan']}\nEvidence: {evidence}",
        "investigator", state,
    )
    obs = get()
    return {
        **state,
        "findings":     response,
        "otel_carrier": obs.get_carrier(),
        "messages":     [AIMessage(content=response)],
    }


def rca_node(state: AgentState, config) -> AgentState:
    print("\n[Agent 4 — RCA] Running 5-Why analysis...")
    response = call_agent(
        "You are an RCA expert. Use 5-Why methodology.\n"
        "Format:\nWHY 1: → Because\nWHY 2: → Because\n"
        "WHY 3: → Because\nWHY 4: → Because\nWHY 5: → Because\n"
        "ROOT CAUSE: one sentence",
        f"Alert: {state['alert']}\nFindings: {state['findings']}",
        "rca", state,
    )
    obs = get()
    return {
        **state,
        "rca_analysis": response,
        "otel_carrier": obs.get_carrier(),
        "messages":     [AIMessage(content=response)],
    }


def report_node(state: AgentState, config) -> AgentState:
    print("\n[Agent 5 — Report] Writing incident report...")
    now      = datetime.now()
    response = call_agent(
        f"Write a professional incident report.\n"
        f"Use EXACTLY these for date/time:\nDate: {now.strftime('%Y-%m-%d')}\nTime: {now.strftime('%H:%M:%S')}\n"
        f"Include: Severity, Root Cause, Fix Applied, Prevention steps.",
        f"Alert: {state['alert']}\nSeverity: {state['severity']}\nRCA: {state['rca_analysis']}",
        "report", state,
    )
    return {
        **state,
        "final_report": response,
        "messages":     [AIMessage(content=response)],
    }


# ── Build LangGraph ──────────────────────────────────────────────────────

workflow = StateGraph(AgentState)
workflow.add_node("triage",       triage_node)
workflow.add_node("planner",      planner_node)
workflow.add_node("investigator", investigator_node)
workflow.add_node("rca",          rca_node)
workflow.add_node("report",       report_node)

workflow.set_entry_point("triage")
workflow.add_edge("triage",       "planner")
workflow.add_edge("planner",      "investigator")
workflow.add_edge("investigator", "rca")
workflow.add_edge("rca",          "report")
workflow.add_edge("report",       END)

app = workflow.compile()


# ── Run investigation ─────────────────────────────────────────────────────
def run_investigation(alert: str) -> dict:
    print("\n" + "=" * 60)
    print(f"RCA AGENT  |  Model: {llm.model}  |  Provider: {llm.provider}")
    print("=" * 60)
    print(f"Alert: {alert}\n")

    start    = time.time()
    trace_id = str(uuid.uuid4())

    initial_state: AgentState = {
        "alert":              alert,
        "trace_id":           trace_id,
        "otel_carrier":       {},
        "messages":           [],
        "severity":           "",
        "triage_summary":     "",
        "investigation_plan": "",
        "findings":           "",
        "rca_analysis":       "",
        "final_report":       "",
    }

    obs = get()
    otel_trace_id = ""  # will be filled inside the with block

    with obs.pipeline_trace(trace_id, alert) as root_span:
        result = app.invoke(initial_state, config={})

        # Get the REAL OTel trace ID (what Tempo stores)
        ctx = root_span.get_span_context()
        otel_trace_id = format(ctx.trace_id, '032x')

    duration = time.time() - start  # ← moved here, AFTER pipeline finishes

    obs.trace_pipeline(
        trace_id = trace_id,
        alert    = alert,
        severity = result["severity"],
        duration = duration,
        success  = True,
    )

    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)
    print(result["final_report"])
    print("=" * 60)
    print(f"\n✅ Done in {duration:.2f}s")
    print(f"   Tempo Trace ID  → {otel_trace_id}")   # ← matches Grafana table
    print(f"   Grafana link    → http://localhost:3000/explore?orgId=1&left={{\"datasource\":\"P214B5B846CF3925F\",\"queries\":[{{\"refId\":\"A\",\"queryType\":\"traceId\",\"query\":\"{otel_trace_id}\"}}],\"range\":{{\"from\":\"now-1h\",\"to\":\"now\"}}}}")
    print(f"   Grafana         → http://localhost:3000")
    print(f"   Prometheus      → http://localhost:9090")

    obs.otel.shutdown()

    return result

    
if __name__ == "__main__":
    run_investigation(
        "CRITICAL: CPU usage at 99% on production server prod-api-01. "
        "Response times degraded. Multiple services affected."
    )
    print("\nKeeping metrics server alive... Ctrl+C to stop")
    while True:
        time.sleep(10)
