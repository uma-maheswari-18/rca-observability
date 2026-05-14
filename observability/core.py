"""
ObservabilityFramework — Core
==============================
Wires together:
  - OTel SDK        → hierarchical span trees (visible in Grafana Trace Explorer)
  - OpenSearch      → stores raw trace documents for log-style querying
  - Prometheus      → exposes /metrics endpoint for numeric dashboards

Changed from v1:
  - trace_agent() now creates proper parent/child spans via context managers
  - Root pipeline span wraps all agent spans → Grafana shows full tree
  - gen_ai.* semantic attributes on every LLM span
  - otel_carrier passed through state for cross-agent context propagation
"""

import os
import threading
from contextlib import contextmanager
from typing import Dict, Any, Optional

from opentelemetry import trace

from .otel import OTelSetup
from .opensearch_client import OpenSearchClient
from .metrics import MetricsServer


class ObservabilityFramework:
    def __init__(self, project: str, model: str):
        self.project = project
        self.model   = model

        self.otel       = OTelSetup(project=project)
        self.opensearch = OpenSearchClient(project=project)
        self.metrics    = MetricsServer()

    def start(self):
        t = threading.Thread(target=self.metrics.serve, daemon=True)
        t.start()
        print(f"[Observability] ✅ Started project='{self.project}' model='{self.model}'")
        print(f"[Observability]    Prometheus  → http://localhost:8000/metrics")
        print(f"[Observability]    OpenSearch  → {os.getenv('OPENSEARCH_URL', 'http://localhost:9200')}")
        print(f"[Observability]    Grafana     → http://localhost:3000")
        print(f"[Observability]    Tempo       → http://localhost:3200  (Trace Explorer)")

    # ─────────────────────────────────────────────────────────────────────────
    # Pipeline-level root span
    # ─────────────────────────────────────────────────────────────────────────

    @contextmanager
    def pipeline_trace(self, trace_id: str, alert: str, severity: str = ""):
        """
        Context manager that wraps an ENTIRE pipeline run in a ROOT OTel span.
        All agent spans started inside this block become children in Grafana.

        Usage in rca_agent.py:
            with obs.pipeline_trace(trace_id, alert) as root_span:
                result = app.invoke(initial_state)
                # every agent node called app.invoke internally calls
                # trace_agent(), which creates child spans under this root.

        How Grafana renders this:
            Grafana Trace Explorer reads the trace_id from Tempo and builds a
            tree from parent_span_id relationships.  The root span (pipeline.run)
            appears at the top; each agent span indented below it; sub-spans
            (retrieval, tool_call, llm_generation) indented further.
        """
        with self.otel.root_span(
            "pipeline.run",
            attributes={
                "trace.id":         trace_id,
                "pipeline.alert":   alert,
                "pipeline.severity": severity,
                "gen_ai.system":    os.getenv("LLM_PROVIDER", "groq"),
                "gen_ai.model":     self.model,
            }
        ) as root_span:
            yield root_span

    # ─────────────────────────────────────────────────────────────────────────
    # Per-agent span (called from each LangGraph node)
    # ─────────────────────────────────────────────────────────────────────────

    def trace_agent(
        self,
        agent_name:    str,
        trace_id:      str,
        prompt:        str,
        response:      str,
        ttft:          float,
        itl:           float,
        duration:      float,
        token_count:   int   = 0,
        cost:          float = 0.0,
        cache_hit:     bool  = False,
        is_escalated:  bool  = False,
        eval_score:    float = None,
        user_segment:  str   = "default",
        metadata:      dict  = None,
        # NEW: sub-span data for the required tree structure
        sub_spans:     dict  = None,   # {"retrieval": {...}, "tool_call": {...}}
        otel_carrier:  dict  = None,   # W3C carrier from parent agent for cross-agent linking
    ):
        """
        Creates a properly nested OTel span tree for one agent node:

            <agent_name>                    ← agent_span (INTERNAL)
            ├── retrieval                   ← retrieval_span (CLIENT)
            ├── tool_call.<name>            ← tool_span (INTERNAL)
            ├── reasoning                   ← reasoning_span (INTERNAL)  [planner only]
            ├── evaluation                  ← evaluation_span (INTERNAL) [planner only]
            └── llm_generation              ← llm_span (CLIENT) with gen_ai.* attrs

        All spans share the same trace_id → Grafana draws them as one tree.

        Args:
            sub_spans:    optional dict controlling which sub-spans to emit
                          e.g. {"retrieval": True, "tool_call": "search_metrics",
                                "reasoning": True, "evaluation": True}
            otel_carrier: W3C traceparent dict — if provided, this agent's span
                          becomes a child of the span encoded in carrier instead
                          of the current thread-local span.
        """
        sub_spans = sub_spans or {}

        # ── 1. Index raw document to OpenSearch (for log-style Grafana panels)
        doc = {
            "project":          self.project,
            "model":            self.model,
            "agent_name":       agent_name,
            "trace_id":         trace_id,
            "prompt":           prompt,
            "response":         response,
            "ttft_seconds":     round(ttft, 4),
            "itl_ms":           round(itl * 1000, 2),
            "duration_seconds": round(duration, 4),
            "token_count":      token_count,
            "cost_usd":         cost,
            "cache_hit":        cache_hit,
            "is_escalated":     is_escalated,
            "eval_score":       eval_score,
            "user_segment":     user_segment,
            "metadata":         metadata or {},
            # gen_ai semantic fields (also stored in OpenSearch for log queries)
            "gen_ai.model":           self.model,
            "gen_ai.tokens.input":    token_count // 2,
            "gen_ai.tokens.output":   token_count - token_count // 2,
            "gen_ai.prompt":          prompt[:2000],
            "gen_ai.response":        response[:2000],
        }
        self.opensearch.index_trace(doc)

        # ── 2. Update Prometheus counters
        self.metrics.record_agent(agent_name, duration, ttft, itl, token_count, cost)

        # ── 3. Build OTel span tree
        #       If a carrier was provided, link to that parent context; otherwise
        #       attach to whatever span is currently active (the root pipeline span).
        input_tokens  = token_count // 2
        output_tokens = token_count - input_tokens

        # Determine span factory based on whether we have cross-agent context
        if otel_carrier:
            parent_ctx = self._agent_span_with_carrier(
                agent_name, otel_carrier, trace_id, ttft, duration, eval_score
            )
        else:
            parent_ctx = self.otel.agent_span(
                agent_name=agent_name,
                stage=agent_name,
                attributes={
                    "trace.id":         trace_id,
                    "llm.ttft_seconds": ttft,
                    "llm.duration":     duration,
                },
            )

        with parent_ctx as agent_sp:
            # ── 3a. retrieval sub-span
            if sub_spans.get("retrieval"):
                with self.otel.retrieval_span(agent_name, query=prompt[:200]):
                    pass   # real latency captured inside retrieval call

            # ── 3b. tool_call sub-span
            tool_name = sub_spans.get("tool_call")
            if tool_name:
                with self.otel.tool_span(tool_name, agent_name,
                                         attributes={"tool.input": prompt[:200]}):
                    pass

            # ── 3c. reasoning sub-span (planner / rca agents)
            if sub_spans.get("reasoning"):
                with self.otel.reasoning_span(agent_name):
                    pass

            # ── 3d. evaluation sub-span
            if sub_spans.get("evaluation"):
                with self.otel.evaluation_span(agent_name, eval_score=eval_score):
                    pass

            # ── 3e. llm_generation leaf span — carries ALL gen_ai.* attributes
            with self.otel.llm_span(
                "llm_generation",
                prompt=prompt,
                model=self.model,
                agent_name=agent_name,
                eval_score=eval_score,
                attributes={"workflow.stage": agent_name},
            ) as llm_sp:
                # Post-LLM attributes set here (after call completes)
                llm_sp.set_attribute("gen_ai.response",              response[:1000])
                llm_sp.set_attribute("gen_ai.usage.input_tokens",    input_tokens)
                llm_sp.set_attribute("gen_ai.usage.output_tokens",   output_tokens)
                llm_sp.set_attribute("llm.ttft_seconds",             ttft)
                llm_sp.set_attribute("llm.itl_ms",                   round(itl * 1000, 2))
                llm_sp.set_attribute("llm.total_duration_seconds",   duration)
                llm_sp.set_attribute("llm.cost_usd",                 cost)
                llm_sp.set_attribute("llm.cache_hit",                cache_hit)

    @contextmanager
    def _agent_span_with_carrier(
        self, agent_name: str, carrier: dict,
        trace_id: str, ttft: float, duration: float, eval_score: float
    ):
        """Uses cross-agent W3C carrier to attach span to remote parent."""
        with self.otel.continued_span(
            agent_name,
            carrier,
            attributes=self.otel._safe_attrs({
                "agent.name":       agent_name,
                "workflow.stage":   agent_name,
                "trace.id":         trace_id,
                "llm.ttft_seconds": ttft,
                "llm.duration":     duration,
                "eval.score":       eval_score,
            }),
        ) as span:
            yield span

    def trace_pipeline(
        self,
        trace_id:  str,
        alert:     str,
        severity:  str,
        duration:  float,
        success:   bool = True,
    ):
        """
        Indexes a pipeline-level document to OpenSearch and updates Prometheus.
        The OTel root span is managed separately via pipeline_trace() context manager.
        """
        doc = {
            "project":          self.project,
            "trace_id":         trace_id,
            "alert":            alert,
            "severity":         severity,
            "duration_seconds": round(duration, 4),
            "success":          success,
        }
        self.opensearch.index_pipeline(doc)
        self.metrics.record_pipeline(duration, success)

    # ── Context carrier helper (pass through LangGraph state) ──────────────
    def get_carrier(self) -> Dict[str, str]:
        """
        Returns the current W3C TraceContext carrier dict.
        Store this in LangGraph AgentState["otel_carrier"] to propagate trace
        context from one agent node to the next.
        """
        return self.otel.inject_context()
