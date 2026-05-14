"""
Prometheus Metrics
==================
Exposes /metrics endpoint on port 8000.

Metrics tracked:
  - rca_agent_runs_total          → counter per agent
  - rca_agent_latency_seconds     → histogram per agent
  - rca_agent_ttft_seconds        → histogram per agent (Time To First Token)
  - rca_agent_itl_ms              → histogram per agent (Inter Token Latency)
  - rca_pipeline_runs_total       → counter (success/fail)
  - rca_pipeline_duration_seconds → histogram
  - rca_llm_tokens_total          → counter
  - rca_llm_cost_usd_total         → counter
"""

import os
from prometheus_client import (
    Counter, Histogram, start_http_server,
    REGISTRY, CollectorRegistry
)


class MetricsServer:
    def __init__(self):
        port = int(os.getenv("PROMETHEUS_PORT", "8000"))
        self.port = port

        # ── Per-agent metrics ──────────────────────────────────
        self.agent_runs = Counter(
            "rca_agent_runs_total",
            "Total agent node executions",
            ["agent_name"]
        )
        self.agent_latency = Histogram(
            "rca_agent_latency_seconds",
            "Agent node total duration",
            ["agent_name"],
            buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
        )
        self.agent_ttft = Histogram(
            "rca_agent_ttft_seconds",
            "Time To First Token per agent",
            ["agent_name"],
            buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
        )
        self.agent_itl = Histogram(
            "rca_agent_itl_ms",
            "Inter Token Latency in milliseconds per agent",
            ["agent_name"],
            buckets=[1, 5, 10, 25, 50, 100, 250, 500]
        )

        self.agent_tokens = Counter(
            "rca_llm_tokens_total",
            "Total tokens used by the LLM",
            ["agent_name"]
        )

        self.agent_cost = Counter(
            "rca_llm_cost_usd_total",
            "Total estimated cost in USD",
            ["agent_name"]
        )

        # ── Pipeline-level metrics ─────────────────────────────
        self.pipeline_runs = Counter(
            "rca_pipeline_runs_total",
            "Total pipeline runs",
            ["status"]   # success / failure
        )
        self.pipeline_duration = Histogram(
            "rca_pipeline_duration_seconds",
            "Full pipeline (all 5 agents) duration",
            buckets=[1, 5, 10, 30, 60, 120]
        )

    def serve(self):
        """Start Prometheus HTTP server (runs in background thread)."""
        try:
            start_http_server(self.port)
            print(f"[Prometheus] ✅ Metrics server on port {self.port}")
        except OSError:
            print(f"[Prometheus] ⚠️  Port {self.port} already in use — metrics server skipped")

    def record_agent(self, agent_name: str, duration: float, ttft: float, itl: float, tokens: int = 0, cost: float = 0.0):
        """Update all per-agent metrics."""
        self.agent_runs.labels(agent_name=agent_name).inc()
        self.agent_latency.labels(agent_name=agent_name).observe(duration)
        self.agent_ttft.labels(agent_name=agent_name).observe(ttft)
        self.agent_itl.labels(agent_name=agent_name).observe(itl * 1000)  # convert to ms
        
        if tokens > 0:
            self.agent_tokens.labels(agent_name=agent_name).inc(tokens)
            
        if cost > 0:
            self.agent_cost.labels(agent_name=agent_name).inc(cost)
        else:
            # If cost is 0 or missing, explicitly increment by 0 to ensure the metric exists
            self.agent_cost.labels(agent_name=agent_name).inc(0)

    def record_pipeline(self, duration: float, success: bool):
        """Update pipeline-level metrics."""
        status = "success" if success else "failure"
        self.pipeline_runs.labels(status=status).inc()
        self.pipeline_duration.observe(duration)