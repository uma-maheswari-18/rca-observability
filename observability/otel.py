"""
OTel Setup — OpenSearch Native
================================
Configures the OpenTelemetry SDK to export spans to the OTel Collector
which forwards them to Data Prepper → OpenSearch Trace Analytics indices.

Exporter endpoint: OTEL_EXPORTER_OTLP_ENDPOINT (default: http://localhost:4319)
  OTel Collector (HTTP :4319)
    → Data Prepper (gRPC :21890)
      → opensearch: otel-v1-apm-span-*
      → opensearch: otel-v1-apm-service-map*
        → OpenSearch Dashboards Trace Analytics (waterfall UI)
"""

import os
from contextlib import contextmanager
from typing import Dict, Any, Optional

from opentelemetry import trace, propagate
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.trace import SpanKind, Status, StatusCode
from opentelemetry.propagators.textmap import DefaultGetter, DefaultSetter
from opentelemetry.propagate import inject, extract


class OTelSetup:
    def __init__(self, project: str):
        self.project = project
        self.tracer  = self._init_tracer()

    def _init_tracer(self):
        resource = Resource.create({
            "service.name":        self.project,
            "service.version":     "1.0.0",
            "deployment.environment": os.getenv("ENVIRONMENT", "local"),
        })

        # ── Export to OTel Collector HTTP endpoint
        # Collector fans out to: Data Prepper (trace waterfall) + OpenSearch (raw docs)
        endpoint = os.getenv(
            "OTEL_EXPORTER_OTLP_ENDPOINT",
            "http://localhost:4319"   # OTel Collector HTTP port
        )

        exporter = OTLPSpanExporter(
            endpoint=f"{endpoint}/v1/traces",
        )

        provider = TracerProvider(resource=resource)
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)

        print(f"[OTel] ✅ Exporter → {endpoint}/v1/traces")
        print(f"[OTel]    Traces visible in OpenSearch Dashboards → http://localhost:5601/app/observability-traces")

        return trace.get_tracer(self.project)

    # ── Root pipeline span ──────────────────────────────────────────────────

    @contextmanager
    def root_span(self, name: str, attributes: dict = None):
        """Creates the root span for the entire pipeline run."""
        with self.tracer.start_as_current_span(
            name,
            kind=SpanKind.SERVER,
            attributes=self._safe_attrs(attributes or {}),
        ) as span:
            try:
                yield span
            except Exception as e:
                span.set_status(Status(StatusCode.ERROR, str(e)))
                raise

    # ── Agent span ──────────────────────────────────────────────────────────

    @contextmanager
    def agent_span(self, agent_name: str, stage: str, attributes: dict = None):
        """
        Creates an agent-level span.
        gen_ai.operation.name = "agent" → OpenSearch 3.6 colors this as [Agent] green
        """
        with self.tracer.start_as_current_span(
            agent_name,
            kind=SpanKind.INTERNAL,
            attributes=self._safe_attrs({
                "gen_ai.operation.name": "agent",      # ← OpenSearch 3.6 Agent Graph
                "agent.name":            agent_name,
                "workflow.stage":        stage,
                **(attributes or {}),
            }),
        ) as span:
            yield span

    # ── Sub-spans ───────────────────────────────────────────────────────────

    @contextmanager
    def retrieval_span(self, agent_name: str, query: str = ""):
        with self.tracer.start_as_current_span(
            "retrieval",
            kind=SpanKind.CLIENT,
            attributes=self._safe_attrs({
                "gen_ai.operation.name": "agent",      # treated as agent sub-step
                "agent.name":            agent_name,
                "retrieval.query":       query,
                "db.system":             "opensearch",
            }),
        ) as span:
            yield span

    @contextmanager
    def tool_span(self, tool_name: str, agent_name: str, attributes: dict = None):
        with self.tracer.start_as_current_span(
            f"tool_call.{tool_name}",
            kind=SpanKind.INTERNAL,
            attributes=self._safe_attrs({
                "gen_ai.operation.name": "execute_tool",   # ← [Tool] pink in Agent Graph
                "gen_ai.tool.name":      tool_name,
                "agent.name":            agent_name,
                "tool.name":             tool_name,
                **(attributes or {}),
            }),
        ) as span:
            yield span

    @contextmanager
    def reasoning_span(self, agent_name: str):
        with self.tracer.start_as_current_span(
            "reasoning",
            kind=SpanKind.INTERNAL,
            attributes=self._safe_attrs({
                "gen_ai.operation.name": "agent",
                "agent.name":            agent_name,
            }),
        ) as span:
            yield span

    @contextmanager
    def evaluation_span(self, agent_name: str, eval_score: float = None):
        attrs = {
            "gen_ai.operation.name": "agent",
            "agent.name":            agent_name,
        }
        if eval_score is not None:
            attrs["eval.score"] = eval_score
        with self.tracer.start_as_current_span(
            "evaluation",
            kind=SpanKind.INTERNAL,
            attributes=self._safe_attrs(attrs),
        ) as span:
            yield span

    @contextmanager
    def llm_span(
        self,
        name:       str,
        prompt:     str,
        model:      str,
        agent_name: str,
        eval_score: float = None,
        attributes: dict  = None,
    ):
        """
        LLM generation leaf span.
        gen_ai.operation.name = "chat" → OpenSearch 3.6 colors this as [LLM] pink
        """
        attrs = {
            "gen_ai.operation.name":  "chat",          # ← [LLM] label in Agent Graph
            "gen_ai.system":          os.getenv("LLM_PROVIDER", "groq"),
            "gen_ai.request.model":   model,
            "gen_ai.prompt":          prompt[:2000],
            "agent.name":             agent_name,
            **(attributes or {}),
        }
        if eval_score is not None:
            attrs["eval.score"] = eval_score

        with self.tracer.start_as_current_span(
            name,
            kind=SpanKind.CLIENT,
            attributes=self._safe_attrs(attrs),
        ) as span:
            yield span

    # ── Cross-agent context propagation ────────────────────────────────────

    def inject_context(self) -> Dict[str, str]:
        """Injects current span context into a W3C traceparent carrier dict."""
        carrier = {}
        inject(carrier)
        return carrier

    @contextmanager
    def continued_span(self, name: str, carrier: dict, attributes: dict = None):
        """
        Continues a trace from a W3C carrier.
        Used to link agent spans across LangGraph state boundaries.
        """
        ctx = extract(carrier)
        with self.tracer.start_as_current_span(
            name,
            context=ctx,
            kind=SpanKind.INTERNAL,
            attributes=self._safe_attrs(attributes or {}),
        ) as span:
            yield span

    # ── Helpers ─────────────────────────────────────────────────────────────

    def shutdown(self):
        """
        Flush and shut down the OTel SDK.
        Call this at the end of your pipeline run to ensure all pending spans
        are exported to the OTel Collector before the process exits.
        """
        provider = trace.get_tracer_provider()
        if hasattr(provider, "shutdown"):
            provider.shutdown()
            print("[OTel] ✅ Tracer provider shut down — all spans flushed.")

    def _safe_attrs(self, attrs: dict) -> dict:
        """OTel only accepts str, bool, int, float — filter out None values."""
        result = {}
        for k, v in attrs.items():
            if v is None:
                continue
            if isinstance(v, (str, bool, int, float)):
                result[k] = v
            else:
                result[k] = str(v)
        return result
