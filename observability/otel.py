"""
OTel Setup — LLM Observability
================================
Configures OpenTelemetry SDK with:
  - TracerProvider  → creates hierarchical parent/child spans
  - OTLP Exporter  → ships to OTel Collector → Tempo (Grafana Trace Explorer)
  - gen_ai.*        → semantic attributes for LLM observability
  - Context propagation across agents via W3C TraceContext

Expected trace tree visible in Grafana Trace Explorer:
  ROOT (pipeline.run)
  ├── investigator
  │   ├── retrieval
  │   ├── tool_call
  │   └── llm_generation
  ├── planner
  │   ├── reasoning
  │   └── evaluation
  ├── rca
  ├── report
  └── triage
"""

import os
import logging
from contextlib import contextmanager
from typing import Optional, Dict, Any

from opentelemetry import trace, context
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.resources import Resource
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from opentelemetry.propagators.composite import CompositePropagator
from opentelemetry.baggage.propagation import W3CBaggagePropagator
from opentelemetry.trace import SpanKind, Status, StatusCode

# ── Suppress noisy OTel retry/export warning logs ──────────────────────────
logging.getLogger("opentelemetry.sdk.trace.export").setLevel(logging.CRITICAL)
logging.getLogger("opentelemetry.exporter.otlp").setLevel(logging.CRITICAL)

# ── W3C TraceContext + Baggage propagator (for cross-agent context) ─────────
_propagator = CompositePropagator([TraceContextTextMapPropagator(), W3CBaggagePropagator()])


class OTelSetup:
    """
    Configures OpenTelemetry for LLM agent tracing.

    Key design decisions:
    1. Uses Tempo as trace backend → Grafana Trace Explorer renders full span tree natively.
    2. Falls back to OTel Collector / OpenSearch if Tempo unavailable.
    3. Injects gen_ai.* semantic conventions on every LLM span.
    4. Exposes context_carrier helpers for cross-process/cross-agent propagation.
    """

    def __init__(self, project: str):
        self.project = project
        self.tracer = self._setup()

    def _setup(self) -> trace.Tracer:
        resource = Resource.create({
            "service.name":      self.project,
            "service.version":   "2.0.0",
            "service.namespace": "rca-observability",
        })

        provider = TracerProvider(resource=resource)
        otel_enabled = os.getenv("OTEL_ENABLED", "true").lower() != "false"

        if otel_enabled:
            self._attach_exporters(provider)

        trace.set_tracer_provider(provider)

        # Register composite propagator globally (needed for inject/extract)
        from opentelemetry import propagate
        propagate.set_global_textmap(_propagator)

        return trace.get_tracer(self.project)

    def _attach_exporters(self, provider: TracerProvider):
        """
        Attaches OTLP exporters.

        Priority:
          1. Tempo endpoint  → Grafana Trace Explorer renders span trees natively
          2. OTel Collector  → routes to OpenSearch (documents) + debug output

        Why Tempo for Grafana?
          Grafana's Trace Explorer (Explore → TraceQL) is wired to the Tempo
          datasource.  When you send spans to Tempo via OTLP, Grafana can:
            - Display the full parent→child waterfall
            - Let you click each span and see all attributes (gen_ai.prompt, etc.)
            - Run TraceQL: { span.agent.name = "investigator" }
          The OpenSearch datasource can show log-style trace rows but does NOT
          render the span tree waterfall — that requires Tempo.
        """
        # ── 1. Tempo exporter (primary — native Grafana Trace Explorer)
        tempo_endpoint = os.getenv("TEMPO_OTLP_ENDPOINT", "http://localhost:4318")
        try:
            tempo_exporter = OTLPSpanExporter(
                endpoint=f"{tempo_endpoint}/v1/traces",
                timeout=2,
            )
            provider.add_span_processor(
                BatchSpanProcessor(
                    tempo_exporter,
                    max_export_batch_size=512,
                    schedule_delay_millis=2000,
                    export_timeout_millis=3000,
                    max_queue_size=2048,
                )
            )
            print(f"[OTel] ✅ Tempo OTLP  → {tempo_endpoint}  (Grafana Trace Explorer ready)")
        except Exception as e:
            print(f"[OTel] ⚠️  Tempo exporter failed ({e}).")

        # ── 2. OTel Collector exporter (secondary → OpenSearch + debug)
        otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
        if otlp_endpoint != tempo_endpoint:   # avoid double-exporting to same host
            try:
                otlp_exporter = OTLPSpanExporter(
                    endpoint=f"{otlp_endpoint}/v1/traces",
                    timeout=2,
                )
                provider.add_span_processor(
                    BatchSpanProcessor(
                        otlp_exporter,
                        max_export_batch_size=512,
                        schedule_delay_millis=5000,
                        export_timeout_millis=3000,
                        max_queue_size=2048,
                    )
                )
                print(f"[OTel] ✅ OTel Collector → {otlp_endpoint}")
            except Exception as e:
                print(f"[OTel] ⚠️  OTel Collector exporter failed ({e}). Spans will be no-ops.")

    # ─────────────────────────────────────────────────────────────────────────
    # Span factory helpers — build the required tree
    # ─────────────────────────────────────────────────────────────────────────

    @contextmanager
    def root_span(self, pipeline_name: str, attributes: Dict[str, Any] = None):
        """
        Creates the ROOT trace span for an entire pipeline run.
        Every agent span started while this context is active becomes a child.

        Grafana renders this as the top-level row in the trace waterfall.
        """
        with self.tracer.start_as_current_span(
            name=pipeline_name,
            kind=SpanKind.SERVER,
            attributes=self._safe_attrs({
                "workflow.stage": "pipeline",
                "agent.name":     "pipeline",
                **(attributes or {}),
            }),
        ) as span:
            yield span

    @contextmanager
    def agent_span(self, agent_name: str, stage: str, attributes: Dict[str, Any] = None):
        """
        Creates a child span for one agent node.
        Must be called while a parent span context is active (inside root_span).

        Grafana renders these as indented rows under ROOT.
        """
        with self.tracer.start_as_current_span(
            name=agent_name,
            kind=SpanKind.INTERNAL,
            attributes=self._safe_attrs({
                "agent.name":    agent_name,
                "workflow.stage": stage,
                **(attributes or {}),
            }),
        ) as span:
            yield span

    @contextmanager
    def llm_span(
        self,
        span_name: str,
        *,
        prompt: str,
        model: str,
        agent_name: str,
        tool_name: str = None,
        eval_score: float = None,
        attributes: Dict[str, Any] = None,
    ):
        """
        Creates a leaf-level LLM generation span with gen_ai.* semantic attributes.
        Call INSIDE an agent_span context so it appears as a child in Grafana.

        OpenTelemetry GenAI semantic convention attributes set here:
          gen_ai.system              LLM provider ("groq", "openai", "anthropic")
          gen_ai.request.model       Model name/version
          gen_ai.prompt              Truncated input prompt
          gen_ai.response            Truncated LLM response  ← set via span after yield
          gen_ai.usage.input_tokens  Input token count       ← set via span after yield
          gen_ai.usage.output_tokens Output token count      ← set via span after yield
          agent.name                 Which agent owns this span
          workflow.stage             Pipeline stage label
          tool.name                  If this is a tool_call span
          eval.score                 Quality score from evaluator
        """
        attrs = {
            "gen_ai.system":        os.getenv("LLM_PROVIDER", "groq"),
            "gen_ai.request.model": model,
            "gen_ai.prompt":        prompt[:1000],
            "agent.name":           agent_name,
            "workflow.stage":       "llm_generation",
            **(attributes or {}),
        }
        if tool_name:
            attrs["tool.name"] = tool_name
        if eval_score is not None:
            attrs["eval.score"] = float(eval_score)

        with self.tracer.start_as_current_span(
            name=span_name,
            kind=SpanKind.CLIENT,
            attributes=self._safe_attrs(attrs),
        ) as span:
            yield span
            # Caller should set after the LLM call completes:
            #   span.set_attribute("gen_ai.response", response[:1000])
            #   span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
            #   span.set_attribute("gen_ai.usage.output_tokens", output_tokens)

    @contextmanager
    def tool_span(self, tool_name: str, agent_name: str, attributes: Dict[str, Any] = None):
        """Creates a tool_call child span under the current agent span."""
        with self.tracer.start_as_current_span(
            name=f"tool_call.{tool_name}",
            kind=SpanKind.INTERNAL,
            attributes=self._safe_attrs({
                "tool.name":      tool_name,
                "agent.name":     agent_name,
                "workflow.stage": "tool_execution",
                **(attributes or {}),
            }),
        ) as span:
            yield span

    @contextmanager
    def retrieval_span(self, agent_name: str, query: str, attributes: Dict[str, Any] = None):
        """Creates a retrieval child span (evidence fetch / vector DB lookup)."""
        with self.tracer.start_as_current_span(
            name="retrieval",
            kind=SpanKind.CLIENT,
            attributes=self._safe_attrs({
                "agent.name":      agent_name,
                "workflow.stage":  "retrieval",
                "retrieval.query": query[:500],
                **(attributes or {}),
            }),
        ) as span:
            yield span

    @contextmanager
    def reasoning_span(self, agent_name: str, attributes: Dict[str, Any] = None):
        """Creates a reasoning/planning child span."""
        with self.tracer.start_as_current_span(
            name="reasoning",
            kind=SpanKind.INTERNAL,
            attributes=self._safe_attrs({
                "agent.name":    agent_name,
                "workflow.stage": "reasoning",
                **(attributes or {}),
            }),
        ) as span:
            yield span

    @contextmanager
    def evaluation_span(self, agent_name: str, eval_score: float = None, attributes: Dict[str, Any] = None):
        """Creates an evaluation child span."""
        attrs = {
            "agent.name":    agent_name,
            "workflow.stage": "evaluation",
            **(attributes or {}),
        }
        if eval_score is not None:
            attrs["eval.score"] = float(eval_score)
        with self.tracer.start_as_current_span(
            name="evaluation",
            kind=SpanKind.INTERNAL,
            attributes=self._safe_attrs(attrs),
        ) as span:
            yield span

    # ─────────────────────────────────────────────────────────────────────────
    # Context propagation — cross-agent / cross-process
    # ─────────────────────────────────────────────────────────────────────────

    def inject_context(self) -> Dict[str, str]:
        """
        Serialises the CURRENT active span context into a W3C TraceContext
        carrier dict.  Pass this dict through LangGraph state (or HTTP headers,
        message queues, etc.) so the receiving agent can attach child spans to
        the same trace.

        Returns:
            {"traceparent": "00-<trace_id>-<span_id>-01", "tracestate": "..."}

        How it works:
            OTel's W3C propagator reads the current span from thread-local
            context and encodes trace_id + span_id into the 'traceparent' header.
            The receiving side calls extract_context(carrier) to rebuild the
            parent span reference, then starts new spans as children of it.
        """
        carrier: Dict[str, str] = {}
        _propagator.inject(carrier)
        return carrier

    def extract_context(self, carrier: Dict[str, str]) -> context.Context:
        """
        Reconstructs an OTel context from a W3C TraceContext carrier.
        Use this in the receiving agent so its spans appear as children of
        the sender's span in Grafana.

        Args:
            carrier: dict with 'traceparent' (and optionally 'tracestate')

        Returns:
            An OTel Context object — pass as `context=` to start_as_current_span.
        """
        return _propagator.extract(carrier)

    @contextmanager
    def continued_span(self, name: str, carrier: Dict[str, str], **kwargs):
        """
        Starts a span that is a CHILD of a remote/cross-agent span.
        This is the primary entry-point for cross-agent trace stitching.

        Usage (in a downstream agent receiving context via LangGraph state):
            carrier = state["otel_carrier"]   # injected by upstream agent
            with otel.continued_span("planner", carrier) as span:
                # This span appears under the upstream agent in Grafana
                ...

        Grafana rendering:
            Because the span has the same trace_id as the root but a parent_span_id
            pointing to the upstream span, Grafana draws it as a connected child
            in the waterfall — even if it ran in a different process.
        """
        ctx = self.extract_context(carrier)
        with self.tracer.start_as_current_span(name, context=ctx, **kwargs) as span:
            yield span

    # ─────────────────────────────────────────────────────────────────────────
    # Utilities
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _safe_attrs(d: Dict[str, Any]) -> Dict[str, Any]:
        """OTel only accepts str, bool, int, float attribute values."""
        return {
            k: v if isinstance(v, (bool, int, float)) else str(v)
            for k, v in d.items()
            if v is not None
        }

    @staticmethod
    def mark_error(span: trace.Span, exc: Exception):
        """Marks a span as errored with exception details."""
        span.set_status(Status(StatusCode.ERROR, str(exc)))
        span.record_exception(exc)

    # ── Legacy shim — keeps old call_agent() code working ──────────────────
    def start_span(self, name: str, attributes: dict = None):
        """Deprecated: prefer agent_span() / llm_span() context managers."""
        span = self.tracer.start_span(name)
        if attributes:
            for k, v in attributes.items():
                span.set_attribute(k, str(v))
        return span

    def shutdown(self):
        """Force flush all buffered spans before process exit."""
        provider = trace.get_tracer_provider()
        if hasattr(provider, 'force_flush'):
            provider.force_flush(timeout_millis=5000)
        if hasattr(provider, 'shutdown'):
            provider.shutdown()
        print("[OTel] ✅ Spans flushed and exporter shut down.")

