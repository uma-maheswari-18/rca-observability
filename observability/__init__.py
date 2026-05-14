"""
Observability Framework
=======================
Usage (one line in any project):

    from observability import init
    init(project="my-agent", model="groq")

That's it. Everything is automatically captured:
  - LLM traces (prompt, response, TTFT, ITL)
  - Agent metrics (latency, token count, error rate)
  - Pipeline metrics (total duration, success/fail)
  - All sent to OpenSearch → visible in Grafana
"""

from .core import ObservabilityFramework

# Global singleton
_framework: ObservabilityFramework | None = None


def init(project: str = "default", model: str = "groq") -> ObservabilityFramework:
    """
    Initialize the observability framework.
    Call once at the top of any project.

    Args:
        project: Name of your project/agent (used as index prefix in OpenSearch)
        model:   LLM provider name (groq, openai, anthropic, etc.)

    Returns:
        ObservabilityFramework instance (you can ignore this)
    """
    global _framework
    _framework = ObservabilityFramework(project=project, model=model)
    _framework.start()
    return _framework


def get() -> ObservabilityFramework:
    """Get the global framework instance."""
    if _framework is None:
        raise RuntimeError("Observability not initialized. Call init() first.")
    return _framework


__all__ = ["init", "get", "ObservabilityFramework"]