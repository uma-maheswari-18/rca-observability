"""
OpenSearch Client
=================
Handles all reads/writes to OpenSearch.

Two indices per project:
  {project}-traces    → one doc per agent call (prompt, response, TTFT, ITL...)
  {project}-pipeline  → one doc per full RCA run (alert, severity, total duration)
"""

import os
import json
from datetime import datetime, timezone
from opensearchpy import OpenSearch, RequestsHttpConnection
from opensearchpy.exceptions import NotFoundError


class OpenSearchClient:
    def __init__(self, project: str):
        self.project        = project
        self.traces_index   = f"{project}-traces"
        self.pipeline_index = f"{project}-pipeline"
        self.client         = self._connect()
        self._ensure_indices()

    def _connect(self) -> OpenSearch:
        url      = os.getenv("OPENSEARCH_URL",  "http://localhost:9200")
        user     = os.getenv("OPENSEARCH_USER", "admin")
        password = os.getenv("OPENSEARCH_PASS", "admin")

        host = url.replace("http://", "").replace("https://", "")
        use_ssl = url.startswith("https")

        client = OpenSearch(
            hosts=[{"host": host.split(":")[0], "port": int(host.split(":")[1])}],
            http_auth=(user, password),
            use_ssl=use_ssl,
            verify_certs=False,
            connection_class=RequestsHttpConnection,
        )
        try:
            info = client.info()
            print(f"[OpenSearch] ✅ Connected — version {info['version']['number']}")
        except Exception as e:
            print(f"[OpenSearch] ⚠️  Could not connect: {e}")
        return client

    def _ensure_indices(self):
        """Create indices with proper mappings if they don't exist."""

        traces_mapping = {
            "mappings": {
                "properties": {
                    "project":          {"type": "keyword"},
                    "model":            {"type": "keyword"},
                    "agent_name":       {"type": "keyword"},
                    "trace_id":         {"type": "keyword"},
                    "prompt":           {"type": "text"},
                    "response":         {"type": "text"},
                    "ttft_seconds":     {"type": "float"},
                    "itl_ms":           {"type": "float"},
                    "duration_seconds": {"type": "float"},
                    "token_count":      {"type": "integer"},
                    "cost_usd":         {"type": "float"},
                    "timestamp":        {"type": "date"},
                    "metadata":         {"type": "object", "dynamic": True},
                }
            }
        }

        pipeline_mapping = {
            "mappings": {
                "properties": {
                    "project":          {"type": "keyword"},
                    "trace_id":         {"type": "keyword"},
                    "alert":            {"type": "text"},
                    "severity":         {"type": "keyword"},
                    "duration_seconds": {"type": "float"},
                    "success":          {"type": "boolean"},
                    "timestamp":        {"type": "date"},
                }
            }
        }

        for index, mapping in [
            (self.traces_index,   traces_mapping),
            (self.pipeline_index, pipeline_mapping),
        ]:
            try:
                if not self.client.indices.exists(index=index):
                    self.client.indices.create(index=index, body=mapping)
                    print(f"[OpenSearch] ✅ Created index: {index}")
                else:
                    print(f"[OpenSearch] ✅ Index exists: {index}")
            except Exception as e:
                print(f"[OpenSearch] ⚠️  Index setup failed for {index}: {e}")

    def index_trace(self, doc: dict):
        """Store one agent trace document."""
        doc["timestamp"] = datetime.now(timezone.utc).isoformat()

        # Build a clean one-line summary — Grafana logs panel uses this
        # as the collapsed row text instead of the raw _source blob
        # "message" = field Grafana OpenSearch plugin always uses as the log body text.
        # Storing agent_name here guarantees the collapsed row shows just the agent name
        # regardless of dashboard logMessageField settings.
        doc["message"] = doc.get("agent_name", "unknown")
        doc["line"]    = doc.get("agent_name", "unknown")

        # Grafana logs panel reliably shows keyword-typed fields in expand view.
        # Store prompt + response as *_display copies so they always appear
        # when the user clicks ▶ to expand a row.
        doc["prompt_display"]   = doc.get("prompt", "")
        doc["response_display"] = doc.get("response", "")

        try:
            self.client.index(index=self.traces_index, body=doc)
        except Exception as e:
            print(f"[OpenSearch] ⚠️  Failed to index trace: {e}")

    def index_pipeline(self, doc: dict):
        """Store one pipeline run document."""
        doc["timestamp"] = datetime.now(timezone.utc).isoformat()
        try:
            self.client.index(index=self.pipeline_index, body=doc)
        except Exception as e:
            print(f"[OpenSearch] ⚠️  Failed to index pipeline: {e}")

    def search_traces(self, trace_id: str) -> list:
        """Fetch all agent traces for a given trace_id (one full RCA run)."""
        try:
            res = self.client.search(
                index=self.traces_index,
                body={
                    "query": {"term": {"trace_id": trace_id}},
                    "sort": [{"timestamp": "asc"}],
                    "size": 20,
                }
            )
            return [hit["_source"] for hit in res["hits"]["hits"]]
        except Exception as e:
            print(f"[OpenSearch] ⚠️  Search failed: {e}")
            return []