"""
Migration script (run once)
============================
Sets  message = agent_name  and  line = agent_name
on every existing doc in rca-agent-traces.

Run once:
    PYTHONPATH=. python3 fix_opensearch_line_field.py
"""
import os
from opensearchpy import OpenSearch, RequestsHttpConnection
from opensearchpy.helpers import bulk

OPENSEARCH_URL  = os.getenv("OPENSEARCH_URL",  "http://localhost:9200")
OPENSEARCH_USER = os.getenv("OPENSEARCH_USER", "admin")
OPENSEARCH_PASS = os.getenv("OPENSEARCH_PASS", "admin")
INDEX           = "rca-agent-traces"

host    = OPENSEARCH_URL.replace("http://", "").replace("https://", "")
use_ssl = OPENSEARCH_URL.startswith("https")

client = OpenSearch(
    hosts=[{"host": host.split(":")[0], "port": int(host.split(":")[1])}],
    http_auth=(OPENSEARCH_USER, OPENSEARCH_PASS),
    use_ssl=use_ssl, verify_certs=False,
    connection_class=RequestsHttpConnection, timeout=30,
)
print("[Migration] ✅ Connected")

page      = client.search(index=INDEX, scroll="2m", size=500,
                          body={"query": {"match_all": {}},
                                "_source": ["agent_name", "message", "line"]})
scroll_id = page["_scroll_id"]
hits      = page["hits"]["hits"]
updated   = skipped = 0

while hits:
    actions = []
    for hit in hits:
        agent = hit["_source"].get("agent_name", "unknown")
        if hit["_source"].get("message") == agent and hit["_source"].get("line") == agent:
            skipped += 1
            continue
        actions.append({"_op_type": "update", "_index": INDEX, "_id": hit["_id"],
                        "doc": {"message": agent, "line": agent}})
    if actions:
        ok, errs = bulk(client, actions, raise_on_error=False)
        updated += ok

    page      = client.scroll(scroll_id=scroll_id, scroll="2m")
    scroll_id = page["_scroll_id"]
    hits      = page["hits"]["hits"]

client.clear_scroll(scroll_id=scroll_id)
print(f"[Migration] ✅ Done! Updated={updated}  Skipped={skipped}")
print("[Migration] Run: docker compose restart grafana")