import os
import time
from observability import init, get

def test_otel():
    print("Initializing observability...")
    init(project="test-otel", model="test-model")
    obs = get()
    
    print("Sending test agent trace...")
    obs.trace_agent(
        agent_name="test-agent",
        trace_id="test-trace-123",
        prompt="Hello",
        response="World",
        ttft=0.1,
        itl=0.01,
        duration=0.5
    )
    
    print("Sending test pipeline trace...")
    obs.trace_pipeline(
        trace_id="test-trace-123",
        alert="Test Alert",
        severity="P3",
        duration=1.0,
        success=True
    )
    
    print("Done. Check OTel Collector logs and OpenSearch.")

if __name__ == "__main__":
    test_otel()
