"""ARL's LLM proxy: sits between an agent and the model API and records every call.

    agent ──► ARL proxy (localhost) ──► api.anthropic.com
                 │
                 └─ one CallRecord per call: timing, tokens, cache use, stop reason, tool calls

Build order (each file's tests are its spec):
    1. sse.py     -> tests/test_proxy_sse.py      parse a byte stream into events
    2. record.py  -> tests/test_proxy_record.py   turn events into a CallRecord
    3. app.py     -> tests/test_proxy_app.py      the FastAPI server that forwards and records
    4. scripts/run_proxy.py                       run it for real, point PulseAgent at it
"""
