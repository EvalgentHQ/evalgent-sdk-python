# evalgent

Evalgent's Python SDK for voice agents. Add one line, and every call your Pipecat or LiveKit
Agents voice agent takes reaches [Evalgent](https://evalgent.com) for testing and observability.

**In beta.**

## Install

```bash
pip install "evalgent[pipecat]>=0.1.0b5"   # Pipecat
pip install "evalgent[livekit]>=0.1.0b5"   # LiveKit Agents
```

Python 3.11+. Pipecat 0.0.68+ or LiveKit Agents 1.2.3+.

## Quickstart

Set your SDK key (create one in Evalgent: Settings › API keys) and the agent's ID (the ID you
gave the agent in Evalgent):

```bash
export EVALGENT_OBS_API_KEY="ev_…"
export EVALGENT_AGENT_ID="your-agent-id"
```

**Pipecat**

```python
import evalgent

evalgent.init()  # once at start-up, before the pipeline is built
```

**LiveKit Agents**

```python
import evalgent
from evalgent import livekit as evalgent_livekit

evalgent.init()  # once at start-up


async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(...)
    evalgent_livekit.observe(ctx, session)  # before session.start()
    await session.start(agent=MyAgent(), room=ctx.room)
```

SDK keys start with `ev_`. Older `evg_…` keys no longer work: create an SDK key, and use
`evalgent` 0.1.0b5 or newer (earlier releases don't accept `ev_` keys).

Check the setup:

```bash
python -m evalgent verify
```

## What it sends

For each call: its traces, both sides of the audio, its start, end and outcome, and the
agent's setup (prompt and tools). Nothing is sent until `init()` runs, and the SDK never stops
your agent if Evalgent can't be reached.

## Privacy

| Setting | What it does |
| --- | --- |
| `EVALGENT_ENABLED=false` | Turns the SDK off without a code change |
| `capture_content=False` | Leaves out transcripts, prompts and tool data; keeps timings |
| `redact=` | Your function to mask or drop fields before they're sent |
| `record=False` | Sends no audio |
| `defer_upload=True` | Uploads a call's audio only after you confirm consent |

Each setting is an argument to `init()`. Recording calls may need the caller's consent where
you operate.

## License

Apache-2.0. See [LICENSE](LICENSE).
