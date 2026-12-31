# evalgent

Evalgent's Python SDK for voice agents. Add one line, and every call your Pipecat or LiveKit
Agents voice agent takes reaches [Evalgent](https://evalgent.com) for testing and observability.

## Install

```bash
pip install "evalgent[pipecat]>=1.0,<2"   # Pipecat
pip install "evalgent[livekit]>=1.0,<2"   # LiveKit Agents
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

## How Evalgent adjusts the SDK

So you don't need a new release for every change, Evalgent's replies can ask the SDK to adjust
what it sends. When it starts, the SDK also asks once, in the background (your agent never
waits for it). Evalgent can ask the SDK to:

- send an agent's setup once (a prompt filled in per caller is still only sent once the same
  one repeats across calls);
- pause sending an agent's calls for up to an hour (for example while Monitoring is off for
  it);
- leave out an agent's content (transcripts, prompts, tool data), keeping timings;
- send only a share of calls (whole calls, never parts);
- wait up to an hour before sending again;
- print a short notice, such as when a newer SDK is available.

Evalgent can't make the SDK send more than your settings allow: your local settings always win
when they're stricter, so it can't turn content back on or record calls you've turned off. It
can't change where the SDK sends data, run code, or have the SDK print its own text. Anything
the SDK doesn't recognise, or that's out of bounds, is ignored. What it's asked is kept in
memory only, for at most an hour.

## Compatibility

From 1.0, Evalgent accepts every SDK release from the last 12 months, and changes to what the
SDK sends and receives are additive only. An older SDK stops being accepted only for a security
or breaking reason, with notice first.

## License

Apache-2.0. See [LICENSE](LICENSE).
