# evalgent-sdk

Evalgent's SDK for voice agents. One line at start-up (and, for LiveKit, one per job), and every
call your agent takes reaches Evalgent: its traces, both sides of its audio, and the agent's
setup. Pipecat and LiveKit Agents.

**In beta.**

## Install

```bash
pip install "evalgent-sdk[pipecat]"   # Pipecat
pip install "evalgent-sdk[livekit]"   # LiveKit Agents
```

Pin a release with `==` (for example `evalgent-sdk[pipecat]==0.1.0b4`; while in beta, pip needs
the exact version or `--pre`). [CHANGELOG.md](CHANGELOG.md) lists the releases.

Python 3.11 or newer; OpenTelemetry 1.39 or newer; and one of:

- **Pipecat 0.0.68 and newer**, fully supported: traces, both sides of the audio, the setup and
  each call's details.
- **Pipecat 0.0.55 to 0.0.67**, in part: each call's details, both sides of the audio and the
  setup, but no traces (Pipecat has no tracing before 0.0.68), and the SDK names each call
  itself (those Pipecats take no `conversation_id`). Before 0.0.66 Pipecat's speech-to-text
  services don't pass the caller's audio on unless you give them `audio_passthrough=True`;
  without it the caller's side of the recording is silent.
- **LiveKit Agents 1.2.3 and newer**, fully supported: traces, both sides of the audio, the
  setup and each call's details. Before 1.8.0 LiveKit doesn't name its spans' call; the SDK
  stamps each with the room's ID.

The SDK finds what your Pipecat or LiveKit has, and for Pipecat logs what it chose, once.
`tests/compat/run_matrix.py` runs one call on each generation of Pipecat's API (0.0.55, 0.0.67,
0.0.71, 0.0.85, 0.0.103, 0.0.108, 1.0, 1.4 and 1.12) and of LiveKit Agents' (1.2.3, 1.3.11,
1.5.3, 1.6.10, 1.7.1, 1.8.0, 1.8.5, 1.8.6 and 1.8.8), one environment at a time.

The one setting the SDK needs is your ingest key:

```bash
export EVALGENT_OBS_API_KEY="evg_us_ing_…"
```

Add each agent in Evalgent with its ID, your own ID for it, and each call sends that ID (see
[The agent's ID](#the-agents-id)).

## The agent's ID

You add your agents in Evalgent, each with **your own ID** for it, such as its ID in your
database. Evalgent keeps a call only when it carries the ID of an agent you've added. Each call's
agent ID is the first of:

1. **The ID given for the call**, for a service that runs many agents:

   ```python
   # Pipecat: around building each call's worker
   with evalgent_sdk.agent(agent_id):
       worker = PipelineWorker(pipeline, ...)

   # LiveKit: on the line you already have (or evalgent_sdk.agent(...) around it)
   evalgent_livekit.observe(ctx, session, agent_id=agent_id)
   ```

2. **The service's ID**, `EVALGENT_AGENT_ID` (or `init(agent_id=...)`), for a service that runs
   one agent.
3. **LiveKit's agent name**, the one the job was dispatched to, when it has one.
4. **Your service's or program's name** (`OTEL_SERVICE_NAME`, else `booking_agent.py` is
   `booking-agent`). Evalgent keeps these calls only for an agent added with that ID, and the
   SDK says so once in your logs.

An ID is up to 128 letters, digits, `.`, `_` and `-`, starting with a letter or digit, used as
given; `AG-1029` and `ag-1029` are the same agent. A malformed one is as if none was given.

## Pipecat: the one line

```python
import evalgent_sdk

evalgent_sdk.init()  # once at start-up, before the Pipecat pipeline worker is built
```

Call it before any `PipelineWorker` (`PipelineTask` before Pipecat 1.3) is built. Give each
worker your call's ID as its `conversation_id` (Evalgent names the call by it; without one, or
before Pipecat 0.0.68, the SDK makes one). A worker is observed when its pipeline has an input and an output transport (a
call); Pipecat's own LLM workers are left alone.

## LiveKit: one line per job too

```python
import evalgent_sdk
from evalgent_sdk import livekit as evalgent_livekit

evalgent_sdk.init()  # once at start-up


async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(...)
    evalgent_livekit.observe(ctx, session)  # before session.start()
    await session.start(agent=MyAgent(), room=ctx.room)
```

LiveKit names each call by its room: the room's SID is the call's ID in Evalgent.

The call's end (its details, setup and recording) starts when the session closes and takes at
most about 8 s; the process then sends its last spans (`job_entrypoint`, `job_shutdown`) as it
exits, within about 5 s more. LiveKit kills a job's process `shutdown_process_timeout` after it
starts shutting down (10 s by default), which can cut those last spans off: raise it to 20 s.

```python
cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, shutdown_process_timeout=20))
```

## Check your setup

Run this in the agent's environment, with its settings:

```bash
python -m evalgent_sdk verify          # add --json for a machine-readable result
```

It checks, each with a pass or a fail and what to fix: the SDK's switches (a fail when it is
switched off with `EVALGENT_ENABLED=false`, or a switch has a value `init()` refuses), the key
(an ingest key; only its kind and region are printed, `evg_us_ing_…`), the ingest address
(https), that Evalgent answers and takes the key, the agent's ID (set, and added in Evalgent;
the program's name alone fails), and your Pipecat or LiveKit Agents version. It exits 0 only
when every check passes. `--agent-id ID` checks another agent's ID; in code,
`evalgent_sdk.verify()` returns the same result.

It makes one request, only when the switches, key, address and agent ID pass: the start-up
signal `init()` sends (`POST /v1/agents/{agent_id}/started`, no call, audio or setup), tried
once with short timeouts. Evalgent records it as that agent's start, as it does `init()`'s.

## Settings

Each from `init()`'s argument, else the environment. Only the key is needed:

| Argument | Environment variable | |
|---|---|---|
| `api_key` | `EVALGENT_OBS_API_KEY` | **required:** your organization's ingest key (`evg_…_ing_…`); a management key is refused |

Optional:

| Argument | Environment variable | |
|---|---|---|
| `agent_id` | `EVALGENT_AGENT_ID` | the service's agent ID, for a service that runs one agent: your own ID for the agent you added in Evalgent; a call's own (`evalgent_sdk.agent(...)`) wins over it. See [The agent's ID](#the-agents-id) |
| `agent_name` | `EVALGENT_AGENT_NAME` | a readable name for this agent, shown in Evalgent beside its ID (up to 100 characters); sent only when the process starts. Not the agent ID: a malformed one is left out, and the SDK runs as before |
| `build` | `EVALGENT_BUILD`, else `SERVICE_VERSION` | your release or commit, up to 64 characters |
| `environment` | `EVALGENT_ENVIRONMENT`, else Pipecat's `ENVIRONMENT` | a name starting with `prod`, `prd` or `live` is production, any other staging; production when none is set |
| `record` | | `True` (default), `False`, or a function of the call's ID |
| `announce` | | `True` (default) or `False` |
| `prompt_template` | | the prompt to announce, for a prompt you fill in per call (see below) |
| `end_wait_s` | `EVALGENT_END_WAIT_S` | how long a call's end waits for its sends, default 5 s; then they carry on in the background |

The SDK sends to your region's Evalgent, which your key names (`evg_us_…`).

**Advanced:** to send elsewhere (a local run, a self-hosted Evalgent), give the address as
`ingest_url=` or `EVALGENT_INGEST_URL`; it wins over the region's. It must be https (http only
for `localhost`, `127.0.0.1`, `[::1]` or `*.localhost`), and it is needed for a region the SDK
doesn't know yet.

A missing or malformed setting logs an error and leaves your agent as it was. Nothing the SDK
does raises into your agent: if Evalgent can't be reached, calls go on and the SDK logs it.
Before the process exits, what is still on its way is sent (`evalgent_sdk.flush()` waits for it
yourself).

## What it sends

- **Start-up:** once, when `init()` runs: which SDK runs where (Pipecat or LiveKit and its
  version, the SDK's version, Python's, the environment and build), where the agent's ID came
  from (given, `OTEL_SERVICE_NAME` or the program's name) and its readable name if you gave one,
  so Evalgent can show your agent as started before its first call. Nothing your agent says or
  is told. Sent in the
  background, tried again for a few minutes if Evalgent can't be reached, then dropped.
- **Traces:** the framework's own spans, each named with the agent, the build and the
  environment. Your other spans go nowhere new.
  - *Pipecat:* the SDK turns tracing on in every call's worker (unless you built that worker
    with `enable_tracing=False`, or passed `trace=False`: see
    [Privacy and consent](#privacy-and-consent)). If you hadn't turned it on for
    that worker (`enable_tracing=True`), its spans go only to Evalgent: your exporters see what
    they saw before. If you had, they go to your tracer provider as always, and to Evalgent
    too. Each worker is decided by its own arguments.
  - *LiveKit:* Evalgent's exporter joins the tracer provider you gave LiveKit (or the global
    one); with neither, LiveKit gets the SDK's own.
  - Where Evalgent joins your provider, your exporters see the framework's spans with
    Evalgent's names on them too (`evalgent.agent_id`, `evalgent.agent_version`,
    `deployment.environment.name`, and for LiveKit the room as `room_id`).
  - A provider that isn't OpenTelemetry's SDK class keeps all its spans: Evalgent joins the
    SDK provider inside one that wraps it (as Logfire's does); otherwise it leaves yours alone,
    gets no traces from the process (but the phone line's), and says so once.
  - The SDK joins OpenTelemetry at the first call, so tracing you set up after `init()` stays
    yours. A provider that samples spans keeps the unsampled calls' traces from Evalgent too
    (the SDK warns).
- **The setup:** the system prompt as written, the tools, and each service's vendor, model,
  voice and language. Evalgent turns a new setup into the agent's next version.
- **Each call's details at its end:** its ID, the agent, the build, the environment, its start
  and end, which setup it ran, and how the call ended when that is known (`end_reason`:
  `caller_hung_up`, `agent_hung_up` or `error`; on LiveKit also `transferred`, and for an
  outgoing call `rejected` or `no_answer`; left out when nothing is known, never guessed).
- **The phone line:** one span per call (`evalgent.phone_line`, to Evalgent only, never to your
  exporters), from the caller's line connecting to the call's end, with each keypad press as
  a time only (never the digit) and, on LiveKit, a SIP transfer. It is read from the
  framework's own events: the transport's caller connected and disconnected events and the
  `EndFrame`, `EndTaskFrame` and fatal `ErrorFrame` frames (Pipecat), the room's participants
  and their disconnect reasons, DTMF events, SIP transfers and your code closing the session
  (LiveKit). A cancel with no caller leaving says nobody.
  Pipecat 0.0.55 to 0.0.67 has no tracing: those calls' details still say how the call ended,
  but Evalgent shows no phone-line events for them.
- **Its recording:** both sides in stereo (the caller left, the agent right), written to a
  temporary file as the call goes, uploaded when it ends, then deleted (files a killed process
  left behind are removed a day later, at the next start). Pipecat's is a 16-bit WAV;
  LiveKit's is sent as LiveKit's recorder makes it, Ogg/Opus.

## A prompt with a caller's details

Each call's details say which setup it ran (a fingerprint, not the setup). Evalgent counts the
calls: once **3 calls** have run the same setup, its reply to a call's details asks for it, and
only then does the SDK send that setup. A prompt you fill in per call (a caller's name, their
account) doesn't repeat, so it isn't asked for and isn't sent; but a filled-in prompt that
happens to be the same in 3 calls (three calls from the same caller, say) is sent. If your
prompt is dynamic, pass the prompt as written, before it is filled in:

```python
evalgent_sdk.init(prompt_template="You help {caller_name} reschedule a visit.")
```

That template is then the prompt announced, at once, at the first call. Evalgent fills in each
call's version once its setup is announced.

## Privacy

Evalgent applies your organization's privacy mode to everything it receives (masking, or
metrics only); the SDK sends and the server decides. The setup is your agent's configuration,
not a caller's words; your organization can switch off reading it in Evalgent, or pass
`announce=False` to keep it in your process. The SDK logs no content and never logs the key.

## Recording consent

`record=False` records nothing. To decide per call, pass a function: it gets the call's ID when
the call ends, and the recording is uploaded only if it returns true. It may be async (it then
has 5 s to answer); one that fails or doesn't answer in time counts as no. The file is deleted
either way.

```python
consented: set[str] = set()  # filled in by your agent when the caller agrees
evalgent_sdk.init(record=lambda call_id: call_id in consented)
```

## Privacy and consent

**What is sent by default.** With no switches set, the SDK sends: the start-up signal; the
framework's spans, **including content**: transcripts of both sides, the LLM's input messages
and output, the system prompt, tool definitions, arguments and results (LiveKit's `lk.pii.*`
attributes, the GenAI `gen_ai.*` content attributes, Pipecat's `transcript`, `input`, `output`,
`text`, `tool.arguments`, `tool.result`, …); the agent's setup (its prompt and tools) once
Evalgent asks for it; each call's details; and the **stereo recording of both sides of every
call**. Everything goes to your region's Evalgent over https, and only there.

Each switch below is an `init()` argument, else an environment variable (`true`/`false`,
`1`/`0`, `yes`/`no` or `on`/`off`; any other value is refused and the SDK stays off).

| Argument | Environment variable | Default | |
|---|---|---|---|
| `enabled` | `EVALGENT_ENABLED` | `True` | `False` is a kill switch: `init()` returns `False` and logs one line; nothing is patched, no thread starts, nothing is sent; `livekit.observe()` then does nothing |
| `capture_content` | `EVALGENT_CAPTURE_CONTENT`, else `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` | `True` | `False` strips content from the spans Evalgent gets (see below) |
| `redact` | | none | a function `(attribute name, value) -> value or None`, see below |
| `trace` | `EVALGENT_TRACE` | `True` | `False` sends no spans at all (not even the phone line); calls' details and recordings still go |
| `record` | | `True` | `False` records nothing; or a function of the call's ID (see [Recording consent](#recording-consent)) |
| `defer_upload` | `EVALGENT_DEFER_UPLOAD` | `False` | `True` uploads a call's recording only after `upload_recording(call)` |
| `defer_timeout_s` | `EVALGENT_DEFER_TIMEOUT_S` | `30` | how long after a call ends a deferred recording waits for consent (0 to 3600 s) |
| `announce` | | `True` | `False` keeps the setup (prompt, tools) in your process |

```python
import evalgent_sdk

evalgent_sdk.init(enabled=False)  # or EVALGENT_ENABLED=false: off, a no-op
evalgent_sdk.init(capture_content=False)  # or EVALGENT_CAPTURE_CONTENT=false
```

**`capture_content=False`** removes, from Evalgent's copy of each span and its events,
transcripts, LLM messages and outputs, system prompts and instructions, tool definitions,
arguments and results, LiveKit's `lk.pii.*` attributes (which include the room name, the
participant's identity and SIP phone number) and the GenAI content attributes
(`gen_ai.system_instructions`, `gen_ai.input.messages`, `gen_ai.output.messages`,
`gen_ai.tool.call.arguments`, `gen_ai.tool.call.result`, `gen_ai.prompt.*`, …). It keeps span
names, timings, token counts, model and vendor ids, turn numbers, latencies and errors. It is
applied in Evalgent's exporter only: exporters of your own on the same provider still get every
attribute. It doesn't stop the setup announcement (pass `announce=False` too) or the recording
(pass `record=False` or use consent below). The setting
`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=false` is honoured when
`EVALGENT_CAPTURE_CONTENT` isn't set.

**`redact`** is called with each attribute's name and value on every span Evalgent gets (and
each event's attributes), after `capture_content` has removed what it removes, and on the setup
the SDK announces (names `setup.prompt`, `setup.tool.description`, `setup.tool.parameters`).
Return the value to send, or `None` to drop it. The SDK's own attributes (`evalgent.*`) are not
given to it. A hook that raises, or returns something that isn't a str, bool, int, float or a
list of one of them, drops that attribute and logs one warning (never the exception's text); it
never reaches your agent. It runs on the SDK's export thread, not your agent's loop.

```python
import re

CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def redact(name: str, value: object) -> object | None:
    if name == "lk.pii.sip.phoneNumber":
        return None  # drop it
    if isinstance(value, str):
        return CARD.sub("[card]", value)  # mask card numbers everywhere
    return value


evalgent_sdk.init(redact=redact)
```

**Tracing.** On Pipecat, the SDK turns tracing (and turn tracking) on for each call's worker,
except where you built the worker with `enable_tracing=False` (that worker then has no Pipecat
spans; the SDK logs it once per worker) or `enable_turn_tracking=False` (kept as given). With
`trace=False`, a worker's tracing arguments are left exactly as you gave them. If a tracer
provider is already set (globally, or given to LiveKit), the SDK adds its exporter to that
provider; it never replaces it.

**Consent before upload.** With `defer_upload=True`, a call is recorded as usual but its
recording is uploaded only once you call `evalgent_sdk.upload_recording(call)`, during the call
or within `defer_timeout_s` after it ends; otherwise it is deleted unsent. Without
`defer_upload`, recordings are uploaded unless you say otherwise:

- `evalgent_sdk.upload_recording(call)`: consent given.
- `evalgent_sdk.discard_recording(call)`: delete it unsent at the call's end, whatever
  `record` says. Final: a later `upload_recording` is refused.
- `evalgent_sdk.abort_recording(call)`: stop recording now; what was recorded is deleted at
  once and nothing more is written. The call goes on, still observed. Final.

`call` is the call's ID (Pipecat: the worker's `conversation_id`, or the one the SDK made;
LiveKit: the room's SID, `ctx.job.room.sid`) or its handle (the Pipecat `PipelineWorker`, or
the LiveKit `AgentSession` you passed to `observe`). Each returns `False` when the call can't
be named, or for an upload after a discard; none raises. A `record` function, when given, must
also say yes.

```python
evalgent_sdk.init(defer_upload=True)


# in a tool your agent calls when the caller answers the consent question
async def recording_consent(params, agreed: bool) -> None:
    if agreed:
        evalgent_sdk.upload_recording(worker)
    else:
        evalgent_sdk.abort_recording(worker)
```

On LiveKit, a job's process is stopped a few seconds after it shuts down, so decide during the
call: a deferred recording still waiting then is lost, never uploaded.

**Two-party consent.** Several US states (California, Florida, Illinois, Pennsylvania,
Washington and others) and many countries require every party's consent to record a call. The
SDK records both sides by default. Where that applies, tell the caller and get their consent
before you upload (`defer_upload=True` with `upload_recording`, or `record=` a function), or
turn recording off. You are responsible for the consent your recordings need.

## License

Apache License 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE).
