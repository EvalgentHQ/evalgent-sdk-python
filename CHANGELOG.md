# Changelog

Each release is on PyPI as `evalgent`; pin one with `evalgent==VERSION` (README).

## 1.0.0 (unreleased)

The first stable release.

- **Evalgent can adjust the SDK without a new release** (README, "How Evalgent adjusts the
  SDK"): its replies, and one request the SDK makes in the background at `init()`, can ask the
  SDK to send an agent's setup, pause sending an agent's calls (up to an hour), leave out an
  agent's content, send only a share of calls (whole calls), wait before sending again (up to
  an hour), or print a notice such as "A newer Evalgent SDK is available". It can only ask the
  SDK to send less than your settings allow, never more: your local settings win when they're
  stricter. Values the SDK doesn't recognise or that are out of bounds are ignored, nothing in
  a reply changes where the SDK sends data, and only replies from your ingest address over
  HTTPS are read. Your agent never waits for it; if Evalgent can't be reached, the SDK keeps
  its defaults.
- **An agent not yet added in Evalgent, or with Monitoring off, still has its setup sent**:
  Evalgent refuses such an agent's calls (403 `agent_not_onboarded` or `agent_monitoring_off`)
  but can ask for its setup (prompt, tools and services), so you can see it before you add the
  agent or switch it on. As for every setup, a prompt filled in with a caller's details isn't
  sent unless the same one repeats across calls. The refused calls are still dropped, and the
  send never holds up your agent.
- A call refused for its agent is logged with what it means (the agent isn't added yet, or
  Monitoring is off) instead of as a problem with the key.
- **Compatibility promise**: from 1.0, Evalgent accepts every SDK release from the last 12
  months, and changes to what the SDK sends and receives are additive only. The 0.1.0 betas
  aren't covered: upgrade to 1.0.
- Install with `pip install "evalgent[pipecat]>=1.0,<2"` (or `[livekit]`).

## 0.1.0b5 (2026-12-30)

- **SDK keys start with `ev_`**: the SDK takes only Evalgent SDK keys (`ev_` and 48 lowercase
  letters and digits; create one in Settings › API keys). Older `evg_…` keys are refused, by the
  SDK and by Evalgent: create an SDK key and upgrade to this release (earlier releases refuse
  `ev_` keys). Any other value says "EVALGENT_OBS_API_KEY isn't an Evalgent SDK key (they start
  with ev_)…".
- **The ingest address no longer comes from the key**: an SDK key names no region, so the SDK
  sends to `https://ingest.evalgent.com` unless `EVALGENT_INGEST_URL` (or `ingest_url=`) gives
  another.
- **A key of the wrong kind is reported from Evalgent's answer**: the key's text no longer says
  its kind, so a key Evalgent refuses (401, or 403 for a key that can't send calls) is logged
  with what it means and what to do (copy it again, or create an SDK key), and
  `python -m evalgent verify` says the same in its connection check.
- **Renamed to `evalgent`**: install with `pip install evalgent` (extras unchanged:
  `evalgent[pipecat]`, `evalgent[livekit]`) and `import evalgent` (`from evalgent import
  livekit`, `python -m evalgent verify`). The betas up to 0.1.0b4 were `evalgent-sdk` /
  `import evalgent_sdk`; replace both. The logger, the tracer's name and the user agent are now
  `evalgent` too.
- Tested with Pipecat 1.19 and LiveKit Agents 1.9.7 (the test suite's versions, and the newest
  in the compatibility matrix). Supported ranges are unchanged.
- **With OpenTelemetry 1.45.3 or newer, Evalgent's exporter again takes none of your
  `OTEL_EXPORTER_OTLP_*` settings**: that release adds `OTEL_EXPORTER_OTLP_HEADERS` to the
  headers the SDK gives and reads the client certificate onto the SDK's session, so your own
  collector's headers and mutual-TLS certificate could reach Evalgent. Both are now dropped.
- `certifi` 2026.10.18 or newer (security fix).

## 0.1.0b4 (2026-12-28)

- **Apache License 2.0** (LICENSE and NOTICE ship with the package).
- **Privacy switches** (README, Privacy and consent): `enabled=False` / `EVALGENT_ENABLED=false`
  turns the SDK off entirely; `capture_content=False` strips transcripts, LLM messages, prompts
  and tool arguments from the spans Evalgent gets; `redact=` a function to mask or drop any
  attribute; `trace=False` sends no spans; `defer_upload=True` with
  `evalgent.upload_recording(call)` uploads a recording only after consent (else deleted
  after `defer_timeout_s`), plus `discard_recording(call)` and `abort_recording(call)`. A
  Pipecat worker built with `enable_tracing=False` keeps it, and the SDK joins a tracer provider
  already set instead of replacing it.
- **Evalgent can say what your settings withheld**: each span Evalgent gets carries
  `evalgent.privacy.content_withheld` (`capture_content=False`), `evalgent.privacy.redacted` and
  `evalgent.privacy.redacted_keys` (the names, never the values, of the attributes `redact`
  dropped or changed) and `evalgent.privacy.recording="off_by_customer"` (`record=False`), so
  Observe shows "withheld (your SDK settings)" instead of "needs ...".
- **`python -m evalgent verify`** (README, Check your setup): checks the switches, the key,
  the ingest address, the connection, the agent's ID and the framework, each with a fix; also
  `evalgent.verify()` in code. Switched off, it says so and sends nothing.
- Recording upload links must be https; any other is refused.
- `requests` 2.32.4 or newer (security fixes).

## 0.1.0b3 (2026-12-27)

- **The SDK finds Evalgent's US region by itself**: its built-in address is now
  `https://ingest.evalgent.com`, so in production there's no address to set.
- **Each call can name its agent**: `with evalgent.agent(agent_id):` around
  building a Pipecat worker, or `observe(ctx, session, agent_id=...)` on LiveKit. One service can
  run many agents; every call's spans, details, recording, phone line and setup carry its own.
- Without one, a call's agent is the service's (`EVALGENT_AGENT_ID`), then LiveKit's dispatched
  agent name, then the service's or program's name, which the SDK now flags once in your logs.
- A setup is announced once per agent, not once per process.

## 0.1.0b2 (2026-10-23)

- **The key's setting is now `EVALGENT_OBS_API_KEY`** (was `EVALGENT_API_KEY`, the name
  Evalgent's testing API uses for its own keys; an agent using both had them clash).
  `EVALGENT_API_KEY` is no longer read. `init(api_key=...)` is unchanged.

## 0.1.0b1 (2026-10-23)

The first beta, for the testing phase.

- Pipecat 0.0.55 and newer (traces from 0.0.68) and LiveKit Agents 1.2.3 and newer.
- One line at start-up (`evalgent.init()`), and for LiveKit one per job
  (`evalgent_livekit.observe(ctx, session)`): each call's traces, both sides of its audio, the
  agent's setup, how the call ended and the phone line reach Evalgent.
- Settings from the environment: `EVALGENT_API_KEY` (the one needed), `EVALGENT_AGENT_ID`,
  `EVALGENT_AGENT_NAME`, `EVALGENT_BUILD`, `EVALGENT_ENVIRONMENT`, `EVALGENT_INGEST_URL` and
  `EVALGENT_END_WAIT_S` (README, Settings).
