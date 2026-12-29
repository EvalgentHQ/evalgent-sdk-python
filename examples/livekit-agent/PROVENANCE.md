# Provenance: examples/livekit-agent

`lkfakes/` is copied verbatim from LiveKit Agents' own tests (Apache License 2.0), tag
`livekit-agents@1.8.6` (commit `294de277c49ffa879ff7194a08f87c1a96a87a99`), `tests/`. They stand in
for VAD, STT, LLM, TTS and audio so the example runs offline. Not changed.

| Copy | Source | sha256 |
|---|---|---|
| `lkfakes/fake_io.py` | `tests/fake_io.py` | `3206e30b208f00b0367df5ae2b19bb6dda71f97a473c97a1d61a9c90a536ed78` |
| `lkfakes/fake_llm.py` | `tests/fake_llm.py` | `c477216a85c428205aa0c1fd572d2ac75f671ced1cc0c55f1a2d622c284bdc33` |
| `lkfakes/fake_session.py` | `tests/fake_session.py` | `b557854324f0639742a6777a10ed820a056772394289090b444c86a3e2e55fe9` |
| `lkfakes/fake_stt.py` | `tests/fake_stt.py` | `8f36930a8b3bbaced3b4e50d56a94c022e73518c8638c3398a796a9b42eee8df` |
| `lkfakes/fake_tts.py` | `tests/fake_tts.py` | `44a1823eb72466a5da47a63615cdb2ce736c53be4e38e25ce8e0807615379a07` |
| `lkfakes/fake_vad.py` | `tests/fake_vad.py` | `54a5428c5c4404397ef3bd52cd10f5892a49f4ed2314f980cb931b3b06212837` |

`lkfakes/v1_2/` and `lkfakes/v1_3/` hold the same fakes from older releases, for the SDK's
matrix on LiveKit Agents 1.2.3 to 1.4.x (`tests/compat/neutral_livekit.py` uses the
newest set that imports: 1.8.6's from 1.5, 1.3.11's on 1.3 and 1.4, 1.2.3's on 1.2).

`lkfakes/v1_2/`: tag `livekit-agents@1.2.3` (commit
`4a8aac291d60b85e50114ebee30f7c5bee6b87ac`), `tests/`, copied verbatim. That release has no
`fake_session.py`: `lkfakes/v1_2/session.py` holds its `create_session` and `FakeActions`
helpers, copied unchanged from `tests/test_agent_session.py` (lines 501-540 and 589-669) under
imports of its own; the test file's tests are left out.

| Copy | Source | sha256 |
|---|---|---|
| `lkfakes/v1_2/fake_io.py` | `tests/fake_io.py` | `68954787fbb8bf09c6ead560e0bba45b2a569cf824674f5d593bad9e51af9788` |
| `lkfakes/v1_2/fake_llm.py` | `tests/fake_llm.py` | `ae7e031c5dda99040ff1d0be758cc95797a773fff45628e661a7a9b5a22cdf01` |
| `lkfakes/v1_2/fake_stt.py` | `tests/fake_stt.py` | `ef657427b02cbd92114b0cdda9ebb76b59f2637eba6a8059f44204656afd3fc0` |
| `lkfakes/v1_2/fake_tts.py` | `tests/fake_tts.py` | `4a1d7e9a2d213a503f35e9757665ad016a6176e45e007690aa80ef5da0173e60` |
| `lkfakes/v1_2/fake_vad.py` | `tests/fake_vad.py` | `368ad16607127334c4983c31aa25899c13f1ba34d3663a0d8002aed010faff3b` |
| `lkfakes/v1_2/session.py` | `tests/test_agent_session.py` (excerpt) | `eac2e16621f1f80f25510fe16cc0791ceaa67d6335cbf32449ef048749ac8e26` (the whole source file) |

`lkfakes/v1_3/`: tag `livekit-agents@1.3.11` (commit `f824b5d70312ae7863d0be9cc64fc67f4c5276f4`),
`tests/`, copied verbatim.

| Copy | Source | sha256 |
|---|---|---|
| `lkfakes/v1_3/fake_io.py` | `tests/fake_io.py` | `9e29bc0cf389b670726254b4151a31e49674e7674e08ff880304941d9470dae3` |
| `lkfakes/v1_3/fake_llm.py` | `tests/fake_llm.py` | `b4105444b30f68de32663b7be00800ddfe2a9215b54ca52ef7127599a4c4f7e7` |
| `lkfakes/v1_3/fake_session.py` | `tests/fake_session.py` | `e9bae21b748b57c6698e42b13062e76deaa7eff94007948ce0ac5a95bd64dd01` |
| `lkfakes/v1_3/fake_stt.py` | `tests/fake_stt.py` | `ef657427b02cbd92114b0cdda9ebb76b59f2637eba6a8059f44204656afd3fc0` |
| `lkfakes/v1_3/fake_tts.py` | `tests/fake_tts.py` | `4a1d7e9a2d213a503f35e9757665ad016a6176e45e007690aa80ef5da0173e60` |
| `lkfakes/v1_3/fake_vad.py` | `tests/fake_vad.py` | `aad1690fe3f679ea47c9c877be450ef1fe2bf13d0c6acb48b93d4309326e6faf` |
