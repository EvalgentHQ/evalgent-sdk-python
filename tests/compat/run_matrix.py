"""The SDK on each version of a framework (Pipecat and LiveKit Agents): one throwaway
environment at a time, built, used for the framework's generation-neutral call and deleted.

    python tests/compat/run_matrix.py [VERSION ...] [--framework pipecat|livekit]
        [--calls 3] [--min-free-gb 6]
    python tests/compat/run_matrix.py --list [--framework livekit]   # JSON, for CI

Each environment is a ``uv venv`` (Python 3.12) with the framework at that version
(``pipecat-ai[openai]==VERSION`` or ``livekit-agents==VERSION``) and this SDK installed from
this repository (as a client installs it, not editable); the SDK's own project and lock are never
touched. The calls are neutral_call.py (Pipecat) and neutral_livekit.py (LiveKit). Versions
default to the framework's list, one per generation of its API: the oldest is the extra's floor
(a test checks it). Before building each environment the disk must have ``--min-free-gb`` free
(GiB, as ``df -h`` shows it); the versions that don't fit are listed as left to CI. One line
per version; exits 1 when any fails, 2 when some were left to CI.

CI runs one job per framework and version, in parallel: a job prints the lists, and a matrix
job per version runs ``run_matrix.py --framework <framework> <version>``, e.g. in GitHub
Actions::

    versions: ${{ steps.list.outputs.versions }}   # echo "versions=$(python run_matrix.py --list)"
    matrix: { pipecat: ${{ fromJSON(needs.list.outputs.versions) }} }
    run: python tests/compat/run_matrix.py ${{ matrix.pipecat }}
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Final

# One version per generation. Supported in full from 0.0.68 (tracing, the
# recording, the setup, the details); 0.0.55 to 0.0.67 in part (no tracing in Pipecat there).
PIPECAT: Final = (
    "0.0.55",  # PipelineTask with no events or tracing; observers called with five arguments
    "0.0.67",  # services split out of ai_services; FramePushed; still no tracing
    "0.0.71",  # tracing, conversation_id, additional_span_attributes; on_pipeline_ended
    "0.0.85",  # the universal LLMContext; run(params); Pipeline.processors public
    "0.0.103",  # on_pipeline_finished; services' settings in model_name and _settings dicts
    "0.0.108",  # services' settings as objects (_settings), system_instruction
    "1.0.0",  # 1.x: OpenAILLMContext gone; PipelineTask
    "1.4.0",  # PipelineWorker, WorkerRunner; no auto_start_recording yet
    "1.12.0",  # settings public, recorder events
    "1.19.0",  # the dev group's pin: services' clients closed at cleanup
)
# One version per generation. Supported in full from 1.2.3.
LIVEKIT: Final = (
    "1.2.3",  # tracing (set_tracer_provider with metadata), RecorderIO without its start time,
    # tools as Protocols, start() runs _update_activity, get_job_context without `required`
    "1.3.11",  # Toolset and tool classes; recording_started_at; OpenTelemetry ~=1.39.0
    "1.5.3",  # get_job_context(required=)
    "1.6.10",  # OpenTelemetry >=1.39,<1.45
    "1.7.1",  # start() runs _update_activity_task; lk.pii.* attributes
    "1.8.0",  # the room on every span (LiveKit's own stamp), gen_ai.* attributes
    "1.8.5",  # gen_ai.conversation.id on every span
    "1.8.6",
    "1.8.8",  # OpenTelemetry 1.45
    "1.9.7",  # the dev group's pin: JobContext._init_recording, livekit-api 2 (async auth)
)
FRAMEWORKS: Final = {
    "pipecat": (PIPECAT, "pipecat-ai[openai]=={}", "neutral_call.py"),
    "livekit": (LIVEKIT, "livekit-agents=={}", "neutral_livekit.py"),
}
PYTHON: Final = "3.12"
HERE: Final = Path(__file__).resolve().parent
SDK: Final = HERE.parents[1]  # the repository's root
GIB: Final = 1024**3


def free_gib(path: Path) -> float:
    return shutil.disk_usage(path).free / GIB


def _quiet(command: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)  # noqa: S603 - uv, with this script's own arguments


def one(framework: str, version: str, root: Path, calls: int, show: bool) -> bool:
    """Build the environment for ``version``, run the neutral call in it, delete it."""
    _, requirement, script = FRAMEWORKS[framework]
    place = Path(tempfile.mkdtemp(prefix=f"evalgent-{framework}-{version}-", dir=root))
    try:
        venv = place / "venv"
        python = venv / "bin" / "python"
        made = _quiet(["uv", "venv", "--quiet", "--python", PYTHON, str(venv)], 300)
        if made.returncode != 0:
            print(f"{version}: the environment wasn't made: {made.stderr.strip()[-400:]}")
            return False
        wanted = [requirement.format(version), str(SDK)]
        install = ["uv", "pip", "install", "--quiet", "--python", str(python), *wanted]
        installed = _quiet(install, 900)
        if installed.returncode != 0:
            print(f"{version}: not installed: {installed.stderr.strip()[-400:]}")
            return False
        ran = subprocess.run(  # noqa: S603 - the environment's own interpreter, our script
            [str(python), str(HERE / script), str(calls)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
            cwd=place,
        )
        lines = ran.stdout.strip().splitlines()
        try:
            summary = json.loads(lines[-1])
        except (IndexError, ValueError):
            print(f"{version}: the call didn't finish: {ran.stderr.strip()[-1500:]}")
            return False
        ok = ran.returncode == 0 and not summary["problems"]
        print(f"{version}: {'ok' if ok else 'FAILED'} {json.dumps(summary['problems'])}")
        if show or not ok:
            print(f"  sent: {json.dumps(summary['sent'])}")
        return ok
    finally:
        shutil.rmtree(place, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("versions", nargs="*")
    parser.add_argument("--framework", choices=sorted(FRAMEWORKS), default="pipecat")
    parser.add_argument("--calls", type=int, default=3)
    parser.add_argument("--min-free-gb", type=float, default=6.0)
    parser.add_argument("--root", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--show-sent", action="store_true", help="each version's captured sends")
    parser.add_argument("--list", action="store_true", help="print the versions as JSON (CI)")
    args = parser.parse_args(argv)
    known = FRAMEWORKS[args.framework][0]
    if args.list:
        print(json.dumps(list(known)))
        return 0
    failed: list[str] = []
    left: list[str] = []
    for version in args.versions or list(known):
        free = free_gib(args.root)
        if free < args.min_free_gb:
            print(
                f"{version}: not run here ({free:.1f} GiB free, under {args.min_free_gb}): CI only"
            )
            left.append(version)
            continue
        if not one(args.framework, version, args.root, args.calls, args.show_sent):
            failed.append(version)
    print("all passed" if not failed else f"failed: {' '.join(failed)}")
    if left:
        print(f"left to CI: {' '.join(left)}")
    return 1 if failed else (2 if left else 0)


if __name__ == "__main__":
    sys.exit(main())
