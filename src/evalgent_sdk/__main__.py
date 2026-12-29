"""``python -m evalgent_sdk verify [--json] [--agent-id ID]``: check this setup (see
:mod:`evalgent_sdk._verify`). Exits 0 only when every check passes."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from evalgent_sdk._verify import verify


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evalgent_sdk")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "verify",
        help="check the key, the ingest address, the connection, the agent ID and the framework",
    )
    check.add_argument("--json", action="store_true", help="print the result as JSON")
    check.add_argument("--agent-id", help="the agent ID to check (else EVALGENT_AGENT_ID)")
    args = parser.parse_args(argv)
    result = verify(agent_id=args.agent_id)
    print(result.to_json() if args.json else result.report())
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
