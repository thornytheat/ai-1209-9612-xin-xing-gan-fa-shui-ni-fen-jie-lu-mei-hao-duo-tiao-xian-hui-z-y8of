"""Command-line interface for calciner_coal_scale."""

import argparse
import json
import os
import sys
from typing import Sequence

from .coordinator import CalcinerCoordinator
from .http_api import create_http_server


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser supporting demo, bench, fault-replay, and serve commands."""
    parser = argparse.ArgumentParser(
        prog="calciner-coal-scale",
        description="Multi-line cement calciner coal consumption aggregation and regression CLI",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("CALCINER_DB_PATH", ":memory:"),
        help="SQLite ledger database path (defaults to :memory:)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end multi-kiln ingestion, retraction, and rollback demo")

    bench_p = sub.add_parser("bench", help="Run O(N) latency and peak memory probe")
    bench_p.add_argument("--items", type=int, default=400, help="Target number of sample items")

    sub.add_parser("fault-replay", help="Replay numerical, masking, lock, and rollback fault cases")
    sub.add_parser(
        "guard-replay",
        help="Replay extreme coal spikes, corroborated inferior-coal transitions, empty-bucket bursts, split parity, and ledger reconciliation",
    )
    sub.add_parser("guard", help="Alias for guard-replay extreme coal guard adjudication replay")

    serve_p = sub.add_parser("serve", help="Start standard-library ThreadingHTTPServer")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    coordinator = CalcinerCoordinator(db_path=args.db)

    try:
        if args.command == "demo":
            payload = coordinator.run_demo()
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        if args.command == "bench":
            report = coordinator.run_benchmark(items=args.items)
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
            return 0 if report.extreme_scale_finite else 1

        if args.command == "fault-replay":
            suite = coordinator.run_fault_replay()
            print(json.dumps(suite.to_dict(), ensure_ascii=False, indent=2))
            return 0 if suite.all_passed else 1

        if args.command in ("guard-replay", "guard"):
            report = coordinator.run_guard_replay()
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report.get("passed") else 1

        if args.command == "serve":
            server = create_http_server(args.host, args.port, coordinator)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0
    finally:
        coordinator.close()

    return 1


if __name__ == "__main__":
    sys.exit(main())
