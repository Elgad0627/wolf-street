"""Capture Bybit public L2/tape data without creating any trading decision.

Examples:
    python scripts/record_orderflow.py
    python scripts/record_orderflow.py --duration-sec 900 --root market_capture
"""
from __future__ import annotations

import argparse
import hashlib
import json
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.orderbook_ws import BybitOrderflowStream
from utils.orderflow_archive import RawMarketRecorder


def _symbols(value: str) -> list[str]:
    symbols = [symbol.strip().upper() for symbol in value.split(",") if symbol.strip()]
    if not symbols:
        raise argparse.ArgumentTypeError("at least one symbol is required")
    return [symbol if "/" in symbol else f"{symbol.replace('USDT', '')}/USDT" for symbol in symbols]


def _stream_health(stream: BybitOrderflowStream, symbols: list[str]) -> dict:
    return {
        "stream": stream.health(),
        "symbols": {symbol: stream.staleness(symbol) for symbol in symbols},
    }


def _sealed_protocol(path: Path, seal_path: Path) -> dict:
    """Verify a Git protocol locally or its detached seal on a deploy target."""
    path = path.resolve()
    try:
        relative = path.relative_to(ROOT).as_posix()
    except ValueError as exc:
        raise RuntimeError("research protocol must be inside the repository") from exc
    if not path.is_file():
        raise RuntimeError(f"research protocol does not exist: {path}")
    current = path.read_bytes()
    try:
        committed_result = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"HEAD:{relative}"],
            capture_output=True,
            timeout=5,
        )
        if committed_result.returncode == 0:
            committed = committed_result.stdout
            commit = subprocess.run(
                ["git", "-C", str(ROOT), "log", "-1", "--format=%H", "HEAD", "--", relative],
                text=True,
                capture_output=True,
                check=True,
                timeout=5,
            ).stdout.strip()
            if commit and committed == current:
                return {
                    "path": relative,
                    "git_commit": commit,
                    "sha256": hashlib.sha256(current).hexdigest(),
                    "verification": "git_head",
                }
    except (OSError, subprocess.SubprocessError):
        # Deployment targets intentionally need not contain the full Git worktree.
        pass

    if not seal_path.is_file():
        raise RuntimeError(
            "research protocol is not sealed at HEAD and no detached protocol seal is available"
        )
    try:
        seal = json.loads(seal_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read detached protocol seal: {exc}") from exc
    actual_hash = hashlib.sha256(current).hexdigest()
    if (seal.get("schema_version") != "research-protocol-seal/v1"
            or seal.get("protocol_sha256") != actual_hash
            or not seal.get("source_git_commit")):
        raise RuntimeError("detached protocol seal does not match the research protocol")
    return {
        "path": relative,
        "git_commit": seal["source_git_commit"],
        "sha256": actual_hash,
        "verification": "detached_seal",
        "seal_path": str(seal_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Immutable Bybit public order-flow recorder")
    parser.add_argument("--symbols", type=_symbols, default=_symbols("BTC/USDT,ETH/USDT"))
    parser.add_argument("--root", type=Path, default=ROOT / "market_capture")
    parser.add_argument("--duration-sec", type=float, default=0.0,
                        help="0 records until Ctrl+C; otherwise stop after this many seconds")
    parser.add_argument("--status-interval-sec", type=float, default=30.0)
    parser.add_argument("--rotate-mib", type=int, default=512)
    parser.add_argument("--rotate-minutes", type=float, default=60.0,
                        help="finalize the current immutable raw segment at this interval")
    parser.add_argument("--protocol", type=Path, default=ROOT / "SCALPER_RESEARCH_PROTOCOL.md",
                        help="sealed Git-tracked protocol required before live market capture")
    parser.add_argument("--protocol-seal", type=Path,
                        default=ROOT / "SCALPER_RESEARCH_PROTOCOL.seal.json",
                        help="detached seal for a deployment directory without .git")
    args = parser.parse_args()
    if (args.duration_sec < 0 or args.status_interval_sec <= 0 or args.rotate_mib <= 0
            or args.rotate_minutes <= 0):
        parser.error("duration must be non-negative; status interval, rotate size, and rotate interval must be positive")

    try:
        protocol = _sealed_protocol(args.protocol, args.protocol_seal)
    except RuntimeError as exc:
        parser.error(str(exc))

    recorder = RawMarketRecorder(
        args.root,
        exchange="bybit",
        market="linear",
        symbols=args.symbols,
        research_protocol=protocol,
        rotate_bytes=args.rotate_mib * 1024 * 1024,
        rotate_seconds=args.rotate_minutes * 60,
    )
    stream = BybitOrderflowStream(
        args.symbols,
        raw_message_observer=recorder.record_raw_message,
        stream_event_observer=recorder.record_event,
    )
    recorder.start()
    stream.start()
    stop_requested = threading.Event()

    def request_stop(signum, _frame) -> None:
        print(f"Received signal {signum}; finalizing raw capture...", flush=True)
        stop_requested.set()

    # systemd sends SIGTERM on `systemctl stop`; handle it as a normal close so
    # finalized raw segments always have their manifest and checksums.
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    started = time.monotonic()
    next_status = started
    exit_code = 0
    print(json.dumps({"status": "recording", "capture_id": recorder.capture_id,
                      "symbols": args.symbols, "root": str(args.root)}, ensure_ascii=False), flush=True)
    try:
        while not stop_requested.is_set():
            now = time.monotonic()
            if args.duration_sec and now - started >= args.duration_sec:
                break
            health = recorder.health()
            if health["dropped_records"] or health["writer_errors"]:
                print(json.dumps({"status": "recorder_failed", "health": health}, ensure_ascii=False),
                      file=sys.stderr, flush=True)
                exit_code = 2
                break
            if now >= next_status:
                print(json.dumps({"status": "recording", "recorder": health,
                                  "market_data": _stream_health(stream, args.symbols)},
                                 ensure_ascii=False), flush=True)
                next_status = now + args.status_interval_sec
            time.sleep(min(0.5, args.status_interval_sec))
    except KeyboardInterrupt:
        print("Recorder interrupted; flushing finalized raw segment...", flush=True)
    finally:
        stream.stop()
        manifest = recorder.close(stream_health=_stream_health(stream, args.symbols))
        final_health = recorder.health()
        print(json.dumps({"status": "stopped", "manifest": str(manifest),
                          "recorder": final_health}, ensure_ascii=False), flush=True)
        if not final_health["complete"]:
            exit_code = max(exit_code, 2)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
