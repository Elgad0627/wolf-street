"""Immutable archive and deterministic normalization for public order-flow data.

The recorder is deliberately separate from trading.  It captures every
WebSocket frame before parsing, along with local arrival time and stream health
events.  Closed raw segments are never reopened.  Research-friendly Parquet
tables are a *derived* cache and always carry provenance back to their raw
segments and generator revision.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import queue
import subprocess
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator


RAW_SCHEMA_VERSION = "orderflow-raw/v1"
NORMALIZED_SCHEMA_VERSION = "orderflow-normalized/v1"
_STOP = object()


def _utc_iso(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1_000_000_000, tz=timezone.utc).isoformat(
        timespec="milliseconds"
    ).replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1_048_576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_output(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            text=True,
            capture_output=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = result.stdout.strip()
    return value or None


def generator_provenance() -> dict:
    """Identify the exact generator, including an uncommitted source edit."""
    root = Path(__file__).resolve().parents[1]
    source = Path(__file__).resolve()
    status = _git_output(root, "status", "--porcelain")
    return {
        "git_commit": _git_output(root, "rev-parse", "HEAD"),
        "git_dirty": bool(status),
        "generator_source": str(source.relative_to(root)).replace("\\", "/"),
        "generator_source_sha256": _sha256_file(source),
    }


@dataclass(frozen=True)
class RawSourceRecord:
    path: Path
    line_number: int
    record: dict


class RawMarketRecorder:
    """Asynchronous, append-only writer for exact inbound WebSocket frames.

    A closed ``.jsonl.gz`` segment has a manifest checksum and is never opened
    for append.  A currently written segment retains the ``.open`` suffix so
    readers can only treat finalized segments as authoritative input.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        exchange: str,
        market: str,
        symbols: list[str],
        capture_id: str | None = None,
        research_protocol: dict | None = None,
        max_queue_size: int = 100_000,
        rotate_bytes: int = 512 * 1024 * 1024,
        rotate_seconds: float = 3_600.0,
        flush_every: int = 250,
    ):
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be positive")
        if rotate_bytes < 1:
            raise ValueError("rotate_bytes must be positive")
        if rotate_seconds <= 0:
            raise ValueError("rotate_seconds must be positive")
        self.root = Path(root)
        self.exchange = exchange.lower()
        self.market = market.lower()
        self.symbols = list(symbols)
        self.capture_id = capture_id or uuid.uuid4().hex
        self.research_protocol = dict(research_protocol or {})
        self.rotate_bytes = rotate_bytes
        self.rotate_seconds = rotate_seconds
        self.flush_every = max(1, flush_every)
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self._thread: threading.Thread | None = None
        self._active = False
        self._closed = False
        self._started_at_ns: int | None = None
        self._closed_at_ns: int | None = None
        self._part_number = 0
        self._part_file = None
        self._gzip = None
        self._part_temp_path: Path | None = None
        self._part_final_path: Path | None = None
        self._part_content_hash = hashlib.sha256()
        self._part_bytes = 0
        self._part_records = 0
        self._part_started_at_ns: int | None = None
        self._part_ended_at_ns: int | None = None
        self._parts: list[dict] = []
        self._counts: Counter = Counter()
        self._dropped_records = 0
        self._writer_errors: list[str] = []
        self._state_lock = threading.Lock()

    def start(self) -> None:
        with self._state_lock:
            if self._active:
                return
            if self._closed:
                raise RuntimeError("a closed recorder cannot be restarted")
            self._started_at_ns = time.time_ns()
            self._active = True
            self._thread = threading.Thread(
                target=self._writer_loop,
                name=f"orderflow-recorder-{self.capture_id[:8]}",
                daemon=True,
            )
            self._thread.start()
        self.record_event({
            "event": "capture_started",
            "received_at_ns": self._started_at_ns,
            "capture_id": self.capture_id,
            "symbols": self.symbols,
        })

    def record_raw_message(self, raw: str, received_at_ns: int) -> None:
        """Callback passed to the stream; ``raw`` is preserved verbatim."""
        self._enqueue({
            "record_type": "ws_message",
            "received_at_ns": int(received_at_ns),
            "raw": raw,
        })

    def record_event(self, event: dict) -> None:
        item = dict(event)
        received_at_ns = int(item.pop("received_at_ns", time.time_ns()))
        self._enqueue({
            "record_type": "stream_event",
            "received_at_ns": received_at_ns,
            "event": item,
        })

    def _enqueue(self, item: dict) -> None:
        with self._state_lock:
            active = self._active and not self._closed
        if not active:
            raise RuntimeError("recorder is not active")
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            # Never silently claim a complete capture after a dropped frame.
            with self._state_lock:
                self._dropped_records += 1
            raise RuntimeError("recorder queue overflow; capture is incomplete")

    def _writer_loop(self) -> None:
        try:
            while True:
                item = self._queue.get()
                try:
                    if item is _STOP:
                        break
                    self._write_item(item)
                finally:
                    self._queue.task_done()
        except Exception as exc:  # pragma: no cover - defensive disk failure path
            with self._state_lock:
                self._writer_errors.append(f"{type(exc).__name__}: {exc}")
                self._active = False
        finally:
            try:
                self._finalize_part()
            except Exception as exc:  # pragma: no cover - defensive disk failure path
                with self._state_lock:
                    self._writer_errors.append(f"finalize {type(exc).__name__}: {exc}")

    def _open_part(self, received_at_ns: int) -> None:
        when = datetime.fromtimestamp(received_at_ns / 1_000_000_000, tz=timezone.utc)
        self._part_number += 1
        folder = (
            self.root / "raw" / f"{self.exchange}-{self.market}"
            / when.strftime("%Y-%m-%d") / self.capture_id
        )
        folder.mkdir(parents=True, exist_ok=True)
        final_name = f"part-{self._part_number:06d}.jsonl.gz"
        self._part_final_path = folder / final_name
        self._part_temp_path = folder / f"{final_name}.open"
        self._part_file = self._part_temp_path.open("xb")
        self._gzip = gzip.GzipFile(fileobj=self._part_file, mode="wb", mtime=0)
        self._part_content_hash = hashlib.sha256()
        self._part_bytes = 0
        self._part_records = 0
        self._part_started_at_ns = received_at_ns
        self._part_ended_at_ns = received_at_ns

    def _write_item(self, item: dict) -> None:
        received_at_ns = int(item["received_at_ns"])
        if self._gzip is None:
            self._open_part(received_at_ns)
        record = {
            "schema_version": RAW_SCHEMA_VERSION,
            "capture_id": self.capture_id,
            "record_type": item["record_type"],
            "received_at_ns": received_at_ns,
        }
        if item["record_type"] == "ws_message":
            record["raw"] = item["raw"]
        else:
            record["event"] = item["event"]
        line = (json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
        rotation_elapsed = (
            self._part_started_at_ns is not None
            and received_at_ns - self._part_started_at_ns >= self.rotate_seconds * 1_000_000_000
        )
        if self._part_records and (self._part_bytes + len(line) > self.rotate_bytes or rotation_elapsed):
            self._finalize_part()
            self._open_part(received_at_ns)
        self._gzip.write(line)
        self._part_content_hash.update(line)
        self._part_bytes += len(line)
        self._part_records += 1
        self._part_ended_at_ns = received_at_ns
        self._counts[item["record_type"]] += 1
        if self._part_records % self.flush_every == 0:
            self._gzip.flush()
            self._part_file.flush()

    def _finalize_part(self) -> None:
        if self._gzip is None:
            return
        self._gzip.close()
        self._part_file.flush()
        os.fsync(self._part_file.fileno())
        self._part_file.close()
        assert self._part_temp_path is not None and self._part_final_path is not None
        os.replace(self._part_temp_path, self._part_final_path)
        self._parts.append({
            "path": str(self._part_final_path.relative_to(self.root)).replace("\\", "/"),
            "records": self._part_records,
            "uncompressed_bytes": self._part_bytes,
            "first_received_at_ns": self._part_started_at_ns,
            "last_received_at_ns": self._part_ended_at_ns,
            "content_sha256": self._part_content_hash.hexdigest(),
            "file_sha256": _sha256_file(self._part_final_path),
        })
        self._part_file = None
        self._gzip = None
        self._part_temp_path = None
        self._part_final_path = None

    def health(self) -> dict:
        with self._state_lock:
            return {
                "capture_id": self.capture_id,
                "active": self._active and not self._closed,
                "queue_depth": self._queue.qsize(),
                "records_written": int(sum(self._counts.values())),
                "raw_messages": int(self._counts["ws_message"]),
                "stream_events": int(self._counts["stream_event"]),
                "dropped_records": self._dropped_records,
                "writer_errors": list(self._writer_errors),
                "complete": self._closed and not self._dropped_records and not self._writer_errors,
            }

    def close(self, *, stream_health: dict | None = None) -> Path:
        with self._state_lock:
            if self._closed:
                return self._manifest_path()
            if not self._active:
                raise RuntimeError("recorder was not started")
        self.record_event({"event": "capture_stopping", "received_at_ns": time.time_ns()})
        self._queue.put(_STOP)
        assert self._thread is not None
        self._thread.join(timeout=30)
        if self._thread.is_alive():
            raise RuntimeError("recorder did not flush within 30 seconds")
        with self._state_lock:
            self._active = False
            self._closed = True
            self._closed_at_ns = time.time_ns()
        manifest = {
            "schema_version": RAW_SCHEMA_VERSION,
            "capture_id": self.capture_id,
            "exchange": self.exchange,
            "market": self.market,
            "symbols": self.symbols,
            "started_at_ns": self._started_at_ns,
            "closed_at_ns": self._closed_at_ns,
            "started_at_utc": _utc_iso(self._started_at_ns or self._closed_at_ns),
            "closed_at_utc": _utc_iso(self._closed_at_ns),
            "provenance": generator_provenance(),
            "research_protocol": self.research_protocol,
            "health": self.health(),
            "stream_health": stream_health or {},
            "raw_parts": self._parts,
        }
        path = self._manifest_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.open")
        temporary.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
        return path

    def _manifest_path(self) -> Path:
        return self.root / "manifests" / f"{self.capture_id}.json"


def iter_raw_records(paths: Iterable[str | Path]) -> Iterator[RawSourceRecord]:
    """Read finalized raw segments without mutating or normalizing them."""
    for raw_path in (Path(p) for p in paths):
        with gzip.open(raw_path, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                yield RawSourceRecord(raw_path, line_number, json.loads(line))


def normalized_rows(source: RawSourceRecord) -> dict[str, list[dict]]:
    """Deterministically turn one archived record into canonical event rows."""
    result = {"book_messages": [], "book_levels": [], "trades": [], "stream_events": []}
    record = source.record
    common = {
        "capture_id": str(record.get("capture_id") or ""),
        "source_path": str(source.path),
        "source_line": source.line_number,
        "received_at_ns": int(record.get("received_at_ns") or 0),
    }
    if record.get("record_type") == "stream_event":
        event = record.get("event") or {}
        result["stream_events"].append({
            **common,
            "event": str(event.get("event") or ""),
            "symbol": str(event.get("symbol") or ""),
            "event_json": json.dumps(event, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
        })
        return result
    if record.get("record_type") != "ws_message":
        return result
    try:
        message = json.loads(record.get("raw") or "")
    except (TypeError, json.JSONDecodeError) as exc:
        result["stream_events"].append({
            **common,
            "event": "raw_json_parse_error",
            "symbol": "",
            "event_json": json.dumps({"error": str(exc)}, separators=(",", ":"), sort_keys=True),
        })
        return result
    topic = str(message.get("topic") or "")
    if topic.startswith("orderbook."):
        data = message.get("data") or {}
        symbol = str(data.get("s") or topic.split(".")[-1])
        update_id = _as_int(data.get("u"))
        sequence = _as_int(data.get("seq"))
        exchange_ts = _as_int(message.get("ts"))
        engine_ts = _as_int(message.get("cts") or message.get("ts"))
        result["book_messages"].append({
            **common,
            "topic": topic,
            "symbol": symbol,
            "message_type": str(message.get("type") or ""),
            "exchange_ts_ms": exchange_ts,
            "engine_ts_ms": engine_ts,
            "update_id": update_id,
            "sequence": sequence,
        })
        for side, key in (("bid", "b"), ("ask", "a")):
            for price_text, size_text, *_ in data.get(key) or []:
                size = _as_float(size_text)
                result["book_levels"].append({
                    **common,
                    "topic": topic,
                    "symbol": symbol,
                    "message_type": str(message.get("type") or ""),
                    "engine_ts_ms": engine_ts,
                    "update_id": update_id,
                    "sequence": sequence,
                    "side": side,
                    "price_text": str(price_text),
                    "size_text": str(size_text),
                    "price": _as_float(price_text),
                    "size": size,
                    "is_delete": size == 0.0,
                })
    elif topic.startswith("publicTrade."):
        symbol = topic.split(".")[-1]
        for trade in message.get("data") or []:
            price_text, size_text = str(trade.get("p") or ""), str(trade.get("v") or "")
            result["trades"].append({
                **common,
                "topic": topic,
                "symbol": str(trade.get("s") or symbol),
                "trade_id": str(trade.get("i") or ""),
                "exchange_ts_ms": _as_int(trade.get("T")),
                "side": str(trade.get("S") or ""),
                "price_text": price_text,
                "size_text": size_text,
                "price": _as_float(price_text),
                "size": _as_float(size_text),
            })
    return result


def iter_normalized_batches(
    paths: Iterable[str | Path], *, batch_size: int = 50_000
) -> Iterator[dict[str, list[dict]]]:
    """Yield bounded-memory normalized batches; no features are computed."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    batch = {"book_messages": [], "book_levels": [], "trades": [], "stream_events": []}
    rows = 0
    for source in iter_raw_records(paths):
        normalized = normalized_rows(source)
        for name, values in normalized.items():
            batch[name].extend(values)
            rows += len(values)
        if rows >= batch_size:
            yield batch
            batch = {"book_messages": [], "book_levels": [], "trades": [], "stream_events": []}
            rows = 0
    if rows:
        yield batch


def normalize_to_parquet(
    paths: Iterable[str | Path], output_dir: str | Path, *, batch_size: int = 50_000
) -> Path:
    """Write immutable, feature-free Parquet tables from finalized raw parts.

    ``pyarrow`` is intentionally imported only here so raw capture remains
    usable while a research workstation installs Parquet support.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - depends on optional runtime
        raise RuntimeError("Parquet normalization requires pyarrow; install requirements.txt") from exc

    input_paths = [Path(p) for p in paths]
    if not input_paths:
        raise ValueError("at least one finalized raw segment is required")
    target = Path(output_dir)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing derived dataset: {target}")
    temporary = target.with_name(f"{target.name}.inprogress-{uuid.uuid4().hex}")
    temporary.mkdir(parents=True)
    provenance = generator_provenance()
    schemas = _parquet_schemas(pa, provenance)
    writers = {
        name: pq.ParquetWriter(str(temporary / f"{name}.parquet"), schema, compression="zstd")
        for name, schema in schemas.items()
    }
    counts: Counter = Counter()
    try:
        for batch in iter_normalized_batches(input_paths, batch_size=batch_size):
            for name, rows in batch.items():
                if not rows:
                    continue
                writers[name].write_table(pa.Table.from_pylist(rows, schema=schemas[name]))
                counts[name] += len(rows)
    finally:
        for writer in writers.values():
            writer.close()

    outputs = []
    for name in schemas:
        path = temporary / f"{name}.parquet"
        outputs.append({"table": name, "path": path.name, "rows": counts[name], "sha256": _sha256_file(path)})
    manifest = {
        "schema_version": NORMALIZED_SCHEMA_VERSION,
        "provenance": provenance,
        "pyarrow_version": pa.__version__,
        "inputs": [{"path": str(path), "sha256": _sha256_file(path)} for path in input_paths],
        "outputs": outputs,
        "feature_definitions": "none; this dataset contains normalized raw events only",
    }
    (temporary / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)
    return target


def _as_int(value) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _as_float(value) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _parquet_schemas(pa, provenance: dict) -> dict:
    metadata = {
        b"archive_schema_version": NORMALIZED_SCHEMA_VERSION.encode(),
        b"generator_git_commit": str(provenance.get("git_commit") or "unknown").encode(),
        b"generator_source_sha256": provenance["generator_source_sha256"].encode(),
        b"feature_definition_version": b"none",
    }

    def schema(fields):
        return pa.schema(fields, metadata=metadata)

    common = [
        pa.field("capture_id", pa.string()),
        pa.field("source_path", pa.string()),
        pa.field("source_line", pa.int64()),
        pa.field("received_at_ns", pa.int64()),
    ]
    return {
        "book_messages": schema(common + [
            pa.field("topic", pa.string()), pa.field("symbol", pa.string()),
            pa.field("message_type", pa.string()), pa.field("exchange_ts_ms", pa.int64()),
            pa.field("engine_ts_ms", pa.int64()), pa.field("update_id", pa.int64()),
            pa.field("sequence", pa.int64()),
        ]),
        "book_levels": schema(common + [
            pa.field("topic", pa.string()), pa.field("symbol", pa.string()),
            pa.field("message_type", pa.string()), pa.field("engine_ts_ms", pa.int64()),
            pa.field("update_id", pa.int64()), pa.field("sequence", pa.int64()),
            pa.field("side", pa.string()), pa.field("price_text", pa.string()),
            pa.field("size_text", pa.string()), pa.field("price", pa.float64()),
            pa.field("size", pa.float64()), pa.field("is_delete", pa.bool_()),
        ]),
        "trades": schema(common + [
            pa.field("topic", pa.string()), pa.field("symbol", pa.string()),
            pa.field("trade_id", pa.string()), pa.field("exchange_ts_ms", pa.int64()),
            pa.field("side", pa.string()), pa.field("price_text", pa.string()),
            pa.field("size_text", pa.string()), pa.field("price", pa.float64()),
            pa.field("size", pa.float64()),
        ]),
        "stream_events": schema(common + [
            pa.field("event", pa.string()), pa.field("symbol", pa.string()),
            pa.field("event_json", pa.string()),
        ]),
    }
