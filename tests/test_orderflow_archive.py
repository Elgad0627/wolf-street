"""Tests for immutable order-flow capture and feature-free normalization."""
from __future__ import annotations

import hashlib
import json
import time

import pytest

from utils.orderbook_ws import BybitOrderflowStream
from utils.orderflow_archive import (
    RAW_SCHEMA_VERSION,
    RawMarketRecorder,
    iter_normalized_batches,
    iter_raw_records,
    normalize_to_parquet,
)


def _book_snapshot() -> str:
    return json.dumps({
        "topic": "orderbook.50.BTCUSDT", "type": "snapshot", "ts": 1000, "cts": 999,
        "data": {"s": "BTCUSDT", "b": [["99.9", "2"]], "a": [["100.1", "3"]],
                 "u": 10, "seq": 20},
    }, separators=(",", ":"))


def _trades() -> str:
    return json.dumps({
        "topic": "publicTrade.BTCUSDT",
        "data": [{"i": "trade-1", "T": 1001, "p": "100.1", "v": "0.5", "S": "Buy"}],
    }, separators=(",", ":"))


def test_recorder_preserves_exact_raw_frames_and_finalizes_manifest(tmp_path):
    recorder = RawMarketRecorder(
        tmp_path, exchange="bybit", market="linear", symbols=["BTC/USDT"],
        capture_id="capture-a", rotate_bytes=10_000,
        research_protocol={"path": "SCALPER_RESEARCH_PROTOCOL.md", "sha256": "test"},
    )
    recorder.start()
    raw_book, raw_trade = _book_snapshot(), _trades()
    recorder.record_raw_message(raw_book, 1_700_000_000_000_000_000)
    recorder.record_raw_message(raw_trade, 1_700_000_000_100_000_000)
    recorder.record_event({"event": "book_gap", "received_at_ns": 1_700_000_000_200_000_000,
                           "symbol": "BTC/USDT", "reason": "test_gap"})
    manifest_path = recorder.close(stream_health={"gaps": 1})

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == RAW_SCHEMA_VERSION
    assert manifest["health"]["complete"] is True
    assert manifest["stream_health"] == {"gaps": 1}
    assert manifest["research_protocol"]["sha256"] == "test"
    assert len(manifest["raw_parts"]) == 1
    part = tmp_path / manifest["raw_parts"][0]["path"]
    assert part.exists() and not list(part.parent.glob("*.open"))
    assert hashlib.sha256(part.read_bytes()).hexdigest() == manifest["raw_parts"][0]["file_sha256"]

    records = list(iter_raw_records([part]))
    assert [row.record["record_type"] for row in records] == [
        "stream_event", "ws_message", "ws_message", "stream_event", "stream_event",
    ]
    frames = [row.record["raw"] for row in records if row.record["record_type"] == "ws_message"]
    assert frames == [raw_book, raw_trade]
    with pytest.raises(RuntimeError, match="not active"):
        recorder.record_raw_message("{}", 1)


def test_recorder_rotates_closed_segments_without_reopening_them(tmp_path):
    recorder = RawMarketRecorder(
        tmp_path, exchange="bybit", market="linear", symbols=["BTC/USDT"],
        capture_id="capture-rotate", rotate_bytes=1,
    )
    recorder.start()
    recorder.record_raw_message(_book_snapshot(), 1)
    recorder.record_raw_message(_trades(), 2)
    manifest_path = recorder.close()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["raw_parts"]) >= 2
    assert all((tmp_path / item["path"]).exists() for item in manifest["raw_parts"])


def test_recorder_rotates_by_elapsed_time_and_finalizes_each_part(tmp_path):
    recorder = RawMarketRecorder(
        tmp_path, exchange="bybit", market="linear", symbols=["BTC/USDT"],
        capture_id="capture-time-rotate", rotate_bytes=10_000, rotate_seconds=1,
    )
    recorder.start()
    base = time.time_ns()
    recorder.record_raw_message(_book_snapshot(), base)
    recorder.record_raw_message(_trades(), base + 1_000_000_001)
    manifest = json.loads(recorder.close().read_text(encoding="utf-8"))
    assert len(manifest["raw_parts"]) == 2
    assert all(item["content_sha256"] and item["file_sha256"] for item in manifest["raw_parts"])


def test_normalization_is_feature_free_and_reproducible_from_raw(tmp_path):
    recorder = RawMarketRecorder(
        tmp_path, exchange="bybit", market="linear", symbols=["BTC/USDT"],
        capture_id="capture-normalize",
    )
    recorder.start()
    recorder.record_raw_message(_book_snapshot(), 1_000_000)
    recorder.record_raw_message(_trades(), 2_000_000)
    recorder.record_event({"event": "book_gap", "received_at_ns": 3_000_000,
                           "symbol": "BTC/USDT", "reason": "test_gap"})
    manifest_path = recorder.close()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_parts = [tmp_path / row["path"] for row in manifest["raw_parts"]]

    batches = list(iter_normalized_batches(raw_parts, batch_size=2))
    rows = {name: [row for batch in batches for row in batch[name]] for name in batches[0]}
    assert len(rows["book_messages"]) == 1
    assert len(rows["book_levels"]) == 2
    assert rows["book_levels"][0]["price_text"] == "99.9"
    assert rows["book_levels"][1]["side"] == "ask"
    assert rows["trades"] == [{
        "capture_id": "capture-normalize", "source_path": str(raw_parts[0]), "source_line": 3,
        "received_at_ns": 2_000_000, "topic": "publicTrade.BTCUSDT", "symbol": "BTCUSDT",
        "trade_id": "trade-1", "exchange_ts_ms": 1001, "side": "Buy", "price_text": "100.1",
        "size_text": "0.5", "price": 100.1, "size": 0.5,
    }]
    assert any(row["event"] == "book_gap" for row in rows["stream_events"])
    assert not any("ofi" in row for values in rows.values() for row in values)


def test_stream_emits_gap_diagnostic_without_changing_book_contract():
    events = []
    stream = BybitOrderflowStream(["BTC/USDT"], stream_event_observer=events.append)
    stream.handle_message(json.loads(_book_snapshot()), received_at_ns=100)
    stream.handle_message({
        "topic": "orderbook.50.BTCUSDT", "type": "delta", "ts": 1001, "cts": 1001,
        "data": {"s": "BTCUSDT", "b": [], "a": [], "u": 12, "seq": 22},
    }, received_at_ns=200)
    assert any(event["event"] == "book_snapshot" for event in events)
    gap = next(event for event in events if event["event"] == "book_gap")
    assert gap["received_at_ns"] == 200
    assert "update_id_jump 10->12" in gap["reason"]


def test_parquet_is_derived_with_provenance_and_never_overwrites(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    recorder = RawMarketRecorder(
        tmp_path, exchange="bybit", market="linear", symbols=["BTC/USDT"],
        capture_id="capture-parquet",
    )
    recorder.start()
    recorder.record_raw_message(_book_snapshot(), 1_000_000)
    recorder.record_raw_message(_trades(), 2_000_000)
    manifest = json.loads(recorder.close().read_text(encoding="utf-8"))
    raw_parts = [tmp_path / row["path"] for row in manifest["raw_parts"]]

    output = normalize_to_parquet(raw_parts, tmp_path / "derived")
    output_manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert output_manifest["feature_definitions"] == "none; this dataset contains normalized raw events only"
    assert {item["table"] for item in output_manifest["outputs"]} == {
        "book_messages", "book_levels", "trades", "stream_events",
    }
    metadata = pq.read_metadata(output / "book_levels.parquet").metadata
    assert metadata[b"archive_schema_version"] == b"orderflow-normalized/v1"
    assert metadata[b"feature_definition_version"] == b"none"
    assert metadata[b"generator_source_sha256"]
    assert pq.read_table(output / "trades.parquet").num_rows == 1
    assert pyarrow.__version__ == output_manifest["pyarrow_version"]
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        normalize_to_parquet(raw_parts, output)
