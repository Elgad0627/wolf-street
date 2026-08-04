import sqlite3
from datetime import datetime, timedelta, timezone

from utils.store import Store


def make_store():
    return Store(":memory:")


def test_meta_roundtrip():
    store = make_store()
    store.set_meta("account", {"balance": 9876.5, "wins": 3})
    assert store.get_meta("account") == {"balance": 9876.5, "wins": 3}
    assert store.get_meta("missing", "default") == "default"


def test_trade_lifecycle():
    store = make_store()
    trade = {"id": 1, "symbol": "BTC/USDT", "status": "open", "pnl": 0.0}
    store.save_trade(trade)
    assert store.load_trades("open") == [trade]

    trade["status"] = "closed"
    trade["pnl"] = -12.5
    store.save_trade(trade)
    assert store.load_trades("open") == []
    closed = store.load_trades("closed")
    assert len(closed) == 1 and closed[0]["pnl"] == -12.5


def test_journal_roundtrip():
    store = make_store()
    for i in range(5):
        store.add_journal({"ts": f"2026-07-03 18:0{i}:00", "symbol": "BTC/USDT",
                           "action": "hold", "reason": "no_trigger",
                           "regime": "trend_up", "playbook": None,
                           "confidence": 0.0, "price": 100000.0})
    store.add_journal({"ts": "2026-07-03 18:06:00", "symbol": "ETH/USDT",
                       "action": "buy", "reason": None, "regime": "trend_up",
                       "playbook": "trend_pullback", "confidence": 0.8, "price": 3500.0,
                       "details": {"trigger_15m": {"score": 0.78},
                                   "selection_status": "selected"}})

    all_entries = store.load_journal()
    assert len(all_entries) == 6
    assert all_entries[0]["symbol"] == "ETH/USDT"     # newest first
    assert all_entries[0]["details"]["trigger_15m"]["score"] == 0.78

    btc_only = store.load_journal("BTC/USDT")
    assert len(btc_only) == 5
    assert all(e["reason"] == "no_trigger" for e in btc_only)
    assert all(e["details"] is None for e in btc_only)


def test_journal_schema_migrates_existing_database(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE journal (ts TEXT NOT NULL, symbol TEXT NOT NULL, "
        "action TEXT NOT NULL, reason TEXT, regime TEXT, playbook TEXT, "
        "confidence REAL, price REAL)"
    )
    conn.commit()
    conn.close()

    store = Store(path)
    store.add_journal({
        "ts": "2026-07-30 12:00:00",
        "symbol": "SOL/USDT",
        "action": "hold",
        "details": {"raven_orderflow": {"reason": "test"}},
    })

    columns = {
        row[1] for row in store.conn.execute("PRAGMA table_info(journal)")
    }
    assert "details" in columns
    assert store.load_journal()[0]["details"]["raven_orderflow"]["reason"] == "test"


def test_equity_tail():
    store = make_store()
    for i in range(10):
        store.add_equity_point(f"10:{i:02d}", 10000 + i, 10000 + i * 2)
    tail = store.load_equity_tail(3)
    assert len(tail) == 3
    assert tail[-1]["equity"] == 10018
    assert tail[0]["time"] == "10:07"


def test_llm_calls_roundtrip_and_daily_count():
    store = make_store()
    store.add_llm_call("model-a", "news_sentiment", True)
    store.add_llm_call("model-b", "news_sentiment", False)
    assert store.count_llm_calls_today() == 2

    calls = store.load_llm_calls()
    assert len(calls) == 2
    assert calls[0]["model"] == "model-b"   # newest first
    assert calls[0]["ok"] is False


def test_llm_calls_daily_count_uses_utc_boundary():
    store = make_store()
    yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    with store._lock, store.conn:
        store.conn.execute(
            "INSERT INTO llm_calls(ts, model, task, ok) VALUES(?, ?, ?, ?)",
            (yesterday, "model-a", "news_sentiment", 1),
        )
    assert store.count_llm_calls_today() == 0
    store.add_llm_call("model-a", "news_sentiment", True)
    assert store.count_llm_calls_today() == 1


def test_regime_snapshots_roundtrip():
    store = make_store()
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    store.add_regime_snapshot(today, "BTC/USDT", "trend_up")
    store.add_regime_snapshot(today, "ETH/USDT", "chop")
    snaps = store.load_regime_snapshots()
    assert len(snaps) == 2
    btc_only = store.load_regime_snapshots("BTC/USDT")
    assert len(btc_only) == 1 and btc_only[0]["regime"] == "trend_up"


def test_symbol_exclusions_roundtrip():
    store = make_store()
    assert store.load_symbol_exclusions() == []
    store.add_symbol_exclusion("AVAX/USDT", "range_fade")
    store.add_symbol_exclusion("AVAX/USDT", "range_fade")  # dedup, no double-add
    assert store.load_symbol_exclusions() == [["AVAX/USDT", "range_fade"]]


def test_raven_proposals_lifecycle():
    store = make_store()
    p1 = store.add_raven_proposal({"kind": "symbol_exclusion", "symbol": "AVAX/USDT"})
    p2 = store.add_raven_proposal({"kind": "strategy_hypothesis"})
    assert p1["id"] == 1 and p2["id"] == 2
    assert p1["status"] == "pending"

    proposals = store.load_raven_proposals()
    assert len(proposals) == 2

    updated = store.update_raven_proposal(1, status="approved")
    assert updated["status"] == "approved"
    assert store.load_raven_proposals()[0]["status"] == "approved"
    assert store.update_raven_proposal(999, status="approved") is None
