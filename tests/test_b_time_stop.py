"""Strategy B expiry time-stop (audit fix 13.07).

B_EXPIRY_HOURS existed in utils/strategy_b.py but was never enforced:
a B position that reached neither TP1 nor the stop would sit open forever,
blocking every new candidate (B trades one position at a time). Now
ScannerAgent._check_time_stop closes it at market — a real order with a
real fill price, never a synthetic "EXPIRED = 0" bucket.
"""
import time

from agents.scanner import ScannerAgent
from utils import strategy_b


class TimeStopHarness(ScannerAgent):
    """Bypasses the heavy ScannerAgent.__init__ — _check_time_stop and the
    no-hit path of _manage_fixed_grid only ever touch self._close."""

    def __init__(self):
        self.closed = []

    def _close(self, pos, price, reason):
        self.closed.append((pos["id"], price, reason))


class FakePartialCloser:
    def __init__(self):
        self.calls = []

    def partial_close(self, pos, price, fraction, reason="take_profit_1"):
        self.calls.append((price, fraction, reason))
        pos["size"] = round(pos["size"] * (1 - fraction), 8)


class GridHarness(TimeStopHarness):
    def __init__(self):
        super().__init__()
        self.chief_trader = FakePartialCloser()

    def _close(self, pos, price, reason):
        self.closed.append((pos["id"], price, reason, pos["size"]))


def b_pos(hours_open: float, **overrides):
    pos = {
        "id": 1,
        "symbol": "TEST/USDT",
        "action": "buy",
        "source": "strategy_b",
        "playbook": "strategy_b",
        "exit_model": "fixed_grid",
        "status": "open",
        "opened_ts": time.time() - hours_open * 3600,
        "entry_price": 100.0,
        "risk_per_unit": 1.0,
        "size": 1.0,
        "initial_size": 1.0,
        "sl": 95.0,
        "tp_grid": [
            {"price": 101.0, "fraction": 0.40},
            {"price": 102.72, "fraction": 0.35},
            {"price": 104.48, "fraction": 0.25},
        ],
        "tp1_done": False,
        "tp2_done": False,
        "be_moved": False,
    }
    pos.update(overrides)
    return pos


def test_b_position_expires_after_expiry_hours():
    scanner = TimeStopHarness()
    pos = b_pos(hours_open=strategy_b.EXPIRY_HOURS + 1)
    scanner._check_time_stop(pos, price=99.0)
    assert scanner.closed == [(1, 99.0, "expiry_time_stop")]


def test_b_position_survives_before_expiry():
    scanner = TimeStopHarness()
    pos = b_pos(hours_open=strategy_b.EXPIRY_HOURS - 1)
    scanner._check_time_stop(pos, price=99.0)
    assert scanner.closed == []


def test_b_runner_after_tp1_is_not_expired():
    """After TP1 the stop is already at breakeven-plus, so the runner may continue."""
    scanner = TimeStopHarness()
    pos = b_pos(hours_open=strategy_b.EXPIRY_HOURS + 10, tp1_done=True)
    scanner._check_time_stop(pos, price=101.5)
    assert scanner.closed == []


def test_fixed_grid_exit_model_expires_without_source_tag():
    scanner = TimeStopHarness()
    pos = b_pos(hours_open=strategy_b.EXPIRY_HOURS + 1, source="live_trader")
    scanner._check_time_stop(pos, price=99.0)
    assert scanner.closed == [(1, 99.0, "expiry_time_stop")]


def test_paper_fixed_grid_management_reaches_the_time_stop():
    """The paper path reaches the time stop when price hits neither SL nor TP."""
    scanner = TimeStopHarness()
    pos = b_pos(hours_open=strategy_b.EXPIRY_HOURS + 1)
    scanner._manage_fixed_grid(pos, price=100.5)  # between SL 95 and TP1 101
    assert scanner.closed == [(1, 100.5, "expiry_time_stop")]


def test_paper_profit_lock_protects_move_before_tp1():
    scanner = GridHarness()
    pos = b_pos(hours_open=1, mfe_r=0.8)

    scanner._manage_fixed_grid(pos, price=100.8)

    assert pos["sl"] == 100.2
    assert pos["profit_lock_r"] == 0.20
    assert scanner.closed == []


def test_paper_tp2_closes_the_whole_runner():
    scanner = GridHarness()
    pos = b_pos(
        hours_open=1,
        tp_grid=[
            {"price": 101.0, "fraction": 0.40},
            {"price": 102.72, "fraction": 0.60},
        ],
    )

    scanner._manage_fixed_grid(pos, price=102.72)

    assert scanner.chief_trader.calls == [(101.0, 0.4, "take_profit_1")]
    assert scanner.closed == [(1, 102.72, "take_profit", 0.6)]
