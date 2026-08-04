import os


DEFAULT_STRATEGY_VERSION = "v5_b2a_quality_lock"
LEGACY_STRATEGY_VERSION = "v1_legacy"


def strategy_versioning_enabled() -> bool:
    return os.getenv("STRATEGY_VERSIONING_ENABLED", "1") == "1"


def current_strategy_version() -> str:
    return (os.getenv("STRATEGY_VERSION") or DEFAULT_STRATEGY_VERSION).strip() or DEFAULT_STRATEGY_VERSION


def trade_strategy_version(trade: dict | None) -> str:
    if not isinstance(trade, dict):
        return LEGACY_STRATEGY_VERSION
    return str(trade.get("strategy_version") or LEGACY_STRATEGY_VERSION)


def versioned_trades(closed_trades: list[dict] | None, version: str | None = None) -> list[dict]:
    if not strategy_versioning_enabled():
        return list(closed_trades or [])
    current = version or current_strategy_version()
    return [t for t in (closed_trades or []) if trade_strategy_version(t) == current]


def ensure_strategy_version_state(store, state: dict | None = None) -> bool:
    """Persist the active strategy version and reset version-scoped brakes on change.

    Returns True when a version change was detected. Old trades stay in the DB;
    version-scoped statistics simply stop reading them.
    """
    if not store:
        return False
    if not strategy_versioning_enabled():
        return False
    current = current_strategy_version()
    previous = store.get_meta("current_strategy_version")
    if previous == current:
        return False

    store.set_meta("current_strategy_version", current)
    store.set_meta("playbook_demotions", {})
    guard = store.get_meta("desk_loss_guard", {"active": False}) or {"active": False}
    if guard.get("active"):
        guard["active"] = False
        guard["resolved_at"] = "strategy_version_changed"
        store.set_meta("desk_loss_guard", guard)
    if state is not None:
        state["strategy_version"] = current
        state["playbook_demotions"] = {}
        state["desk_loss_guard"] = guard
    return previous is not None
