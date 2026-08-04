"""
Loss-pattern mining — pure math over the trade journal, no LLM. Groups
losing trades by (symbol, playbook, regime, close_reason) to surface
recurring failure clusters, e.g. "trend_pullback loses disproportionately
on ATOM in trend_up when stopped out" — feeds Raven's exclusion proposals
and, longer term, hypothesis-search bias.
"""
import pandas as pd


def mine_loss_patterns(closed_trades: list[dict], min_cluster: int = 5) -> list[dict]:
    """Cluster losing trades by (symbol, playbook, regime, close_reason).
    Only clusters with >= min_cluster trades are returned — small samples
    prove nothing. Sorted by total_loss descending (worst first)."""
    losers = [t for t in (closed_trades or []) if (t.get("pnl") or 0) <= 0
             and t.get("playbook") and t.get("symbol")]
    if not losers:
        return []

    df = pd.DataFrame([{
        "symbol": t["symbol"],
        "playbook": t["playbook"],
        "regime": t.get("regime") or "unknown",
        "close_reason": t.get("close_reason") or "unknown",
        "post_trade": ",".join((t.get("post_trade") or {}).get("diagnoses", [])) or "none",
        "loss": abs(t.get("pnl") or 0),
    } for t in losers])

    total_loss = df["loss"].sum()
    grouped = df.groupby(["symbol", "playbook", "regime", "close_reason"], as_index=False).agg(
        trades=("loss", "count"), total_loss=("loss", "sum"), avg_loss=("loss", "mean"),
        post_trade=("post_trade", lambda s: s.value_counts().index[0]),
    )
    grouped = grouped[grouped["trades"] >= min_cluster]
    grouped = grouped.sort_values("total_loss", ascending=False)

    clusters = []
    for _, row in grouped.iterrows():
        clusters.append({
            "symbol": row["symbol"],
            "playbook": row["playbook"],
            "regime": row["regime"],
            "close_reason": row["close_reason"],
            "post_trade": row["post_trade"],
            "trades": int(row["trades"]),
            "total_loss": round(float(row["total_loss"]), 2),
            "avg_loss": round(float(row["avg_loss"]), 2),
            "share_of_total_loss_pct": round(float(row["total_loss"]) / total_loss * 100, 1)
                if total_loss > 0 else 0.0,
        })
    return clusters
