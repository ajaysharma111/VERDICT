"""Deterministic, journal-backed market memory.

Memory is derived from the user's existing paper-trading journal. No LLM writes
or edits memories, and this module never creates orders or changes risk limits.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from statistics import mean
from typing import Iterable, Mapping


def _decode(entry: Mapping) -> dict:
    raw = entry.get("transcript_json") or entry.get("transcript") or "{}"
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except (TypeError, ValueError):
        return {}


def build_market_memory(entries: Iterable[Mapping], symbol: str | None = None,
                        recent_limit: int = 8) -> dict:
    """Summarise decision patterns without claiming predictive power."""
    selected = (symbol or "").strip().upper() or None
    records = []
    for entry in entries:
        ticker = str(entry.get("symbol") or "").upper()
        if selected and ticker != selected:
            continue
        transcript = _decode(entry)
        strategist = transcript.get("strategist") or {}
        risk = transcript.get("risk") or {}
        breakdown = transcript.get("process_breakdown") or {}
        records.append({
            "id": entry.get("id"),
            "at": str(entry.get("at") or ""),
            "symbol": ticker,
            "outcome": str(entry.get("outcome") or "UNKNOWN"),
            "process_score": int(entry.get("process_score") or 0),
            "strategy": str(strategist.get("strategy") or "unknown"),
            "action": str(strategist.get("action") or "unknown"),
            "risk_reasons": [str(x) for x in risk.get("reasons", []) if x],
            "process_breakdown": breakdown if isinstance(breakdown, dict) else {},
        })

    records.sort(key=lambda row: row["at"], reverse=True)
    outcomes = Counter(row["outcome"] for row in records)
    strategies = Counter(row["strategy"] for row in records if row["strategy"] != "unknown")
    symbols = Counter(row["symbol"] for row in records if row["symbol"])
    scores = [row["process_score"] for row in records]
    recent = records[:max(1, min(int(recent_limit), 20))]

    reason_counts = Counter(
        reason for row in records for reason in row["risk_reasons"]
    )
    weak_areas = defaultdict(list)
    for row in records:
        for area, score in row["process_breakdown"].items():
            try:
                weak_areas[str(area)].append(float(score))
            except (TypeError, ValueError):
                continue

    weak_checks = sorted(
        ({"check": area, "average_score": round(mean(values), 1), "samples": len(values)}
         for area, values in weak_areas.items()),
        key=lambda item: item["average_score"],
    )

    lessons = []
    if records:
        if outcomes["NO_TRADE"] + outcomes["REJECTED_BY_JUDGE"] > outcomes["EXECUTED"]:
            lessons.append("Most recorded decisions did not result in a paper fill; review rejected and no-trade theses before changing strategy.")
        if reason_counts:
            reason, count = reason_counts.most_common(1)[0]
            lessons.append(f"Most repeated risk-engine reason: {reason} ({count} recorded decisions).")
        if weak_checks and weak_checks[0]["average_score"] < 12:
            item = weak_checks[0]
            lessons.append(f"Lowest average process check: {item['check']} ({item['average_score']}/20 across {item['samples']} records).")
        if len(scores) >= 5 and mean(scores[:5]) < mean(scores):
            lessons.append("The latest five process scores are below the journal-wide average; inspect recent decision quality.")
        elif len(scores) >= 5 and mean(scores[:5]) > mean(scores):
            lessons.append("The latest five process scores are above the journal-wide average; continue monitoring with the same scoring rules.")
    else:
        lessons.append("No journal history yet. Run paper trials to build a decision record.")

    return {
        "memory_version": "1.0",
        "source": "PAPER_JOURNAL",
        "symbol_filter": selected,
        "sample_size": len(records),
        "summary": {
            "outcomes": dict(outcomes),
            "average_process_score": round(mean(scores), 1) if scores else None,
            "latest_process_score": scores[0] if scores else None,
            "strategy_counts": dict(strategies),
            "symbols_by_decision_count": dict(symbols.most_common(10)),
        },
        "repeated_risk_reasons": [
            {"reason": reason, "count": count}
            for reason, count in reason_counts.most_common(5)
        ],
        "process_checks_to_review": weak_checks[:5],
        "lessons": lessons,
        "recent_decisions": [
            {
                "id": row["id"], "at": row["at"], "symbol": row["symbol"],
                "outcome": row["outcome"], "process_score": row["process_score"],
                "strategy": row["strategy"],
            }
            for row in recent
        ],
        "guardrails": {
            "derived_from_journal_only": True,
            "predictive_claims": False,
            "changes_risk_limits": False,
            "places_orders": False,
        },
        "disclaimer": "Historical paper decisions describe past process patterns; they do not predict future prices or outcomes.",
    }
