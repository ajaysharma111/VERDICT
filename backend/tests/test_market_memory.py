from app.memory.engine import build_market_memory


def entry(symbol="TCS", outcome="EXECUTED", score=80, strategy="momentum",
          reasons=None, breakdown=None, at="2026-12-30T10:00:00"):
    import json
    return {
        "id": 1, "at": at, "symbol": symbol, "outcome": outcome,
        "process_score": score,
        "transcript_json": json.dumps({
            "strategist": {"strategy": strategy, "action": "BUY"},
            "risk": {"reasons": reasons or []},
            "process_breakdown": breakdown or {},
        }),
    }


def test_market_memory_summarises_journal_and_process_checks():
    result = build_market_memory([
        entry(score=80, reasons=["Daily loss limit"], breakdown={"evidence_quality": 15}),
        entry(outcome="NO_TRADE", score=60, reasons=["Daily loss limit"],
              breakdown={"evidence_quality": 5}, at="2026-12-29T10:00:00"),
    ])
    assert result["sample_size"] == 2
    assert result["summary"]["average_process_score"] == 70
    assert result["repeated_risk_reasons"][0] == {
        "reason": "Daily loss limit", "count": 2
    }
    assert result["process_checks_to_review"][0]["check"] == "evidence_quality"
    assert result["guardrails"]["places_orders"] is False


def test_market_memory_filters_symbol_case_insensitively():
    result = build_market_memory([
        entry(symbol="TCS"),
        entry(symbol="INFY", at="2026-12-29T10:00:00"),
    ], symbol="tcs")
    assert result["sample_size"] == 1
    assert result["symbol_filter"] == "TCS"


def test_market_memory_handles_invalid_transcript_and_empty_history():
    result = build_market_memory([{
        "id": 2, "symbol": "RELIANCE", "outcome": "NO_TRADE",
        "process_score": 0, "transcript_json": "{bad json",
    }])
    assert result["sample_size"] == 1
    empty = build_market_memory([])
    assert empty["sample_size"] == 0
    assert "No journal history yet" in empty["lessons"][0]


def test_market_memory_orders_recent_decisions_newest_first():
    result = build_market_memory([
        entry(at="2026-12-28T10:00:00"),
        entry(at="2026-12-30T10:00:00", score=90),
    ])
    assert result["recent_decisions"][0]["at"] == "2026-12-30T10:00:00"
