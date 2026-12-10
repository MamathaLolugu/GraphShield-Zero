"""Security alerts and prediction history API router."""
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()

# In-memory store for demo (replace with DB in production)
_ALERTS: List[dict] = []
_HISTORY: List[dict] = []


class Alert(BaseModel):
    id: int
    timestamp: str
    severity: str         # LOW / MEDIUM / HIGH / CRITICAL
    traffic_type: str     # predicted class
    predicted_class: str  # alias expected by dashboard alerts table
    confidence: Optional[float] = None
    is_unknown: bool = False
    is_zero_day: bool = False
    novelty_score: Optional[float] = None
    source: str
    dst_port: Optional[int] = None
    details: str


@router.get("/alerts")
async def get_alerts(limit: int = 50, severity: Optional[str] = None):
    """Return recent security alerts."""
    alerts = _ALERTS[-limit:]
    if severity:
        alerts = [a for a in alerts if a["severity"] == severity.upper()]
    return {"alerts": [Alert(**a) for a in alerts], "total": len(alerts)}


@router.get("/alerts/stats")
async def get_alert_stats():
    """Return alert statistics for the dashboard."""
    if not _ALERTS:
        # Return dummy stats for empty state
        return {
            "total": 0,
            "by_severity": {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0},
            "by_type": {},
            "zero_day_count": 0,
            "last_updated": datetime.utcnow().isoformat(),
        }

    by_sev  = {}
    by_type = {}
    zd_count= 0
    for a in _ALERTS:
        s = a.get("severity", "LOW")
        by_sev[s]  = by_sev.get(s, 0) + 1
        t = a.get("traffic_type", "Unknown")
        by_type[t] = by_type.get(t, 0) + 1
        if a.get("is_zero_day"):
            zd_count += 1

    return {
        "total":        len(_ALERTS),
        "by_severity":  by_sev,
        "by_type":      by_type,
        "zero_day_count": zd_count,
        "last_updated": datetime.utcnow().isoformat(),
    }


def add_alert(traffic_type: str, is_zero_day: bool,
              novelty_score: float = None, source: str = "API",
              confidence: float = None, dst_port: int = None):
    """Helper: add a new alert (called by prediction endpoints)."""
    severity = "CRITICAL" if is_zero_day else (
        "HIGH"   if traffic_type not in ("Benign", "Normal") else "LOW"
    )
    _ALERTS.append({
        "id":              len(_ALERTS) + 1,
        "timestamp":       datetime.utcnow().isoformat(),
        "severity":        severity,
        "traffic_type":    traffic_type,
        "predicted_class": traffic_type,
        "confidence":      confidence,
        "is_unknown":      is_zero_day,
        "is_zero_day":     is_zero_day,
        "novelty_score":   novelty_score,
        "source":          source,
        "dst_port":        dst_port,
        "details":         f"Traffic classified as {traffic_type}",
    })


def add_history(entry: dict):
    """Record prediction history entry (capped to last 500)."""
    _HISTORY.append(entry)
    if len(_HISTORY) > 500:
        del _HISTORY[:len(_HISTORY) - 500]


@router.delete("/alerts")
async def clear_alerts():
    """Clear all alerts (for demo/testing)."""
    _ALERTS.clear()
    return {"message": "All alerts cleared"}
