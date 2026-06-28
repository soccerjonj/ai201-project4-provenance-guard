"""Structured audit log for Provenance Guard.

Every attribution decision is written here as one JSON entry. The log is stored as a
JSON array in audit_log.json (not print statements), so entries can be read back,
shown in the demo, and updated in place when a creator files an appeal (M5).

Entry shape (extended over the milestones):
  {
    "content_id": "...",
    "creator_id": "...",
    "timestamp": "2026-06-22T14:32:10.123Z",
    "attribution": "ai" | "human" | "uncertain",
    "confidence": 0.85,
    "signals": { "burstiness": 0.85 },   # "llm" added in M4
    "status": "classified" | "under_review",
    "appeals": []                         # populated in M5
  }
"""

import json
import os
from datetime import datetime, timezone

AUDIT_FILE = os.path.join(os.path.dirname(__file__), "audit_log.json")


def _load():
    """Return all entries, or an empty list if the log does not exist yet."""
    if not os.path.exists(AUDIT_FILE):
        return []
    with open(AUDIT_FILE, "r") as f:
        return json.load(f)


def _save(entries):
    with open(AUDIT_FILE, "w") as f:
        json.dump(entries, f, indent=2)


def _utc_now_iso():
    """Current UTC time as an ISO-8601 string ending in 'Z' (e.g. ...10.123Z)."""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def log_decision(content_id, creator_id, attribution, confidence, signals, status,
                 llm_rationale=None):
    """Append one attribution decision to the audit log and return the written entry."""
    entry = {
        "content_id": content_id,
        "creator_id": creator_id,
        "timestamp": _utc_now_iso(),
        "attribution": attribution,
        "confidence": confidence,
        "signals": signals,   # e.g. {"burstiness": 0.22, "llm": 0.20}
        "llm_rationale": llm_rationale,  # why the LLM judged as it did (for appeal review)
        "status": status,
        "appeals": [],         # populated when a creator appeals (M5)
    }
    entries = _load()
    entries.append(entry)
    _save(entries)
    return entry


def read_entries(limit=None):
    """Return audit entries, optionally only the most recent `limit` of them."""
    entries = _load()
    if limit is not None:
        return entries[-limit:]
    return entries


def add_appeal(content_id, creator_reasoning):
    """Attach an appeal to an existing decision and mark it under review.

    Finds the entry by content_id, appends the appeal (with a timestamp) to its
    `appeals` list, sets status to "under_review", and saves. Returns the updated
    entry, or None if no decision exists for that content_id.
    """
    entries = _load()
    for entry in entries:
        if entry["content_id"] == content_id:
            entry["appeals"].append({
                "creator_reasoning": creator_reasoning,
                "logged_at": _utc_now_iso(),
            })
            entry["status"] = "under_review"
            _save(entries)
            return entry
    return None
