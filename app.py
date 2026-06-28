"""Provenance Guard — Flask application.

M3 skeleton: the POST /submit route with input validation and the first signal
(burstiness) wired in. Signal 2, confidence scoring, the transparency label, the
audit log, the /appeal route, and rate limiting are added in M4/M5.
"""

import uuid

from flask import Flask, request, jsonify
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

import audit
from signals import (
    score_burstiness,
    score_llm,
    combine_scores,
    split_sentences,
    attribution_from_score,
    generate_label,
)

app = Flask(__name__)

# --- Rate limiting (see planning.md > Rate Limiting) ---
# Keyed by client IP. In-memory storage is fine for local dev / the demo.
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://",
)

# --- Submission validation (see planning.md > Anticipated Edge Cases #2) ---
# 2 sentences is the floor where burstiness has any variation to measure.
MIN_SENTENCES = 2
MIN_WORDS = 25


@app.route("/submit", methods=["POST"])
@limiter.limit("10 per minute;100 per day")
def submit():
    """Accept text content and return an attribution decision.

    M3: validates input and computes the burstiness signal. The full structured
    response (combined confidence, label) is completed in M4/M5.
    """
    data = request.get_json(silent=True)

    # 1. Body must be JSON with non-empty "text" and "creator_id" fields.
    if not data or "text" not in data or "creator_id" not in data:
        return jsonify({
            "error": "Request body must be JSON with 'text' and 'creator_id' fields."
        }), 400

    text = data["text"]
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "'text' must be a non-empty string."}), 400

    creator_id = data["creator_id"]
    if not isinstance(creator_id, str) or not creator_id.strip():
        return jsonify({"error": "'creator_id' must be a non-empty string."}), 400

    # 2. Reject text that is too short to assess (burstiness would be meaningless).
    if len(text.split()) < MIN_WORDS or len(split_sentences(text)) < MIN_SENTENCES:
        return jsonify({
            "error": (
                f"Text is too short to assess. Provide at least {MIN_WORDS} words "
                f"across {MIN_SENTENCES} sentences."
            )
        }), 400

    # 3. Run both detection signals. Per-signal scores are internal detail: they are
    #    stored in the audit log but NOT returned in the user-facing response.
    burstiness = score_burstiness(text)
    llm_score, llm_rationale = score_llm(text)
    content_id = str(uuid.uuid4())
    app.logger.info(
        "submit content_id=%s creator_id=%s burstiness=%.3f llm=%.3f",
        content_id, creator_id, burstiness, llm_score,
    )

    # 4. Combine into a single confidence score, derive the band, and build the label.
    confidence = round(combine_scores(burstiness, llm_score), 2)
    attribution = attribution_from_score(confidence)
    label = generate_label(confidence)

    # 5. Write a structured entry to the audit log (see planning.md > Audit Log).
    audit.log_decision(
        content_id=content_id,
        creator_id=creator_id,
        attribution=attribution,
        confidence=confidence,
        signals={"burstiness": round(burstiness, 3), "llm": round(llm_score, 3)},
        status="classified",
        llm_rationale=llm_rationale,
    )

    return jsonify({
        "content_id": content_id,
        "attribution": attribution,
        "confidence": confidence,
        "label": label,
        "status": "classified",
    }), 200


@app.route("/appeal", methods=["POST"])
def appeal():
    """Let a creator contest a decision.

    Captures the reasoning, logs the appeal against the original decision, and sets the
    content's status to "under_review". No automated re-classification (see planning.md).
    """
    data = request.get_json(silent=True)

    if not data or "content_id" not in data or "creator_reasoning" not in data:
        return jsonify({
            "error": "Request body must be JSON with 'content_id' and 'creator_reasoning' fields."
        }), 400

    creator_reasoning = data["creator_reasoning"]
    if not isinstance(creator_reasoning, str) or not creator_reasoning.strip():
        return jsonify({"error": "'creator_reasoning' must be a non-empty string."}), 400

    content_id = data["content_id"]
    updated = audit.add_appeal(content_id, creator_reasoning)
    if updated is None:
        return jsonify({"error": f"No decision found for content_id '{content_id}'."}), 404

    return jsonify({
        "content_id": content_id,
        "status": "under_review",
        "message": "Your appeal has been logged and the content is now under review.",
    }), 200


@app.route("/log", methods=["GET"])
def log():
    """Return audit log entries as JSON (read-only; for demo + grading visibility).

    Optional ?limit=N returns only the most recent N entries. In a real system this
    would require authentication; here it is intentionally open for the demo.
    """
    limit = request.args.get("limit", type=int)
    return jsonify({"entries": audit.read_entries(limit=limit)}), 200


if __name__ == "__main__":
    app.run(debug=True, port=5000)
