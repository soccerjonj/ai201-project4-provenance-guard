"""Detection signals for Provenance Guard.

Each signal takes raw text and returns a single float in [0.0, 1.0] interpreted as
that signal's estimate of AI-likelihood (0.0 = looks fully human, 1.0 = looks fully AI).

Currently implemented:
  - Signal 1: burstiness (statistical, no model)
  - Signal 2: LLM-as-judge via Groq
"""

import json
import os
import re
import statistics

from dotenv import load_dotenv
from groq import Groq

load_dotenv()  # read GROQ_API_KEY from .env

# --- Signal 2 (LLM judge) configuration ---
_GROQ_MODEL = "llama-3.3-70b-versatile"
_client = None


def _get_client():
    """Create the Groq client lazily, so importing this module never requires a key."""
    global _client
    if _client is None:
        _client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return _client

# --- Burstiness calibration (see planning.md > Uncertainty Representation) ---
# Raw value is the standard deviation of sentence lengths (in words).
# Low variance -> uniform rhythm -> leans AI (high score).
# High variance -> "bursty" -> leans human (low score).
#
# Calibrated in M4 against labeled samples: human and AI std values OVERLAP in the
# 2-10 range, so burstiness cannot separate them there. The anchors below keep the
# signal near-neutral (~0.5) across that ambiguous middle and only lean confidently
# at the extremes (very uniform -> AI; very bursty -> human). It is a deliberately
# weak signal; the LLM judge does the heavy lifting (see README calibration notes).
_LOW_STD = 2.0    # std <= this  -> most AI-like (truly uniform)
_HIGH_STD = 10.0  # std >= this  -> most human-like (genuinely bursty)
_LOW_SCORE = 0.75    # AI-likelihood at/below _LOW_STD (not extreme: short text is ambiguous)
_HIGH_SCORE = 0.20   # AI-likelihood at/above _HIGH_STD


def split_sentences(text):
    """Split text into a list of non-empty, stripped sentences.

    Simple splitter on sentence-ending punctuation. Good enough for this project;
    a production system would use a real NLP sentence tokenizer.
    """
    parts = re.split(r"[.!?]+", text)
    return [p.strip() for p in parts if p.strip()]


def score_burstiness(text):
    """Return the burstiness signal's AI-likelihood for `text`, in [0.0, 1.0].

    Higher = more uniform sentence lengths = more AI-like.
    """
    sentences = split_sentences(text)

    # Lengths in words per sentence.
    lengths = [len(s.split()) for s in sentences]

    # With fewer than 2 sentences there is no variation to measure. The /submit
    # endpoint rejects such short text, but we guard here so the function is safe
    # to call directly. Treat "no measurable variation" as neutral.
    if len(lengths) < 2:
        return 0.5

    std = statistics.pstdev(lengths)  # population std; defined for >= 1 value

    # Map std -> AI-likelihood with a clamped linear interpolation.
    if std <= _LOW_STD:
        return _LOW_SCORE
    if std >= _HIGH_STD:
        return _HIGH_SCORE

    # Linear interpolation between the two anchor points.
    fraction = (std - _LOW_STD) / (_HIGH_STD - _LOW_STD)
    score = _LOW_SCORE + fraction * (_HIGH_SCORE - _LOW_SCORE)
    return score


# --- Band thresholds (see planning.md > Uncertainty Representation) ---
# Applied to a confidence/AI-likelihood score to pick an attribution band.
# AI_THRESHOLD lowered 0.65 -> 0.60 in M4 calibration: because the LLM judge is
# prompted to stay calibrated, genuinely-AI text lands around 0.6-0.7, not 0.9.
AI_THRESHOLD = 0.60     # score >= this  -> "ai"
HUMAN_THRESHOLD = 0.35  # score <= this  -> "human"


def attribution_from_score(score):
    """Map a 0-1 AI-likelihood score to an attribution band."""
    if score >= AI_THRESHOLD:
        return "ai"
    if score <= HUMAN_THRESHOLD:
        return "human"
    return "uncertain"


# --- Confidence scoring (see planning.md > Detection Signals > Combining) ---
# Burstiness down-weighted 0.45 -> 0.30 in M4 calibration: it is a weak, range-
# compressing signal, so the more reliable LLM judge is given the larger weight.
W_BURSTINESS = 0.30  # weight on signal 1 in the blended base score
W_LLM = 0.70         # weight on signal 2


def combine_scores(burstiness, llm):
    """Combine the two signal AI-likelihoods into one confidence value in [0, 1].

    Per planning.md:
        base         = W_BURSTINESS * s1 + W_LLM * s2
        disagreement = |s1 - s2|
        confidence   = 0.5 + (base - 0.5) * (1 - disagreement)

    When the signals agree, confidence ~= base. When they strongly disagree, confidence
    is pulled toward 0.5 (uncertain). The result is mathematically bounded to [0, 1].
    """
    base = W_BURSTINESS * burstiness + W_LLM * llm
    disagreement = abs(burstiness - llm)
    return 0.5 + (base - 0.5) * (1 - disagreement)


def generate_label(confidence):
    """Map a confidence score to the user-facing transparency label text.

    Three variants, by band (see planning.md > Transparency Label Design). The label
    never asserts a verdict and always notes the result can be wrong / appealed.
    """
    band = attribution_from_score(confidence)
    pct_ai = round(confidence * 100)
    pct_human = round((1 - confidence) * 100)

    if band == "ai":
        return (
            f"⚠️ Likely AI-generated. Our automated analysis estimates this content is "
            f"about {pct_ai}% likely to be AI-generated. This is an automated assessment, "
            f"not a certainty, and it can be wrong. If you wrote this yourself, you can "
            f"appeal this result."
        )
    if band == "human":
        return (
            f"✅ Likely human-written. Our automated analysis estimates this content is "
            f"about {pct_human}% likely to be human-written. This is an automated "
            f"estimate, not a guarantee."
        )
    leaning = "AI" if confidence > 0.5 else "human"
    return (
        f"❓ Inconclusive. Our signals were mixed, so we can't confidently say whether "
        f"this content is human- or AI-written (currently leaning {leaning}, but weakly). "
        f"No attribution is being asserted. You may appeal if a definite result is "
        f"recorded against your work."
    )


def score_llm(text):
    """Signal 2: ask a Groq-hosted model to judge AI-likelihood.

    Returns (ai_likelihood, rationale):
      - ai_likelihood: float in [0.0, 1.0]  (0.0 = clearly human, 1.0 = clearly AI)
      - rationale: short string explaining the model's reasoning

    Non-deterministic: called at low temperature to reduce drift, but the same text
    can still yield slightly different results across runs (a known blind spot).
    """
    system = (
        "You are a forensic linguist who assesses whether a passage of text was "
        "written by a human or generated by an AI language model. You know that "
        "detection is genuinely uncertain, so you stay calibrated: you use the full "
        "0.0-1.0 range and avoid overconfidence. Respond with JSON only."
    )
    user = (
        "Assess the following text. Return a JSON object with exactly two keys:\n"
        '  "ai_likelihood": a number from 0.0 (clearly human) to 1.0 (clearly AI)\n'
        '  "rationale": one or two sentences explaining your reasoning\n\n'
        f'TEXT:\n"""\n{text}\n"""'
    )

    resp = _get_client().chat.completions.create(
        model=_GROQ_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
        response_format={"type": "json_object"},
    )

    data = json.loads(resp.choices[0].message.content)
    score = float(data.get("ai_likelihood", 0.5))
    score = max(0.0, min(1.0, score))  # clamp defensively to [0, 1]
    rationale = str(data.get("rationale", "")).strip()
    return score, rationale


if __name__ == "__main__":
    # Quick manual test harness (M3 verification: test the signal directly first).
    samples = {
        "uniform / robotic": (
            "The system processes the data. The system returns a result. "
            "The system logs the outcome. The system waits for input."
        ),
        "bursty / human": (
            "I woke up late. After fumbling for my phone and realizing the alarm had "
            "never gone off, I sprinted out the door without coffee. Chaos. The bus, "
            "predictably, was already pulling away as I rounded the corner."
        ),
        "one sentence": "This is a single sentence with no variation to measure at all.",
    }
    for name, text in samples.items():
        print(f"{name:20s} -> burstiness AI-likelihood = {score_burstiness(text):.3f}")
