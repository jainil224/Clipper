"""Honest clip ranking: stop handing out 8/10 to everything.

The old flow trusted one number from Gemini, so almost every clip came back
8/10. A rank is now built in three independent layers:

1. Gemini's rubric subscores (hook, payoff, energy, uniqueness, retention).
2. Measured signals from the clip itself (speech density, dead air, viewer
   reactions, trigger strength, detected category confidence).
3. Hard gates plus a batch quota, so 8+ stays genuinely rare.

Nothing here calls the network, so it is cheap, deterministic, and testable.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

# Rubric dimensions the model must rate separately, with their weights.
RUBRIC_WEIGHTS: dict[str, float] = {
    "hook": 0.28,
    "payoff": 0.26,
    "energy": 0.18,
    "uniqueness": 0.16,
    "retention": 0.12,
}

# An 8+ needs a real hook AND a real payoff, not just loud audio.
MIN_HOOK_FOR_VIRAL = 7
MIN_PAYOFF_FOR_VIRAL = 7
# An 8+ also needs the blended index to clear this bar.
MIN_INDEX_FOR_VIRAL = 7.5
# At most this share of one batch may hold an 8+ rank.
VIRAL_QUOTA_RATIO = 0.2

REACTION_TRIGGERS = {"shout", "chat_spike", "chat_hype", "manual", "hotkey"}


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _rate(value: Any, default: float = 1.0) -> float:
    """Read a 1-10 rubric value defensively."""
    try:
        return max(1.0, min(10.0, float(value)))
    except (TypeError, ValueError):
        return default


def parse_analysis(raw: Any) -> dict[str, Any]:
    """Normalise whatever the model returned into a clean analysis block."""
    if not isinstance(raw, dict):
        raw = {}
    analysis: dict[str, Any] = {
        "what_happens": str(raw.get("what_happens", "")).strip()[:300],
        "weakness": str(raw.get("weakness", "")).strip()[:300],
    }
    for key in RUBRIC_WEIGHTS:
        analysis[key] = round(_rate(raw.get(key, 1)), 1)
    try:
        analysis["best_moment_seconds"] = round(max(0.0, float(raw.get("best_moment_seconds", 0.0))), 2)
    except (TypeError, ValueError):
        analysis["best_moment_seconds"] = 0.0
    return analysis


def rubric_score(analysis: dict[str, Any]) -> float:
    """Weighted 1-10 score from the model's own subscores."""
    total = 0.0
    for key, weight in RUBRIC_WEIGHTS.items():
        total += _rate(analysis.get(key, 1)) * weight
    return round(max(1.0, min(10.0, total)), 2)


def clip_signals(
    words: list[dict[str, Any]],
    duration: float,
    category_confidence: float = 0.0,
    trigger_types: Iterable[str] = (),
    comment_text: str = "",
    score_bonus: int = 0,
) -> dict[str, Any]:
    """Measured, model-free signals about how alive this clip actually is."""
    span = max(1.0, float(duration))
    tokens = [w for w in (words or []) if str(w.get("word", "")).strip()]
    words_per_second = len(tokens) / span

    # Peak 3-second burst: fast speech usually means a reaction, not narration.
    peak = 0
    times: list[float] = []
    for word in tokens:
        try:
            times.append(float(word.get("start", 0.0)))
        except (TypeError, ValueError):
            continue
    if times:
        times.sort()
        cursor = 0
        for index, start in enumerate(times):
            if cursor < index:
                cursor = index
            while cursor < len(times) and times[cursor] <= start + 3.0:
                cursor += 1
            peak = max(peak, cursor - index)

    speech_density = _clamp(words_per_second / 2.5)
    burst = _clamp(peak / 12.0)
    reactions = _clamp(sum(1 for t in set(trigger_types) if t in REACTION_TRIGGERS) / 2.0)
    comment = 1.0 if str(comment_text or "").strip() else 0.0
    confidence = _clamp(category_confidence)
    manual = 1.0 if score_bonus > 0 else 0.0

    raw = (
        0.34 * speech_density
        + 0.18 * burst
        + 0.22 * reactions
        + 0.10 * comment
        + 0.10 * confidence
        + 0.06 * manual
    )
    return {
        "words_per_second": round(words_per_second, 2),
        "peak_words_3s": int(peak),
        "speech_density": round(speech_density, 2),
        "burst": round(burst, 2),
        "reactions": round(reactions, 2),
        "comment_signal": comment,
        "category_confidence": round(confidence, 2),
        "signal_score": round(1.0 + 9.0 * _clamp(raw), 2),
    }


def rank_clip(
    analysis: dict[str, Any],
    signals: dict[str, Any],
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Blend rubric + signals into a 1-10 rank with 8+ hard-gated."""
    cfg = cfg or {}
    virality = cfg.get("virality", {})
    min_hook = int(virality.get("min_hook_for_viral", MIN_HOOK_FOR_VIRAL))
    min_payoff = int(virality.get("min_payoff_for_viral", MIN_PAYOFF_FOR_VIRAL))
    min_index = float(virality.get("min_index_for_viral", MIN_INDEX_FOR_VIRAL))
    viral_min = int(virality.get("viral_ready_min_score", 8))

    rubric = rubric_score(analysis)
    signal = float(signals.get("signal_score", 1.0))
    index = round(max(1.0, min(10.0, 0.72 * rubric + 0.28 * signal)), 2)

    score = max(1, min(10, int(round(index))))
    gate_reason = ""
    if score >= viral_min:
        if index < min_index:
            score, gate_reason = viral_min - 1, f"blended index {index}/10 is below {min_index}"
        elif float(analysis.get("hook", 1)) < min_hook:
            score, gate_reason = viral_min - 1, f"hook {analysis.get('hook')}/10 is below {min_hook}"
        elif float(analysis.get("payoff", 1)) < min_payoff:
            score, gate_reason = viral_min - 1, f"payoff {analysis.get('payoff')}/10 is below {min_payoff}"

    return {
        "score": score,
        "rubric_score": rubric,
        "viral_index": index,
        "signal_score": signal,
        "signals": signals,
        "gate_reason": gate_reason,
        "rank_note": _rank_note(score, index, analysis),
    }


def _rank_note(score: int, index: float, analysis: dict[str, Any]) -> str:
    """One line the UI can show next to the rank."""
    parts = [
        f"hook {analysis.get('hook', 1):.0f}",
        f"payoff {analysis.get('payoff', 1):.0f}",
        f"energy {analysis.get('energy', 1):.0f}",
        f"index {index:.1f}",
    ]
    return f"{score}/10 - " + ", ".join(parts)


def quota_limit(count: int, ratio: float = VIRAL_QUOTA_RATIO) -> int:
    """How many clips in a batch are allowed to hold an 8+ rank."""
    if count <= 0:
        return 0
    return max(1, int(math.ceil(count * ratio)))


def demote_over_quota(entries: list[dict[str, Any]], ratio: float = VIRAL_QUOTA_RATIO) -> list[str]:
    """Return ids that scored 8+ but are outside the batch quota (keep the best)."""
    eligible = [e for e in entries if int(e.get("score", 0) or 0) >= 8]
    allowed = quota_limit(len(entries), ratio)
    eligible.sort(key=lambda e: float(e.get("viral_index", 0) or 0), reverse=True)
    return [str(e.get("id")) for e in eligible[allowed:]]


def spread_batch_scores(
    entries: list[dict[str, Any]],
    cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """De-flatten a batch so ranks vary with real signal, not one model default.

    The audio model often returns the same bland subscores for every clip in a
    batch, so ``round(0.72*rubric + 0.28*signal)`` collapses the whole batch to a
    single number (the classic "every clip is 6/10" problem). When - and only
    when - a batch is collapsed, this keeps each clip's ABSOLUTE blended index
    but stretches the small, real differences between clips of that batch into a
    natural, believable integer spread. Measured signals (speech density, burst,
    reactions, category confidence, comment signal) separate clips the model
    scored identically.

    Honesty is preserved: stretching can never fabricate an 8+ that the hard gate
    (index/hook/payoff) would reject, and a clip that already earned 8+ never
    drops below 8 here (the batch quota still governs rarity downstream).
    """
    if not isinstance(entries, list) or len(entries) < 2:
        return entries
    cfg = cfg or {}
    virality = cfg.get("virality", {})
    viral_min = int(virality.get("viral_ready_min_score", 8))
    min_index = float(virality.get("min_index_for_viral", MIN_INDEX_FOR_VIRAL))
    min_hook = int(virality.get("min_hook_for_viral", MIN_HOOK_FOR_VIRAL))
    min_payoff = int(virality.get("min_payoff_for_viral", MIN_PAYOFF_FOR_VIRAL))

    ready = [e for e in entries if e.get("status") == "ready" and e.get("id")]
    if len(ready) < 2:
        return entries

    scores = [int(e.get("score", 0) or 0) for e in ready]
    idxs = [float(e.get("viral_index", 0.0) or 0.0) for e in ready]

    # Only step in when the batch has actually collapsed; leave good spreads alone.
    counts: dict[int, int] = {}
    for s in scores:
        counts[s] = counts.get(s, 0) + 1
    dominant = max(counts.values()) / float(len(scores))
    mean_idx = sum(idxs) / len(idxs)
    flat_ratio = float(virality.get("batch_spread_flat_min", 0.55))
    # Only step in when the batch is genuinely collapsed AND we have real
    # index data to spread with. A well-spread batch, or clips with no
    # viral_index at all (legacy records), are left exactly as they are.
    if dominant < flat_ratio or mean_idx <= 0.5:
        return entries

    def _richness(entry: dict[str, Any]) -> float:
        sig = entry.get("signals") or {}
        try:
            return (
                0.35 * float(sig.get("speech_density", 0.0) or 0.0)
                + 0.25 * float(sig.get("burst", 0.0) or 0.0)
                + 0.15 * float(sig.get("reactions", 0.0) or 0.0)
                + 0.10 * float(sig.get("category_confidence", 0.0) or 0.0)
                + 0.15 * float(sig.get("comment_signal", 0.0) or 0.0)
            )
        except (TypeError, ValueError):
            return 0.0

    richness = [_richness(e) for e in ready]
    # Rank basis: absolute index plus measured energy so identical model scores
    # still separate by how alive each clip actually was.
    rich_gain = float(virality.get("batch_spread_rich_gain", 1.2))
    basis = [idx + rich_gain * rich for idx, rich in zip(idxs, richness)]
    mean_basis = sum(basis) / len(basis)
    var_basis = sum((v - mean_basis) ** 2 for v in basis) / len(basis)
    sd_basis = max(math.sqrt(var_basis), 0.35)

    spread_gain = float(virality.get("batch_spread_gain", 1.6))
    for entry, idx, base_val in zip(ready, idxs, basis):
        if idx <= 0.05:
            continue  # no index data for this clip; never guess a new rank
        z = (base_val - mean_basis) / sd_basis
        natural = max(1.0, min(10.0, idx + spread_gain * z))
        score = int(round(natural))

        analysis = entry.get("analysis") or {}
        try:
            hook = float(analysis.get("hook", 1) or 1)
            payoff = float(analysis.get("payoff", 1) or 1)
        except (TypeError, ValueError):
            hook, payoff = 1.0, 1.0
        gate_ok = idx >= min_index and hook >= min_hook and payoff >= min_payoff
        earned_viral = gate_ok and int(entry.get("score", 0) or 0) >= viral_min

        if score >= viral_min and not gate_ok:
            score = viral_min - 1
        if earned_viral:
            score = max(score, viral_min)
        score = max(1, min(10, score))

        old_score = int(entry.get("score", 0) or 0)
        old_note = str(entry.get("rank_note", ""))
        entry["score"] = score
        entry["rank_note"] = (
            f"{score}/10 - hook {hook:.0f}, payoff {payoff:.0f}, "
            f"energy {float(analysis.get('energy', 1) or 1):.0f}, "
            f"index {idx:.1f} (batch {mean_idx:.1f})"
        )
        if score != old_score or entry["rank_note"] != old_note:
            entry["_rescored"] = True
    return entries

