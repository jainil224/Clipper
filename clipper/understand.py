"""Understand phase: Gemini audio analysis, Roman Hinglish captions, 1-10 score.

Task 2/3/5/6 wiring:
- reads live trend research + the channel's viral memory before writing metadata
- enforces Roman Hinglish captions (retries once if Devanagari slips through)
- only unlocks the full "viral pack" (description, tags, hashtags, upload tip)
  when the clip scores at/above virality.viral_ready_min_score (default 8)
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .config import get_gemini_api_keys, get_groq_api_keys, get_secret, get_xai_api_keys
from .highlights import CATEGORIES
from .scoring import clip_signals, parse_analysis, rank_clip
from .seo_tags import context_for_prompt as seo_context_for_prompt, get_seo_profile, merge_tags
from .trends import context_for_prompt

logger = logging.getLogger("clipper")

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_RETRYABLE = (
    "429", "quota", "resource_exhausted", "503", "unavailable", "overloaded", "busy", "404", "not_found",
    "getaddrinfo", "connecterror", "connection", "timeout", "timed out", "network", "11001", "dns", "reset", "temporarily",
)
_NETWORK_ERRS = ("getaddrinfo", "connecterror", "connection", "timeout", "timed out", "network", "11001", "dns", "reset")
_KEY_FAILOVER = (
    "401", "403", "api_key_invalid", "api key not valid", "expired",
    "permission_denied", "429", "quota", "resource_exhausted", "503", "unavailable", "overloaded",
)

CORRECTION_PROMPT = """

CORRECTION REQUIRED: your previous captions contained Devanagari characters.
Rewrite the SAME JSON, but every caption "word" must be Roman Hinglish using
Latin letters only (example: "bhai aaj to maza aa gaya"). Do not translate the
meaning and do not change the timings.
"""


def _candidate_flash_models(client: Any, preferred: str = "") -> list[str]:
    """Return ordered list of Flash audio models available to the API key."""
    pref_order = [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.1-flash-lite",
    ]
    if preferred:
        pref_order = [preferred] + [m for m in pref_order if m != preferred]
    try:
        available = []
        for m in client.models.list():
            short = (getattr(m, "name", "") or "").replace("models/", "")
            low = short.lower()
            if "flash" in low and "tts" not in low and "image" not in low and "omni" not in low:
                available.append(short)
        ordered = [p for p in pref_order if p in available]
        for a in available:
            if a not in ordered:
                ordered.append(a)
        if ordered:
            return ordered
    except Exception as exc:
        logger.warning("Could not list Gemini models (%s)", exc)
    return pref_order[:3]


def _has_devanagari(captions: list[dict[str, Any]]) -> bool:
    text = " ".join(str(c.get("word", "")) for c in captions)
    return bool(_DEVANAGARI_RE.search(text))


def _generate_json(client: Any, models: list[str], uploaded: Any, prompt: str) -> dict[str, Any]:
    """Try each Flash model until one returns parseable JSON."""
    last_exc: Exception | None = None
    for model_name in models:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[uploaded, prompt],
                config={"response_mime_type": "application/json"},
            )
            clean_json = re.sub(r",\s*([}\]])", r"\1", resp.text.strip())
            data = json.loads(clean_json)
            if not isinstance(data, dict):
                raise ValueError("Gemini returned JSON that is not an object")
            return data
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            if any(k in msg for k in _RETRYABLE):
                logger.warning("Gemini model %s failed (%s); trying next model...", model_name, str(exc)[:140])
                continue
            raise
    if last_exc:
        raise last_exc
    raise RuntimeError("No Gemini Flash model produced a response.")


def _generate_json_openai_compat(
    endpoint: str,
    api_key: str,
    models: list[str],
    prompt: str,
    provider_name: str,
) -> dict[str, Any]:
    """Call an OpenAI-compatible JSON chat endpoint (Groq or xAI Grok)."""
    last_exc: Exception | None = None
    for model_name in models:
        payload = json.dumps({
            "model": model_name,
            "messages": [
                {"role": "system", "content": "Return ONLY valid JSON matching the requested schema."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.4,
            "response_format": {"type": "json_object"},
        }).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "GTA6Clipper/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed trusted API endpoint
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            content = str(body["choices"][0]["message"]["content"]).strip()
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
            clean_json = re.sub(r",\s*([}\]])", r"\1", content)
            data = json.loads(clean_json)
            if not isinstance(data, dict):
                raise ValueError(f"{provider_name} returned non-object JSON")
            return data
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:180]
            last_exc = RuntimeError(f"{provider_name} {model_name} HTTP {exc.code}: {err_body}")
            logger.warning("%s; trying next model...", last_exc)
        except Exception as exc:
            last_exc = exc
            logger.warning("%s model %s failed (%s); trying next model...", provider_name, model_name, str(exc)[:140])
    if last_exc:
        raise last_exc
    raise RuntimeError(f"No {provider_name} model succeeded.")


def _try_groq_or_grok(prompt: str) -> dict[str, Any] | None:
    """Fallback to Groq (Llama) or xAI Grok if configured when Gemini fails."""
    providers: list[tuple[str, str, list[str], list[str]]] = [
        (
            "Groq",
            "https://api.groq.com/openai/v1/chat/completions",
            get_groq_api_keys(),
            ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        ),
        (
            "Grok (xAI)",
            "https://api.x.ai/v1/chat/completions",
            get_xai_api_keys(),
            ["grok-3-mini-fast", "grok-3-mini", "grok-2-latest"],
        ),
    ]
    for name, endpoint, keys, models in providers:
        for idx, key in enumerate(keys, start=1):
            try:
                logger.info("Trying %s API key #%d fallback...", name, idx)
                data = _generate_json_openai_compat(endpoint, key, models, prompt, name)
                raw_caps = [c for c in data.get("captions", []) if isinstance(c, dict)]
                if _has_devanagari(raw_caps):
                    try:
                        fixed = _generate_json_openai_compat(endpoint, key, models, prompt + CORRECTION_PROMPT, name)
                        if not _has_devanagari([c for c in fixed.get("captions", []) if isinstance(c, dict)]):
                            data = fixed
                    except Exception:
                        pass
                return data
            except Exception as exc:
                logger.warning("%s API key #%d failed (%s)", name, idx, str(exc)[:140])
    return None


def _clean_hashtags(values: Any, game_name: str) -> list[str]:
    tags: list[str] = []
    for item in values or []:
        tag = str(item or "").strip().replace(" ", "")
        if not tag:
            continue
        if not tag.startswith("#"):
            tag = "#" + tag
        if tag.lower() not in {t.lower() for t in tags}:
            tags.append(tag)
    if not tags:
        tags = [f"#{game_name.replace(' ', '')}", "#Shorts"]
    return tags[:8]


def _clean_tags(values: Any, game_name: str) -> list[str]:
    tags: list[str] = []
    for item in values or []:
        tag = str(item or "").strip().lstrip("#").strip()
        if tag and tag.lower() not in {t.lower() for t in tags}:
            tags.append(tag)
    if not tags:
        tags = [game_name, f"{game_name} shorts", f"{game_name} hindi"]
    return tags[:15]

def _fallback_hook_text(category: str, mood: str) -> str:
    cat = (category or "").lower()
    md = (mood or "").lower()
    if cat in ("heist", "card_chori"):
        return "WAIT FOR THE HEIST"
    if cat in ("gunfight", "clutch"):
        return "INSANE CLUTCH MOMENT"
    if cat in ("funny", "fail") or md in ("funny", "fail"):
        return "WAIT FOR THIS FAIL"
    if md == "shock":
        return "YEH KYA HO GAYA?!"
    return "WATCH TILL THE END"


def suggest_best_upload_time(
    category: str,
    mood: str,
    upload_tip: str = "",
    clip: dict[str, Any] | None = None,
) -> str:
    """Return a unique IST posting window for this clip.

    When the clip record is available the deterministic per-clip scheduler in
    ``upload_timing`` is used so two clips never get the same slot. The old
    category/mood fallback is kept for callers that only have strings.
    """
    if clip is not None:
        from .upload_timing import best_time_for_clip

        payload = dict(clip)
        payload.setdefault("category", category)
        payload.setdefault("mood", mood)
        return best_time_for_clip(payload, set())
    m = re.search(r"(\d{1,2}(?::\d{2})?\s*(?:AM|PM)\s*(?:IST)?)", upload_tip or "", re.I)
    cat = (category or "").lower()
    md = (mood or "").lower()
    if m:
        t = m.group(1).strip()
        if "ist" not in t.lower():
            t += " IST"
        return f"{t} (AI-picked peak window)"
    if cat in ("clutch", "gunfight", "heist", "chase", "stunt") or md == "hype":
        return "6:30 PM – 8:30 PM IST (Peak evening gaming Shorts surge)"
    if cat in ("funny", "fail", "rage", "glitch") or md in ("funny", "fail"):
        return "8:30 PM – 10:30 PM IST (Prime night entertainment scroll)"
    if md == "shock":
        return "12:30 PM – 2:30 PM IST (Lunch-break discovery peak)"
    return "6:30 PM – 8:30 PM IST (Daily high-retention gaming window)"


def analyze_with_gemini(
    wav_path: Path,
    words: list[dict[str, Any]],
    cfg: dict[str, Any],
    score_bonus: int = 0,
    category: str = "other",
    category_label: str = "Other",
    category_confidence: float = 0.0,
    memory_context: str = "",
    trend: dict[str, Any] | None = None,
    comment_context: str = "",
) -> dict[str, Any]:
    """Send clip audio + Whisper timings + trend/memory context to Gemini.

    Retries with the configured backoff (3, 6, 12, 20, 30 minutes) and never
    falls back to raw speech-to-text. Returns the clip metadata contract that
    the pipeline stores, including the gated viral pack for 8+/10 clips.
    """
    api_keys = get_gemini_api_keys()
    has_alt_keys = bool(get_groq_api_keys() or get_xai_api_keys())
    if not api_keys and not has_alt_keys:
        raise RuntimeError("GEMINI_API_KEY (or GROQ_API_KEY / GROK_API_KEY) is missing in .env")

    from google import genai  # type: ignore

    stream_cfg = cfg.get("stream", {})
    game_name = stream_cfg.get("game_name", "GTA 6")
    language = stream_cfg.get("language", "Hindi and English (Hinglish)")
    channel_url = stream_cfg.get("youtube_channel_url", "")
    viral_min = max(1, min(10, int(cfg.get("virality", {}).get("viral_ready_min_score", 8))))

    compact_words = [{"w": w["word"], "s": w["start"], "e": w["end"]} for w in words[:400]]
    trend_text = context_for_prompt(trend or {}, max_chars=1600)
    seo_profile = get_seo_profile(game_name, cfg)
    seo_text = seo_context_for_prompt(seo_profile, max_chars=1100)
    category_line = str(category_label or category or "Other").strip()
    category_options = ", ".join(CATEGORIES.keys())
    comment_block = ""
    if comment_context.strip():
        comment_block = (
            "\nCOMMENT / CHAT SIGNAL (viewers already reacted to this moment):\n"
            + comment_context.strip()[:500]
            + "\n"
        )

    prompt = f"""You are the viral YouTube Shorts strategist for a Hinglish gaming creator.
LISTEN carefully to the attached audio clip and follow every rule.

CONTEXT
- Game: {game_name}. ALWAYS write "{game_name}" in titles, never guess another game (never GTA 5).
- Spoken language: {language}. Captions must be Roman Hinglish (Latin letters only).
- Creator channel: {channel_url or "gaming channel"}.
- Detected clip type: {category_line}. Build the title, description and energy around this moment type.
- Whisper word timings (seconds): {json.dumps(compact_words, ensure_ascii=False)}
{comment_block}
{trend_text}

{seo_text}

{memory_context}

HARD RULES
1. Caption script: Roman Hinglish ONLY. NEVER use Devanagari characters. Keep the creator's real words and slang.
   Good example: "bhai aaj to full lobby carry ho gayi".
2. Identify the speaker of every line: "me" (creator), "friend", or "game" (NPC / game character).
   DROP all "game" character lines from captions completely.
3. Match captions to the Whisper word timings exactly. Do not invent timings.
4. Titles & Captions: learn from the live trend research and top trending Shorts above — understand WHY they go viral (hook style, action, pacing) and weave their trending keywords/tags naturally into your title, description, and SEO tags without copying any title word-for-word.
5. ANALYSE FIRST, THEN RATE. Never start from a score. Read the clip, then fill "analysis":
   - what_happens: one factual sentence (what actually occurs in this clip).
   - hook: first 2 seconds - would a scrolling viewer stop? 1 = dead air, 10 = instant stop-scroll.
   - payoff: does the moment deliver something worth the watch (win, fail, theft, rage, twist)?
   - energy: voice intensity and pace compared with normal commentary.
   - uniqueness: is this a moment every GTA creator posts, or something rare?
   - retention: would a viewer watch to the end and rewatch?
   - weakness: the single biggest reason this clip could flop.
   - best_moment_seconds: timestamp (seconds inside this clip) of the strongest beat.
6. Rate honestly and SPECIFICALLY. MOST clips are 3-6. A 7 is good, an 8 is rare, 9-10 is exceptional.
   Score 8+ ONLY if hook >= 7 AND payoff >= 7 AND you would bet your own money on it.
   DO NOT COLLAPSE: never give every clip the same subscores or the same score. Rate each clip
   independently by what you actually hear. If two clips differ in hook, energy or payoff their
   numbers MUST differ. Using 5/6/7 for everything is a FAILED analysis. Use 1-3 for dead air or
   filler and 9-10 for genuinely exceptional moments.
   Loud audio alone is not a high score. Normal driving, small talk, filler, or a quiet kill = 1-4.
7. Pick the single best clip type from this list: {category_options}.
8. If (and only if) your honest rating is {viral_min} or higher, also write one practical upload_tip:
   best posting time (IST), a pinned-comment idea, and short on-screen text for the first second.
   If it is below {viral_min}, set upload_tip to "".

9. SEO tags: reuse the proven tag phrases and trending Shorts keywords above (they come from high-view videos of this exact game).
   Keep 6-10 tags total. 3-5 must be proven/trending phrases from those lists, the rest must describe THIS clip.

Tasks: produce clean captions, a punchy title, a 3-5 word uppercase hook_text for the first 2 seconds (never spoil the ending, e.g. "WAIT FOR THE ENDING"), a 2-3 line description with a hook AND 3-5 trending viral hashtags at the end, 3-6 hashtags with #,
6-10 YouTube SEO tags without #, a mood, the analysis block, the category, best_upload_time (best IST time window to post this clip), and the upload_tip.

Return ONLY valid JSON with this exact schema:
{{
  "title": "string",
  "hook_text": "string (3-5 uppercase words, max 36 chars)",
  "description": "string (include 3-5 viral #hashtags at the end)",
  "hashtags": ["#tag1", "#tag2"],
  "tags": ["gta 6", "gta 6 hindi", "gaming shorts"],
  "mood": "funny|hype|fail|shock|wholesome",
  "category": "{category_options.replace(', ', '|')}",
  "best_upload_time": "6:30 PM - 8:30 PM IST",
  "analysis": {{
    "what_happens": "string",
    "hook": 1,
    "payoff": 1,
    "energy": 1,
    "uniqueness": 1,
    "retention": 1,
    "best_moment_seconds": 0.0,
    "weakness": "string"
  }},
  "score": 1,
  "reason": "short one-line reason why this can (or cannot) go viral",
  "upload_tip": "string, empty when score is below {viral_min}",
  "captions": [
    {{"word": "string", "start": 0.0, "end": 0.2, "speaker": "me|friend"}}
  ]
}}"""

    retry_mins = cfg.get("gemini", {}).get("retry_delays_minutes", [3, 6, 12, 20, 30])
    attempts = [0] + list(retry_mins)
    preferred_model = cfg.get("gemini", {}).get("model", "")

    data: dict[str, Any] | None = None
    last_exc: Exception | None = None
    for idx, wait_min in enumerate(attempts):
        if wait_min > 0:
            logger.warning("All Gemini keys/models busy or rate-limited. Waiting %d min before retry %d...", wait_min, idx)
            time.sleep(wait_min * 60)

        for key_idx, api_key in enumerate(api_keys, start=1):
            client = genai.Client(api_key=api_key)
            uploaded = None
            try:
                models_to_try = _candidate_flash_models(client, preferred_model)
                uploaded = client.files.upload(file=str(wav_path))
                data = _generate_json(client, models_to_try, uploaded, prompt)

                # Task 3: if the model slips into Devanagari, force one Roman Hinglish rewrite.
                raw_captions = [c for c in data.get("captions", []) if isinstance(c, dict)]
                if _has_devanagari(raw_captions):
                    logger.info("Captions contained Devanagari; requesting Roman Hinglish rewrite...")
                    try:
                        fixed = _generate_json(client, models_to_try, uploaded, prompt + CORRECTION_PROMPT)
                        fixed_caps = [c for c in fixed.get("captions", []) if isinstance(c, dict)]
                        if not _has_devanagari(fixed_caps):
                            data = fixed
                    except Exception as exc:
                        logger.warning("Roman Hinglish rewrite failed (%s); keeping first captions.", str(exc)[:140])
                break
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if any(k in msg for k in _NETWORK_ERRS):
                    logger.warning("Network/DNS glitch on Gemini key #%d (%s); pausing 2s...", key_idx, str(exc)[:140])
                    time.sleep(2.0)
                    if key_idx < len(api_keys):
                        continue
                    break
                if key_idx < len(api_keys) and any(k in msg for k in _KEY_FAILOVER):
                    logger.warning(
                        "Gemini API key #%d failed (%s); switching to API key #%d...",
                        key_idx, str(exc)[:140], key_idx + 1,
                    )
                    continue
                if key_idx < len(api_keys):
                    logger.warning(
                        "Gemini API key #%d error (%s); trying API key #%d...",
                        key_idx, str(exc)[:140], key_idx + 1,
                    )
                    continue
                break
            finally:
                if uploaded is not None:
                    try:
                        client.files.delete(name=uploaded.name)
                    except Exception:
                        pass

        if data is not None:
            break
        if has_alt_keys:
            data = _try_groq_or_grok(prompt)
            if data is not None:
                break
        if last_exc is not None:
            msg = str(last_exc).lower()
            if any(k in msg for k in _RETRYABLE) and idx < len(attempts) - 1:
                continue
            raise last_exc

    if data is None:
        raise last_exc or RuntimeError("Gemini failed after all API keys and retries.")

    try:

        captions: list[dict[str, Any]] = []
        for item in data.get("captions", []):
            if not isinstance(item, dict):
                continue
            speaker = str(item.get("speaker", "me") or "me").lower()
            if speaker == "game":
                continue
            word = str(item.get("word", "")).strip()
            if not word:
                continue
            try:
                start = round(max(0.0, float(item.get("start", 0.0))), 3)
                end = round(max(start + 0.08, float(item.get("end", start + 0.2))), 3)
            except (TypeError, ValueError):
                continue
            captions.append({"word": word, "start": start, "end": end, "speaker": speaker})

        if not captions:
            captions = [
                {
                    "word": str(w.get("word", "")),
                    "start": round(float(w.get("start", 0.0)), 3),
                    "end": round(float(w.get("end", 0.0)), 3),
                    "speaker": "me",
                }
                for w in words
                if str(w.get("word", "")).strip()
            ]

        # Rank = Gemini rubric + measured clip signals, hard-gated so 8+ stays rare.
        analysis = parse_analysis(data.get("analysis"))
        if not analysis.get("what_happens"):
            analysis["what_happens"] = str(data.get("reason", "")).strip()[:300]
        analysis["model_score"] = max(1, min(10, int(float(data.get("score", 1) or 1))))

        clip_span = 0.0
        if captions:
            try:
                clip_span = float(captions[-1]["end"]) - float(captions[0]["start"])
            except (KeyError, TypeError, ValueError):
                clip_span = 0.0
        if clip_span <= 0:
            clip_span = float(len(words)) * 0.35 or 1.0

        signals = clip_signals(
            words=captions or words,
            duration=clip_span,
            category_confidence=float(category_confidence),
            trigger_types=(),
            comment_text=comment_context,
            score_bonus=1 if int(score_bonus) > 0 else 0,
        )
        ranked = rank_clip(analysis, signals, cfg)
        final_score = int(ranked["score"])
        analysis["model_score_note"] = (
            f"model said {analysis['model_score']}/10, rubric+signals ranked {final_score}/10"
            if analysis["model_score"] != final_score
            else f"model and rubric agree at {final_score}/10"
        )

        ai_category = str(data.get("category", "")).strip().lower()
        chosen_category = category if category in CATEGORIES else "other"
        if ai_category in CATEGORIES and (ai_category != "other" or chosen_category == "other"):
            chosen_category = ai_category
        chosen_label = str(CATEGORIES.get(chosen_category, {}).get("label", "Other"))

        title = str(data.get("title", "")).strip() or f"{game_name} {chosen_label} Moment"
        title = title[:100]
        description = str(data.get("description", "")).strip()[:4900]
        hashtags = _clean_hashtags(data.get("hashtags"), game_name)
        trend_kws = [str(k).strip() for k in (trend or {}).get("trending_keywords", [])[:6] if str(k).strip()]
        raw_tags = _clean_tags(data.get("tags"), game_name)
        for kw in trend_kws:
            if kw.lower() not in [t.lower() for t in raw_tags]:
                raw_tags.append(kw)
        tags = merge_tags(raw_tags, seo_profile, limit=15)
        mood = str(data.get("mood", "hype")).strip().lower()
        if mood not in ("funny", "hype", "fail", "shock", "wholesome"):
            mood = "hype"
        raw_hook = re.sub(r"[{}#\r\n]+", " ", str(data.get("hook_text", "") or "")).strip()
        raw_hook = re.sub(r"\s+", " ", raw_hook).upper()[:36]
        hook_text = raw_hook or _fallback_hook_text(chosen_category, mood)
        reason = str(data.get("reason", "")).strip()
        if ranked.get("gate_reason"):
            reason = f"{reason} (ranked down: {ranked['gate_reason']})".strip()
        upload_tip = str(data.get("upload_tip", "")).strip() if final_score >= viral_min else ""
        ai_time = str(data.get("best_upload_time", "")).strip()
        from .upload_timing import start_minutes

        best_upload_time = (
            ai_time
            if ai_time and start_minutes(ai_time) is not None
            else suggest_best_upload_time(chosen_category, mood, upload_tip)
        )
        unlocked = final_score >= viral_min

        if unlocked:
            # Ensure trending/viral hashtags are present directly in the description.
            trend_hash = [str(h) for h in (trend or {}).get("trending_hashtags", []) if str(h).startswith("#")]
            desc_tags = list(dict.fromkeys(hashtags + trend_hash))[:6]
            if desc_tags and "#" not in description:
                description = f"{description}\n\n{' '.join(desc_tags)}".strip()[:4900]
        else:
            # Task 5: the viral pack stays locked below the threshold.
            description = ""
            hashtags = []
            tags = []
            upload_tip = ""

        pack: dict[str, Any] | None = None
        if unlocked:
            pack = {
                "title": title,
                "hook_text": hook_text,
                "description": description,
                "hashtags": hashtags,
                "tags": tags,
                "upload_tip": upload_tip,
                "best_upload_time": best_upload_time,
                "why_viral": reason,
                "category": chosen_category,
                "category_label": chosen_label,
                "trend_hashtags": list((trend or {}).get("trending_hashtags", [])[:10]),
                "trend_keywords": list((trend or {}).get("trending_keywords", [])[:10]),
                "trend_fetched_at": str((trend or {}).get("fetched_at", "")),
                "trend_offline": bool((trend or {}).get("offline", False)),
                "seo_tags_used": tags,
                "seo_tags_source": str(seo_profile.get("fetched_at", "")),
                "min_score": viral_min,
            }

        return {
            "title": title,
            "description": description,
            "hashtags": hashtags,
            "tags": tags,
            "mood": mood,
            "score": final_score,
            "reason": reason,
            "captions": captions,
            "analysis": analysis,
            "viral_index": ranked["viral_index"],
            "rubric_score": ranked["rubric_score"],
            "signal_score": ranked["signal_score"],
            "signals": ranked["signals"],
            "rank_note": ranked["rank_note"],
            "model_score": analysis["model_score"],
            "category": chosen_category,
            "category_label": chosen_label,
            "viral_locked": not unlocked,
            "viral_pack": pack,
            "hook_text": hook_text,
            "upload_tip": upload_tip,
            "best_upload_time": best_upload_time,
            "trend_fetched_at": str((trend or {}).get("fetched_at", "")),
            "trend_hashtags": list((trend or {}).get("trending_hashtags", [])[:10]),
            "trend_offline": bool((trend or {}).get("offline", False)),
            "seo_tags": tags,
            "seo_tags_fetched_at": str(seo_profile.get("fetched_at", "")),
            "seo_tags_offline": bool(seo_profile.get("offline", False)),
        }
    finally:
        pass