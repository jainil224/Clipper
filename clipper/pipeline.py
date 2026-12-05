"""End-to-end clip processing pipeline for live moments and old stream recordings.

Task 1: candidate count is derived from video length via highlights.plan_clip_count.
Task 2/4/6: trend research + viral memory are loaded before metadata is written.
Task 5: only 8+/10 clips unlock the full viral pack and auto-upload.
Task 8: every clip is classified into a highlight category before rendering.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import upload_status
from .config import RAW_DIR, ensure_dirs
from .cut import render_short
from .highlights import (
    CATEGORIES,
    category_prior_bonus,
    classify_clip,
    classify_text,
    plan_clip_count,
    plan_upload_count,
    target_duration_bounds,
)
from .listen import transcribe_clip
from .obs_client import OBSBridge
from .remember import capture_from_obs, probe_duration
from .scoring import demote_over_quota, spread_batch_scores
from .store import cover_path_for, create_clip, get_clip, list_clips, mark_uploaded, update_clip
from .teaser import plan_teaser
from .titles import unique_title_for
from .trends import get_trending_context
from .upload_timing import best_time_for_clip, used_minutes
from .understand import analyze_with_gemini
from .viral_memory import build_memory_context, category_priors, learn_clip
from .youtube_upload import upload_private_short

logger = logging.getLogger("clipper")


_DEFAULT_FACECAM = Path(__file__).resolve().parent.parent / "data" / "facecam_default.json"


def _saved_facecam_zoom() -> float:
    """Reuse the zoom the creator saved in the facecam editor (Task 7)."""
    if not _DEFAULT_FACECAM.exists():
        return 1.0
    try:
        saved = json.loads(_DEFAULT_FACECAM.read_text(encoding="utf-8"))
        return max(1.0, min(2.5, float(saved.get("facecam_zoom", 1.0) or 1.0)))
    except Exception:
        return 1.0


def tighten_loop_bounds(
    captions: list[dict[str, Any]],
    trim_start: float,
    trim_end: float,
    min_duration: float = 10.0,
) -> tuple[float, float]:
    """Snap trim_start/trim_end tightly around spoken words to eliminate dead-air loop gaps."""
    ts = float(trim_start)
    te = float(trim_end)
    if not captions or te <= ts:
        return ts, te
    starts = [float(c["start"]) for c in captions if "start" in c]
    ends = [float(c["end"]) for c in captions if "end" in c]
    if not starts or not ends:
        return ts, te
    new_start = max(ts, min(starts) - 0.12)
    new_end = min(te, max(ends) + 0.18)
    if new_end - new_start < min_duration:
        return ts, te
    return round(new_start, 2), round(new_end, 2)


def tighten_trim_to_sweet_spot(
    trim_start: float,
    trim_end: float,
    best_moment_seconds: float,
    words: list[dict[str, Any]],
    category: str,
    mood: str,
    cfg: dict[str, Any],
) -> tuple[float, float, str]:
    """Tighten clip trim to category/mood sweet-spot duration without splitting spoken words."""
    min_d, max_d, pacing = target_duration_bounds(category, mood, cfg)
    cur_dur = float(trim_end) - float(trim_start)
    if cur_dur <= 0 or cur_dur <= max_d:
        return float(trim_start), float(trim_end), pacing

    peak_rel = float(best_moment_seconds or 0.0)
    if peak_rel <= 0.5 or peak_rel >= cur_dur:
        peak_rel = cur_dur * 0.65
    peak_abs = float(trim_start) + peak_rel

    new_start = max(float(trim_start), peak_abs - max_d * 0.65)
    new_end = min(float(trim_end), new_start + max_d)
    if new_end - new_start < max_d:
        new_start = max(float(trim_start), new_end - max_d)

    if new_end - new_start < min_d:
        new_end = min(float(trim_end), new_start + min_d)

    if words:
        for w in words:
            ws = float(w.get("start", 0.0))
            we = float(w.get("end", 0.0))
            if ws < new_start < we:
                new_start = max(float(trim_start), ws - 0.12)
            if ws < new_end < we:
                new_end = min(float(trim_end), we + 0.15)

    return round(new_start, 2), round(new_end, 2), pacing


def process_raw_clip(
    clip_id: str,
    raw_path: Path,
    cfg: dict[str, Any],
    obs: OBSBridge | None = None,
    score_bonus: int = 0,
    auto_upload: bool = True,
    trigger_types: list[str] | None = None,
    comment_context: str = "",
) -> dict[str, Any]:
    """Run Listen -> Classify -> Understand -> Cut -> Post on a raw video file."""
    try:
        update_clip(clip_id, {"status": "listening", "raw_path": str(raw_path)})
        duration = probe_duration(raw_path)
        listen_res = transcribe_clip(raw_path, cfg, duration)
        wav_path = Path(listen_res["wav_path"])
        trim_start = float(listen_res["trim_start"])
        trim_end = float(listen_res["trim_end"])
        words = listen_res["words"]

        trigger_types = trigger_types or []
        classification = classify_clip(words, trigger_types, comment_context)
        update_clip(
            clip_id,
            {
                "status": "understanding",
                "trim_start": trim_start,
                "trim_end": trim_end,
                "wav_path": str(wav_path),
                "category": classification["category"],
                "category_label": classification["category_label"],
                "category_tags": classification["category_tags"],
                "trigger_source": trigger_types[0] if trigger_types else "clip",
            },
        )

        memory_context = build_memory_context()
        game_name = cfg.get("stream", {}).get("game_name", "GTA 6")
        trend = get_trending_context(game_name, cfg)
        ai_res = analyze_with_gemini(
            wav_path,
            words,
            cfg,
            score_bonus=score_bonus,
            category=classification["category"],
            category_label=classification["category_label"],
            category_confidence=float(classification.get("confidence", 0.0) or 0.0),
            memory_context=memory_context,
            trend=trend,
            comment_context=comment_context,
        )

        # Task 4: no two clips may share the same title skeleton.
        # Task 3: every clip gets its own IST upload slot.
        current = get_clip(clip_id) or {}
        other_clips = [c for c in list_clips() if str(c.get("id") or "") != str(clip_id)]
        unique_title = unique_title_for(
            {
                **current,
                "id": clip_id,
                "title": ai_res["title"],
                "category": ai_res.get("category", classification["category"]),
                "mood": ai_res.get("mood", "hype"),
                "score": ai_res.get("score", 0),
            },
            [str(c.get("title") or "") for c in other_clips],
            cfg,
        )
        clip_time = best_time_for_clip(
            {
                **current,
                "id": clip_id,
                "category": ai_res.get("category", classification["category"]),
                "mood": ai_res.get("mood", "hype"),
                "score": ai_res.get("score", 0),
            },
            used_minutes(other_clips),
            prefer_stored=False,
        )
        # Keep the generated viral pack in step with the final title and slot.
        if isinstance(ai_res.get("viral_pack"), dict):
            ai_res["viral_pack"]["title"] = unique_title
            ai_res["viral_pack"]["best_upload_time"] = clip_time

        update_clip(
            clip_id,
            {
                "status": "rendering",
                "title": unique_title,
                "best_upload_time": clip_time,
                "description": ai_res.get("description", ""),
                "hashtags": ai_res.get("hashtags", []),
                "tags": ai_res.get("tags", []),
                "mood": ai_res.get("mood", "hype"),
                "score": ai_res["score"],
                "reason": ai_res.get("reason", ""),
                "captions": ai_res.get("captions", []),
                "category": ai_res.get("category", classification["category"]),
                "category_label": ai_res.get("category_label", classification["category_label"]),
                "viral_pack": ai_res.get("viral_pack"),
                "viral_locked": bool(ai_res.get("viral_locked", True)),
                "analysis": ai_res.get("analysis"),
                "viral_index": float(ai_res.get("viral_index", 0) or 0),
                "rubric_score": float(ai_res.get("rubric_score", 0) or 0),
                "signal_score": float(ai_res.get("signal_score", 0) or 0),
                "signals": ai_res.get("signals"),
                "rank_note": ai_res.get("rank_note", ""),
                "model_score": int(ai_res.get("model_score", ai_res.get("score", 0)) or 0),
                "hook_text": ai_res.get("hook_text", ""),
                "upload_tip": ai_res.get("upload_tip", ""),
                "trend_fetched_at": ai_res.get("trend_fetched_at", ""),
                "trend_hashtags": ai_res.get("trend_hashtags", []),
                "trend_offline": bool(ai_res.get("trend_offline", False)),
                "seo_tags": ai_res.get("seo_tags", []),
                "seo_tags_fetched_at": ai_res.get("seo_tags_fetched_at", ""),
                "seo_tags_offline": bool(ai_res.get("seo_tags_offline", False)),
            },
        )

        best_s = float((ai_res.get("analysis") or {}).get("best_moment_seconds") or 0.0)
        final_cat = ai_res.get("category", classification["category"])
        final_mood = ai_res.get("mood", "hype")
        trim_start, trim_end, length_style = tighten_trim_to_sweet_spot(
            trim_start, trim_end, best_s, words, final_cat, final_mood, cfg
        )
        r_cfg = cfg.get("render", {})
        use_loop = bool(r_cfg.get("seamless_loop", True))
        if use_loop and bool(r_cfg.get("loop_tail_silence_trim", True)):
            trim_start, trim_end = tighten_loop_bounds(
                ai_res.get("captions", []), trim_start, trim_end
            )
        teaser = plan_teaser(
            raw_path,
            ai_res.get("captions", []),
            trim_start,
            trim_end,
            cfg,
        )
        facecam = obs.get_facecam_bounds() if obs else None
        facecam_zoom = _saved_facecam_zoom()
        out_path, look_id = render_short(
            clip_id=clip_id,
            raw_path=raw_path,
            captions=ai_res.get("captions", []),
            cfg=cfg,
            trim_start=trim_start,
            trim_end=trim_end,
            facecam_bounds=facecam,
            facecam_zoom=facecam_zoom,
            teaser_rel_start=teaser["start"] if teaser else None,
            teaser_dur=teaser["duration"] if teaser else 2.5,
            teaser_mode=teaser["mode"] if teaser else None,
            hook_text=str(ai_res.get("hook_text", "")),
            seamless_loop=use_loop,
        )

        update_clip(
            clip_id,
            {
                "status": "ready",
                "output_path": str(out_path),
                "look": look_id,
                "trim_start": trim_start,
                "trim_end": trim_end,
                "length_style": length_style,
                "facecam": facecam,
                "facecam_zoom": facecam_zoom,
                "teaser_enabled": bool(teaser),
                "teaser_mode": teaser["mode"] if teaser else "",
                "teaser_start": teaser["start"] if teaser else 0.0,
                "teaser_end": teaser["end"] if teaser else 0.0,
                "teaser_source": teaser["source"] if teaser else "",
                "teaser_confidence": teaser["confidence"] if teaser else 0.0,
                "seamless_loop": use_loop,
                "error": "",
            },
        )

        yt_cfg = cfg.get("youtube", {})
        viral_min = int(cfg.get("virality", {}).get("viral_ready_min_score", 8))
        min_score = max(int(yt_cfg.get("auto_upload_min_score", 8)), viral_min)
        learned = False

        if auto_upload and ai_res["score"] >= min_score and ai_res.get("title"):
            update_clip(clip_id, {"youtube_status": "uploading"})
            try:
                outcome = upload_private_short(
                    out_path,
                    unique_title,
                    ai_res.get("hashtags", []),
                    cfg,
                    description_extra=ai_res.get("description", ""),
                    tags=ai_res.get("tags", []),
                    thumbnail_path=cover_path_for(get_clip(clip_id)),
                )
                mark_uploaded(clip_id, outcome.video_id)
                update_clip(clip_id, {"thumbnail_status": outcome.thumbnail_status})
                learn_clip(get_clip(clip_id) or {}, outcome="viral")
                learned = True
            except Exception as yt_exc:
                logger.warning("YouTube auto-upload skipped/failed for %s: %s", clip_id, yt_exc)
                update_clip(clip_id, {"youtube_status": "error", "error": str(yt_exc)})
        else:
            update_clip(
                clip_id,
                {"youtube_status": "below_threshold" if ai_res["score"] < min_score else "pending"},
            )

        # Task 4: high-rated clips become lessons even when auto-upload is off.
        if not learned and ai_res["score"] >= viral_min:
            learn_clip(get_clip(clip_id) or {}, outcome="viral")

        return get_clip(clip_id) or {}
    except Exception as exc:
        logger.exception("Pipeline failed for clip %s: %s", clip_id, exc)
        return update_clip(clip_id, {"status": "failed", "error": str(exc)}) or {}


def handle_live_moment(moment: dict[str, Any], obs: OBSBridge, cfg: dict[str, Any]) -> None:
    """Called when a shout, chat spike, or hotkey trigger fires."""
    clip_id = moment["id"]
    create_clip({"id": clip_id, "status": "remembering", "triggers": moment.get("triggers", [])})
    raw_path = capture_from_obs(obs, cfg, moment)
    if not raw_path:
        update_clip(clip_id, {"status": "failed", "error": "Could not capture replay from OBS"})
        return
    trigger_types = [str(t.get("type", "")) for t in moment.get("triggers", []) if isinstance(t, dict)]
    process_raw_clip(
        clip_id,
        raw_path,
        cfg,
        obs=obs,
        score_bonus=int(moment.get("score_bonus", 0)),
        trigger_types=trigger_types,
    )


def rerender_clip(
    clip_id: str,
    cfg: dict[str, Any],
    trim_start: float | None = None,
    trim_end: float | None = None,
    captions: list[dict[str, Any]] | None = None,
    look_id: str | None = None,
    obs: OBSBridge | None = None,
    facecam: dict[str, float] | None = None,
    save_facecam_default: bool = False,
    facecam_zoom: float | None = None,
    category: str | None = None,
    gameplay: dict[str, float] | None = None,
    save_gameplay_default: bool = False,
    teaser_enabled: bool | None = None,
    teaser_mode: str | None = None,
    teaser_start: float | None = None,
    teaser_end: float | None = None,
    hook_text: str | None = None,
    seamless_loop: bool | None = None,
) -> dict[str, Any]:
    """Re-render an existing clip with updated trim, captions, look, face crop, gameplay crop, or category."""
    clip = get_clip(clip_id)
    if not clip:
        raise ValueError(f"Clip {clip_id} not found")
    raw_path = Path(clip["raw_path"])
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw file missing: {raw_path}")

    ts = float(trim_start if trim_start is not None else clip.get("trim_start", 0.0))
    te = float(trim_end if trim_end is not None else clip.get("trim_end", 0.0))
    caps = captions if captions is not None else clip.get("captions", [])
    lk = look_id or clip.get("look")
    fc = facecam or clip.get("facecam") or (obs.get_facecam_bounds() if obs else None)
    gp = gameplay or clip.get("gameplay")
    zoom = float(facecam_zoom if facecam_zoom is not None else clip.get("facecam_zoom", 1.0))
    zoom = max(1.0, min(2.5, zoom))

    chosen_category = category if category in CATEGORIES else clip.get("category", "other")
    chosen_label = str(CATEGORIES.get(chosen_category, {}).get("label", "Other"))

    if save_facecam_default and fc and "x_pct" in fc:
        from .cut import DEFAULT_FACECAM_FILE

        saved_facecam = {**fc, "facecam_zoom": zoom}
        DEFAULT_FACECAM_FILE.write_text(json.dumps(saved_facecam, indent=2), encoding="utf-8")

    if save_gameplay_default and gp and "x_pct" in gp:
        from .cut import DEFAULT_GAMEPLAY_FILE

        DEFAULT_GAMEPLAY_FILE.write_text(json.dumps(gp, indent=2), encoding="utf-8")

    use_teaser = bool(teaser_enabled) if teaser_enabled is not None else bool(clip.get("teaser_enabled", False))
    use_loop = bool(seamless_loop) if seamless_loop is not None else bool(clip.get("seamless_loop", cfg.get("render", {}).get("seamless_loop", True)))
    if use_loop and bool(cfg.get("render", {}).get("loop_tail_silence_trim", True)):
        ts, te = tighten_loop_bounds(caps, ts, te)
    teaser = (
        plan_teaser(
            raw_path,
            caps,
            ts,
            te,
            cfg,
            force=True,
            mode=teaser_mode or str(clip.get("teaser_mode") or ""),
            start=teaser_start,
            end=teaser_end,
        )
        if use_teaser
        else None
    )
    ht = str(hook_text if hook_text is not None else clip.get("hook_text", "")).strip()

    out_path, used_look = render_short(
        clip_id=clip_id,
        raw_path=raw_path,
        captions=caps,
        cfg=cfg,
        trim_start=ts,
        trim_end=te,
        look_id=lk,
        facecam_bounds=fc,
        facecam_zoom=zoom,
        gameplay_bounds=gp,
        teaser_rel_start=teaser["start"] if teaser else None,
        teaser_dur=teaser["duration"] if teaser else 2.5,
        teaser_mode=teaser["mode"] if teaser else None,
        hook_text=ht,
        seamless_loop=use_loop,
    )
    return (
        update_clip(
            clip_id,
            {
                "trim_start": ts,
                "trim_end": te,
                "captions": caps,
                "look": used_look,
                "facecam": fc,
                "gameplay": gp,
                "facecam_zoom": zoom,
                "category": chosen_category,
                "category_label": chosen_label,
                "teaser_enabled": bool(teaser),
                "teaser_mode": teaser["mode"] if teaser else "",
                "teaser_start": teaser["start"] if teaser else 0.0,
                "teaser_end": teaser["end"] if teaser else 0.0,
                "teaser_source": teaser["source"] if teaser else "",
                "teaser_confidence": teaser["confidence"] if teaser else 0.0,
                "seamless_loop": use_loop,
                "hook_text": ht,
                "output_path": str(out_path),
                "status": "ready",
                "error": "",
            },
        )
        or {}
    )


_TS_RE = re.compile(r"\b(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\b")


def _extract_vod_moments(
    source_url: str,
    duration: float,
    want_n: int,
    cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Find candidate moments from YouTube comments + Most Replayed, ranked by memory."""
    cfg = cfg or {}
    vod_cfg = cfg.get("vod", {})
    want_n = max(1, int(want_n))
    spacing = max(20.0, float(vod_cfg.get("moment_spacing_seconds", 45.0)))
    priors = category_priors()
    candidates: list[dict[str, Any]] = []

    if source_url:
        try:
            res = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "yt_dlp",
                    "--js-runtimes",
                    "node",
                    "--dump-single-json",
                    "--skip-download",
                    "--write-comments",
                    "--extractor-args",
                    "youtube:max_comments=200,all,0,0",
                    source_url,
                ],
                capture_output=True,
                text=True,
                timeout=90,
            )
            if res.returncode == 0 and res.stdout.strip():
                info = json.loads(res.stdout)
                for hm in info.get("heatmap") or []:
                    val = float(hm.get("value", 0) or 0)
                    start = float(hm.get("start_time", 0) or 0)
                    if val >= 0.45 and 15.0 < start < max(20.0, duration - 20.0):
                        candidates.append(
                            {
                                "center": start,
                                "weight": val * 10.0,
                                "reason": "heatmap",
                                "trigger": "heatmap",
                                "comment": "",
                            }
                        )
                for comment in info.get("comments") or []:
                    text = str(comment.get("text", "") or "")
                    likes = int(comment.get("like_count", 0) or 0)
                    for match in _TS_RE.finditer(text):
                        hours = int(match.group(1) or 0)
                        minutes = int(match.group(2))
                        seconds = int(match.group(3))
                        center = hours * 3600 + minutes * 60 + seconds
                        if 10.0 < center < max(15.0, duration - 15.0):
                            candidates.append(
                                {
                                    "center": float(center),
                                    "weight": 5.0 + min(likes, 500) * 0.1,
                                    "reason": "comment",
                                    "trigger": "comment",
                                    "comment": text[:300],
                                }
                            )
        except Exception as exc:
            logger.warning("Could not fetch comments/heatmap (%s); using evenly spaced sampling.", exc)

    for candidate in candidates:
        found = classify_text(
            candidate.get("comment", ""),
            trigger_types=[candidate.get("trigger", "")],
            comment_text=candidate.get("comment", ""),
        )
        candidate["category"] = found["category"]
        candidate["category_label"] = found["category_label"]
        candidate["weight"] = float(candidate["weight"]) + category_prior_bonus(found["category"], priors)

    candidates.sort(key=lambda c: float(c["weight"]), reverse=True)
    chosen: list[dict[str, Any]] = []
    for candidate in candidates:
        if all(abs(candidate["center"] - picked["center"]) >= spacing for picked in chosen):
            chosen.append(candidate)
        if len(chosen) >= want_n:
            break

    # Fill remaining slots with evenly spaced moments so short/sparse VODs still work.
    if len(chosen) < want_n:
        start_floor = min(120.0, duration * 0.05)
        usable = max(50.0, duration - start_floor - 50.0)
        step = usable / max(1, want_n)
        for i in range(want_n * 3):
            if len(chosen) >= want_n:
                break
            candidate_at = start_floor + (i + 0.5) * step
            if candidate_at >= duration - 15:
                continue
            if all(abs(candidate_at - picked["center"]) >= spacing * 0.9 for picked in chosen):
                chosen.append(
                    {
                        "center": candidate_at,
                        "weight": 0.0,
                        "reason": "vod_sample",
                        "trigger": "vod_sample",
                        "comment": "",
                        "category": "other",
                        "category_label": "Other",
                    }
                )

    chosen.sort(key=lambda c: float(c["center"]))
    return chosen[:want_n]


def _apply_batch_quota(results: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep 8+ rare inside one batch: only the best ~20% may keep the rank."""
    entries = [
        {
            "id": clip.get("id"),
            "score": int(clip.get("score", 0) or 0),
            "viral_index": float(clip.get("viral_index", 0) or 0),
        }
        for clip in results
        if clip.get("id") and clip.get("status") == "ready"
    ]
    if len(entries) < 2:
        return results
    ratio = float(cfg.get("virality", {}).get("batch_viral_quota_ratio", 0.2))
    demoted_ids = set(demote_over_quota(entries, ratio))
    if not demoted_ids:
        return results

    refreshed: list[dict[str, Any]] = []
    for clip in results:
        cid = str(clip.get("id", ""))
        if cid in demoted_ids:
            updated = update_clip(
                cid,
                {
                    "score": 7,
                    "viral_locked": True,
                    "viral_pack": None,
                    "description": "",
                    "hashtags": [],
                    "tags": [],
                    "upload_tip": "",
                    "rank_demoted": True,
                    "rank_note": f"{clip.get('rank_note', '')} (demoted: outside top 20% of this batch)".strip(),
                },
            )
            refreshed.append(updated or clip)
        else:
            refreshed.append(clip)
    logger.info("Batch quota demoted %d clip(s) out of the 8+ band.", len(demoted_ids))
    return refreshed


def reanalyze_clip(clip_id: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Re-run the AI analysis and the new ranking on a clip that already exists.

    Used for clips created before the stricter rubric, and whenever the creator
    wants a fresh opinion. Updates metadata and rank, never re-renders video
    (press Re-render for that).
    """
    clip = get_clip(clip_id)
    if not clip:
        raise ValueError(f"Clip {clip_id} not found")

    stored_wav = str(clip.get("wav_path", "") or "").strip()
    wav_path = Path(stored_wav) if stored_wav else RAW_DIR / f"{clip_id}.mic.wav"
    words = list(clip.get("captions") or [])
    if not wav_path.exists():
        wav_path = RAW_DIR / f"{clip_id}.mic.wav"
    if not wav_path.exists():
        stored_raw = str(clip.get("raw_path", "") or "").strip()
        raw = Path(stored_raw) if stored_raw else Path()
        if not stored_raw or not raw.exists():
            raise FileNotFoundError(
                f"No audio left for clip {clip_id}: the saved WAV and the source recording are both gone."
            )
        listen_res = transcribe_clip(raw, cfg, probe_duration(raw))
        wav_path = Path(listen_res["wav_path"])
        words = listen_res["words"]

    trend = get_trending_context(cfg.get("stream", {}).get("game_name", "GTA 6"), cfg)
    category = str(clip.get("category", "other"))
    ai_res = analyze_with_gemini(
        wav_path,
        words,
        cfg,
        score_bonus=0,
        category=category,
        category_label=str(clip.get("category_label", "Other")),
        category_confidence=0.0,
        memory_context=build_memory_context(),
        trend=trend,
        comment_context="",
    )

    # Task 4: never let two clips share the same title skeleton. Task 3: pin a
    # per-clip IST upload slot from this clip's own signals.
    other_clips = [c for c in list_clips() if str(c.get("id") or "") != str(clip_id)]
    unique_title = unique_title_for(
        {
            **clip,
            "id": clip_id,
            "title": ai_res["title"],
            "category": ai_res.get("category", category),
            "mood": ai_res.get("mood", "hype"),
            "score": ai_res.get("score", 0),
        },
        [str(c.get("title") or "") for c in other_clips],
        cfg,
    )
    clip_time = best_time_for_clip(
        {
            **clip,
            "id": clip_id,
            "category": ai_res.get("category", category),
            "mood": ai_res.get("mood", "hype"),
            "score": ai_res.get("score", 0),
            "trim_start": clip.get("trim_start", 0.0),
            "trim_end": clip.get("trim_end", 0.0),
        },
        used_minutes(other_clips),
        prefer_stored=False,
    )

    if isinstance(ai_res.get("viral_pack"), dict):
        ai_res["viral_pack"]["title"] = unique_title
        ai_res["viral_pack"]["best_upload_time"] = clip_time

    updated = update_clip(
        clip_id,
        {
            "title": unique_title,
            "best_upload_time": clip_time,
            "description": ai_res.get("description", ""),
            "hashtags": ai_res.get("hashtags", []),
            "tags": ai_res.get("tags", []),
            "mood": ai_res.get("mood", "hype"),
            "score": ai_res["score"],
            "reason": ai_res.get("reason", ""),
            "captions": ai_res.get("captions", []),
            "wav_path": str(wav_path),
            "category": ai_res.get("category", category),
            "category_label": ai_res.get("category_label", clip.get("category_label", "Other")),
            "analysis": ai_res.get("analysis"),
            "viral_index": float(ai_res.get("viral_index", 0) or 0),
            "rubric_score": float(ai_res.get("rubric_score", 0) or 0),
            "signal_score": float(ai_res.get("signal_score", 0) or 0),
            "signals": ai_res.get("signals"),
            "rank_note": ai_res.get("rank_note", ""),
            "model_score": int(ai_res.get("model_score", 0) or 0),
            "rank_demoted": False,
            "viral_pack": ai_res.get("viral_pack"),
            "viral_locked": bool(ai_res.get("viral_locked", True)),
            "upload_tip": ai_res.get("upload_tip", ""),
            "trend_fetched_at": ai_res.get("trend_fetched_at", ""),
            "trend_hashtags": ai_res.get("trend_hashtags", []),
            "trend_offline": bool(ai_res.get("trend_offline", False)),
            "seo_tags": ai_res.get("seo_tags", []),
            "seo_tags_fetched_at": ai_res.get("seo_tags_fetched_at", ""),
            "seo_tags_offline": bool(ai_res.get("seo_tags_offline", False)),
            "reanalyzed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )

    viral_min = int(cfg.get("virality", {}).get("viral_ready_min_score", 8))
    if int(ai_res.get("score", 0)) >= viral_min:
        learn_clip(updated or clip, outcome="viral")
    return updated or {}


def rerank_legacy(cfg: dict[str, Any]) -> dict[str, Any]:
    """Re-rank clips that were scored before the rubric existed (one-time).

    Legacy clips only carry a single number from the old prompt, which is why
    almost everything looked like an 8. They are flagged ``rank_legacy`` and the
    batch quota is applied so an 8+ stays rare until each clip is re-analysed
    with the real rubric (Re-analyze Rank in the UI, or `clipper rerank`).
    Uploaded clips are never modified - they are already live.
    """
    clips = list_clips()
    legacy = [
        clip
        for clip in clips
        if clip.get("status") == "ready"
        and not clip.get("analysis")
        and not clip.get("model_score")
        and not clip.get("rank_legacy")
        and clip.get("youtube_status") != "uploaded"
    ]
    if not legacy:
        return {"scanned": len(clips), "updated": 0, "demoted": 0}

    # Best guess without a model: previous score, then how much was said.
    def _density(clip: dict[str, Any]) -> float:
        caps = clip.get("captions") or []
        try:
            span = float(clip.get("trim_end", 0.0)) - float(clip.get("trim_start", 0.0))
        except (TypeError, ValueError):
            span = 0.0
        if span <= 0:
            span = max(1.0, len(caps) * 0.35)
        return len(caps) / span

    legacy.sort(key=lambda c: (int(c.get("score", 0) or 0), _density(c)), reverse=True)
    ratio = float(cfg.get("virality", {}).get("batch_viral_quota_ratio", 0.2))
    quota = demote_over_quota(
        [{"id": c.get("id"), "score": int(c.get("score", 0) or 0)} for c in legacy],
        ratio,
    )
    demoted_ids = set(quota)
    viral_min = int(cfg.get("virality", {}).get("viral_ready_min_score", 8))

    demoted = 0
    for clip in legacy:
        clip_id = str(clip.get("id"))
        base_note = "Legacy rank from the old prompt - press Re-analyze Rank for the full rubric."
        if clip_id in demoted_ids:
            updated = update_clip(
                clip_id,
                {
                    "score": max(1, viral_min - 1),
                    "viral_locked": True,
                    "viral_pack": None,
                    "description": "",
                    "hashtags": [],
                    "tags": [],
                    "upload_tip": "",
                    "rank_demoted": True,
                    "rank_legacy": True,
                    "rank_note": (
                        f"{max(1, viral_min - 1)}/10 - {base_note}"
                        " Demoted: outside the 8+ quota for legacy clips."
                    ),
                },
            )
            demoted += 1
        else:
            updated = update_clip(
                clip_id,
                {
                    "rank_legacy": True,
                    "rank_note": f"{int(clip.get('score', 0) or 0)}/10 - {base_note}",
                },
            )
        if updated is None:
            logger.warning("Legacy re-rank could not update clip %s", clip_id)

    logger.info(
        "Legacy re-rank: %d clip(s) checked, %d demoted below %d/10.",
        len(legacy),
        demoted,
        viral_min,
    )
    return {"scanned": len(clips), "updated": len(legacy), "demoted": demoted}


def upload_floor(cfg: dict[str, Any]) -> int:
    """Lowest rank a clip needs before it may be auto-uploaded."""
    yt_cfg = cfg.get("youtube", {})
    viral_min = int(cfg.get("virality", {}).get("viral_ready_min_score", 8))
    floor = int(yt_cfg.get("auto_upload_min_score", 8) or 0)
    if floor <= 0:
        return 1  # explicit "no floor": rank order only
    return max(floor, viral_min)


def build_upload_plan(
    cfg: dict[str, Any],
    limit: int | None = None,
    clips: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Rank every ready clip and pick the best N that clear the upload floor.

    This is the same logic the VOD run uses, exposed so the review page can show
    the shortlist before anything is uploaded.
    """
    yt_cfg = cfg.get("youtube", {})
    top_n = int(limit if limit is not None else yt_cfg.get("auto_upload_top_n", 10) or 0)
    floor = upload_floor(cfg)

    pool = clips if clips is not None else list_clips()
    eligible: list[dict[str, Any]] = []
    skipped_uploaded = 0
    skipped_below_floor = 0
    skipped_missing = 0

    for clip in pool:
        if clip.get("status") != "ready":
            continue
        if clip.get("youtube_status") == "uploaded" or clip.get("youtube_video_id"):
            skipped_uploaded += 1
            continue
        output = str(clip.get("output_path", "") or "")
        if not output or not Path(output).exists():
            skipped_missing += 1
            continue
        score = int(clip.get("score", 0) or 0)
        if score < floor:
            skipped_below_floor += 1
            continue
        eligible.append(clip)

    eligible.sort(
        key=lambda c: (float(c.get("viral_index", 0) or 0), int(c.get("score", 0) or 0)),
        reverse=True,
    )
    chosen = eligible[: max(0, top_n)]
    return {
        "limit": top_n,
        "floor": floor,
        "eligible": len(eligible),
        "selected": [
            {
                "id": c.get("id"),
                "title": c.get("title", ""),
                "score": int(c.get("score", 0) or 0),
                "viral_index": float(c.get("viral_index", 0) or 0),
                "category_label": c.get("category_label", "Other"),
                "output_path": c.get("output_path", ""),
            }
            for c in chosen
        ],
        "skipped_uploaded": skipped_uploaded,
        "skipped_below_floor": skipped_below_floor,
        "skipped_missing_file": skipped_missing,
    }


def upload_ranked_clips(
    cfg: dict[str, Any],
    limit: int | None = None,
    dry_run: bool = False,
    source_url: str = "",
) -> dict[str, Any]:
    """Upload the best-ranked ready clips as PRIVATE, respecting the daily cap."""
    plan = build_upload_plan(cfg, limit=limit)
    if dry_run or not plan["selected"]:
        return {"plan": plan, "uploaded": [], "failed": [], "dry_run": dry_run}

    uploaded: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    daily_cap_hit = False

    status_items: list[dict[str, Any]] = []
    for item in plan["selected"]:
        p = Path(str(item.get("output_path", "")))
        size = p.stat().st_size if p.exists() else 0
        status_items.append({
            "id": str(item["id"]),
            "title": str(item.get("title") or "GTA 6 Short"),
            "bytes": size,
        })

    upload_status.begin("top", status_items, f"Auto-uploading {len(status_items)} clip(s)...")
    try:
        for item in plan["selected"]:
            clip_id = str(item["id"])
            upload_status.item_started(clip_id)
            try:
                update_clip(clip_id, {"youtube_status": "uploading"})
                outcome = upload_private_short(
                    Path(str(item["output_path"])),
                    str(item["title"] or "GTA 6 Short"),
                    list((get_clip(clip_id) or {}).get("hashtags", [])),
                    cfg,
                    description_extra=str((get_clip(clip_id) or {}).get("description", "")),
                    tags=list((get_clip(clip_id) or {}).get("tags", [])),
                    source_url=source_url,
                    on_progress=lambda sent, total, cid=clip_id: upload_status.progress(cid, sent, total),
                    thumbnail_path=cover_path_for(get_clip(clip_id)),
                )
                mark_uploaded(clip_id, outcome.video_id)
                update_clip(clip_id, {"thumbnail_status": outcome.thumbnail_status})
                learn_clip(get_clip(clip_id) or {}, outcome="viral")
                upload_status.item_done(clip_id, vid)
                uploaded.append({"id": clip_id, "video_id": vid, "title": item["title"], "score": item["score"]})
            except Exception as exc:
                message = str(exc)
                logger.warning("Auto-upload failed for %s: %s", clip_id, message)
                update_clip(clip_id, {"youtube_status": "error", "error": message})
                upload_status.item_failed(clip_id, message)
                failed.append({"id": clip_id, "error": message})
                if "daily auto-upload limit" in message.lower():
                    daily_cap_hit = True
                    break
    finally:
        summary = f"Uploaded {len(uploaded)} of {len(plan['selected'])} clip(s)"
        if failed:
            summary += f" ({len(failed)} failed)"
        if daily_cap_hit:
            summary += " - daily cap reached"
        upload_status.finish(summary, daily_cap_hit=daily_cap_hit)

    return {
        "plan": plan,
        "uploaded": uploaded,
        "failed": failed,
        "daily_cap_hit": daily_cap_hit,
        "dry_run": False,
    }


def process_old_stream(
    source: str,
    cfg: dict[str, Any],
    max_clips: int | None = None,
    top_upload: int | None = None,
) -> list[dict[str, Any]]:
    """Download/open an old stream, cut a length-based number of clips, rate them,
    and upload the top share (default 35%) as PRIVATE."""
    ensure_dirs()
    yt_cfg = cfg.get("youtube", {})

    is_url = source.startswith("http://") or source.startswith("https://")
    src_path = Path(source)
    if not src_path.exists():
        out_tpl = str(RAW_DIR / "vod_%(id)s.%(ext)s")
        logger.info("Downloading VOD for offline test: %s", source)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "yt_dlp",
                "--js-runtimes",
                "node",
                "-f",
                "bestvideo[height<=1080]+bestaudio/best[height<=1080]",
                "-o",
                out_tpl,
                source,
            ],
            check=True,
        )
        _VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi", ".ts", ".flv"}
        vods = sorted(
            (
                p for p in RAW_DIR.glob("vod_*.*")
                if p.suffix.lower() in _VIDEO_EXTS and not re.match(r"^vod_\d{8,}_\d+$", p.stem)
            ),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not vods:
            vods = sorted(
                (p for p in RAW_DIR.glob("vod_*.*") if p.suffix.lower() in _VIDEO_EXTS),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        if not vods:
            raise RuntimeError("yt-dlp did not produce a video file.")
        src_path = vods[0]

    duration = probe_duration(src_path)
    if duration <= 10:
        raise RuntimeError(f"Video too short ({duration:.1f}s): {src_path}")

    # Task 1: no fixed clip count; it scales with the real video length.
    planned = int(max_clips) if max_clips and int(max_clips) > 0 else plan_clip_count(duration, cfg)
    logger.info(
        "VOD is %.1f minutes -> planning %d candidate clips (auto=%s).",
        duration / 60.0,
        planned,
        not bool(max_clips),
    )

    moments = _extract_vod_moments(source if is_url else "", duration, planned, cfg)
    before = float(cfg.get("triggers", {}).get("clip_before_seconds", 38))
    after = float(cfg.get("triggers", {}).get("clip_after_seconds", 14))
    segment_len = max(20.0, before + after)
    results: list[dict[str, Any]] = []
    batch_ts = int(time.time())

    for i, moment in enumerate(moments):
        center = float(moment["center"])
        seg_start = max(0.0, center - before)
        clip_id = f"vod_{int(time.time())}_{i + 1}"
        seg_raw = RAW_DIR / f"{clip_id}{src_path.suffix}"
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-ss", f"{seg_start:.2f}",
                "-i", str(src_path),
                "-t", f"{segment_len:.2f}",
                "-c", "copy",
                str(seg_raw),
            ],
            capture_output=True,
            timeout=120,
        )
        if not seg_raw.exists() or seg_raw.stat().st_size == 0:
            continue
        create_clip(
            {
                "id": clip_id,
                "status": "queued",
                "triggers": [
                    {
                        "type": moment.get("reason", "vod_sample"),
                        "offset": round(center, 1),
                        "category": moment.get("category", "other"),
                    }
                ],
                "category": moment.get("category", "other"),
                "category_label": moment.get("category_label", "Other"),
                "trigger_source": moment.get("reason", "vod_sample"),
                "source_batch": f"vod_{batch_ts}",
            }
        )
        result = process_raw_clip(
            clip_id,
            seg_raw,
            cfg,
            obs=None,
            auto_upload=False,
            trigger_types=[str(moment.get("trigger", "vod_sample"))],
            comment_context=str(moment.get("comment", "")),
        )
        results.append(result)

    # De-flatten: re-score the batch from real per-clip signals so ranks vary
    # (the model often returns the same bland score for every clip).
    results = spread_batch_scores(results, cfg)
    persisted: list[dict[str, Any]] = []
    for clip in results:
        if clip.pop("_rescored", False):
            updated = update_clip(str(clip.get("id", "")), {
                "score": int(clip.get("score", 0) or 0),
                "rank_note": str(clip.get("rank_note", "")),
            })
            persisted.append(updated or clip)
        else:
            persisted.append(clip)
    results = persisted

    # A batch cannot be all winners: cap how many clips keep an 8+ rank.
    results = _apply_batch_quota(results, cfg)
    results.sort(key=lambda c: float(c.get("viral_index", 0) or c.get("score", 0)), reverse=True)
    ready_ranked = [c for c in results if c.get("status") == "ready" and c.get("output_path")]

    # TASK 2: rank the whole batch, then upload the best N (default 10).
    auto_top_n = int(yt_cfg.get("auto_upload_top_n", 0) or 0)
    if top_upload is not None:
        n_upload = int(top_upload)
    elif auto_top_n > 0:
        n_upload = auto_top_n
    else:
        n_upload = plan_upload_count(len(ready_ranked), cfg)
    if n_upload <= 0:
        return results
    if not bool(yt_cfg.get("auto_upload_after_vod", True)):
        logger.info("VOD auto-upload disabled; %d clip(s) stay in the review queue.", len(ready_ranked))
        return results

    min_upload_score = upload_floor(cfg)
    budget = n_upload
    uploaded = 0
    for clip in ready_ranked:
        if budget <= 0:
            break
        if int(clip.get("score", 0) or 0) < min_upload_score:
            continue
        if clip.get("youtube_status") == "uploaded" or clip.get("youtube_video_id"):
            continue
        cid = clip["id"]
        try:
            update_clip(cid, {"youtube_status": "uploading"})
            outcome = upload_private_short(
                Path(clip["output_path"]),
                clip.get("title", "GTA 6 Short"),
                clip.get("hashtags", []),
                cfg,
                description_extra=clip.get("description", ""),
                tags=clip.get("tags", []),
                source_url=source if is_url else "",
                thumbnail_path=cover_path_for(clip),
            )
            mark_uploaded(cid, outcome.video_id)
            update_clip(cid, {"thumbnail_status": outcome.thumbnail_status})
            learn_clip(get_clip(cid) or clip, outcome="viral")
            uploaded += 1
            budget -= 1
        except Exception as exc:
            message = str(exc)
            logger.warning("Top private upload failed for %s: %s", cid, message)
            update_clip(cid, {"youtube_status": "error", "error": message})
            if "daily auto-upload limit" in message.lower():
                break

    logger.info(
        "VOD auto-upload: %d clip(s) uploaded from the top %d (rank floor %d/10).",
        uploaded,
        n_upload,
        min_upload_score,
    )
    return results