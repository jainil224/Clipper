# GTA 6 AI Clipper (Local D: Edition)

Everything for this app lives inside `D:\auto clips` (virtual environment `.venv`, Whisper models in `models/`, caches in `.cache/`, raw clips and renders in `data/`).

## Quick Start
1. Run `start-clipper.bat doctor` to verify Python, GPU, FFmpeg, Whisper model, OBS, Gemini key, and YouTube login.
2. Double-click `start-clipper.bat` to start the live watcher and open the local review page at `http://127.0.0.1:8770`.

## Before Every Stream Checklist
- [ ] **In-game radio OFF** (licensed songs in GTA get Shorts copyright claimed).
- [ ] **Open OBS first**, then double-click `start-clipper.bat`.
- [ ] **Start Replay Buffer ON** in OBS (clipper will also auto-restart it if it drops).
- [ ] **Check facecam position** on a quick test clip so the webcam box does not leak into the gameplay half.
- [ ] **YouTube login valid** (if your Google app is in "Testing" mode, OAuth expires every 7 days — re-auth if `invalid_grant` appears).
- [ ] **Enough free disk space** on `D:` (raw replays are kept for 7 days and auto-deleted).

## What Changed (AI Clipper v2)

| # | Feature | Where it works |
|---|---|---|
| 1 | **Dynamic clip count** - candidates scale with video length (~1 clip / 4 min, min 4, max 60) | `[vod]` in `config.toml`, `clipper/highlights.py` |
| 2 | **Viral pattern research** - reads Google Trends RSS + top YouTube Shorts before writing metadata | `[trends]`, `clipper/trends.py`, Trend Pulse panel |
| 3 | **Hinglish captions** - Roman-script only, auto-rewrite if Devanagari slips in | `clipper/understand.py` |
| 4 | **Viral memory** - JSON memory of *why* clips worked, read before every new clip | `data/viral_memory.json`, `clipper/viral_memory.py` |
| 5 | **Uploaded markers** - green UPLOADED badge, disabled upload button, `data/UPLOADED.md` | review UI, `clipper/store.py` |
| 6 | **8+/10 viral pack gate** - description, tags, hashtags, upload tip only unlock at 8+ | `[virality] viral_ready_min_score` |
| 7 | **Draggable facecam crop** - drag, resize from 8 handles, presets, auto-detect face, zoom slider | review UI + `clipper/face_detect.py` |
| 8 | **Clip type AI** - Fight, Card Chori, Mission Complete, Game Over, Funny, Slow, Hype, Comment timestamp | `clipper/highlights.py`, category filters |
| 9 | **Honest ranking** - hook / payoff / energy / uniqueness / retention subscores + measured speech signals; 8+ is hard-gated and capped at ~20% of a batch | `clipper/scoring.py`, `[virality]` |
| 10 | **Delete clip** - per-clip delete button (record + MP4 + subtitles + raw segment) | review UI, `POST /api/clips/<id>/delete` |
| 11 | **7-day auto-delete** - clips older than `clip_retention_days` are removed automatically; uploaded clips keep their YouTube link and are marked archived | `[storage]`, `clipper clean` |
| 12 | **Re-analyze Rank** - re-runs the AI + rubric on an existing clip without re-rendering | review UI, `clipper rerank` |
| 13 | **Real SEO tags** - reads the actual tag list of high-view GTA videos, weights by views, and merges the winners into every clip's tags | `clipper/seo_tags.py`, SEO Tags panel, `clipper seo` |
| 14 | **Auto-upload top 10** - after a VOD is clipped, every clip is ranked and the best N (default 10) above the rank floor are uploaded PRIVATE | `[youtube] auto_upload_top_n`, `clipper upload-top` |
| 15 | **Live Short preview** - a 9:16 canvas next to the crop editor shows the real gameplay-on-top / facecam-below stack, updating while you drag | review UI, mirrors `clipper/cut.py` |

## Commands
```bat
start-clipper.bat              :: live watcher + review page http://127.0.0.1:8770
start-clipper.bat doctor       :: full health check (adds face model, trends, memory)
start-clipper.bat trends       :: print what is trending for GTA 6 right now (--refresh to force)
start-clipper.bat memory       :: print what the viral memory has learned
start-clipper.bat process "D:\streams\old_stream.mkv"   :: clip an old stream (auto clip count)
start-clipper.bat process "https://youtube.com/watch?v=..." --clips 12  :: manual override
start-clipper.bat seo          :: show the tags learned from high-view GTA videos (--refresh to re-read)
start-clipper.bat upload-top   :: upload the best-ranked ready clips (--dry-run to preview, --n 5 to cap)
start-clipper.bat rerank       :: apply the honest rank + 8+ quota to old clips scored by the previous prompt
start-clipper.bat clean        :: delete clips older than clip_retention_days right now
start-clipper.bat youtube-auth :: refresh YouTube OAuth
```

## Config Knobs You Will Actually Touch
```toml
[vod]
minutes_per_clip = 4.0      # smaller = more clips
min_clips = 4
max_clips = 60

[virality]
viral_ready_min_score = 8   # lower = more clips unlock the full pack
min_hook_for_viral = 7      # an 8+ needs a real first-2-second hook
min_payoff_for_viral = 7    # ...and a real payoff
min_index_for_viral = 7.5   # ...and a blended rubric+signal index this high
batch_viral_quota_ratio = 0.2  # max share of one batch allowed to keep an 8+

[storage]
clip_retention_days = 7     # auto-delete window for clips
cleanup_interval_hours = 6  # how often the background cleanup runs
keep_uploaded_clips = true  # uploaded clips keep their record + YouTube link

[trends]
cache_minutes = 180         # how often to re-check the internet
geo = "IN"

[seo]
enabled = true              # learn tags from high-view GTA videos before every clip
cache_hours = 24            # re-read the winners once a day
detail_videos = 8           # how many top-view videos to open for their real tag list
min_views = 50000           # ignore videos below this view count

[youtube]
auto_upload_top_n = 10      # after a VOD: rank everything, upload the best 10
auto_upload_after_vod = true  # false = fill the queue but upload nothing automatically
auto_upload_min_score = 8   # hard rank floor - a 7 never uploads, even if only 3 clips qualify
vod_top_upload_ratio = 0.35 # only used when auto_upload_top_n = 0
```

## How Ranking Works (no more "everything is 8/10")
1. Gemini first **analyses** the clip: `what_happens`, `hook`, `payoff`, `energy`, `uniqueness`, `retention`, `weakness`, `best_moment_seconds`.
2. `clipper/scoring.py` blends that rubric (72%) with measured signals (28%): words-per-second, peak 3-second burst, viewer reactions, comment context, category confidence.
3. An 8+ is only allowed when the blended index >= 7.5 **and** hook >= 7 **and** payoff >= 7.
4. Inside one VOD batch, at most ~20% of clips may keep an 8+; the rest are demoted to 7 with the viral pack locked.
5. Clips scored before the rubric existed are flagged **legacy**; `clipper rerank` applies the quota once, and **Re-analyze Rank** in the UI gives any clip a real verdict.

Typical spread on real VODs: normal driving / idle chat 3-5, decent moment 6-7, genuinely strong 8, exceptional 9.

## Delete & 7-Day Auto-Delete
- **Delete Clip** in the review panel removes the clip record, the rendered MP4, its `.ass` subtitles and its raw segment. Uploaded clips keep the YouTube video online; only local data goes.
- On every start and every `cleanup_interval_hours`, clips older than `clip_retention_days` are removed. Uploaded clips are marked `archived`, local files purged, and the YouTube link kept in `data/UPLOADED.md`.
- Run it manually any time with `start-clipper.bat clean`.

## Real SEO Tags (Task 13)
1. Before writing metadata, the clipper searches YouTube for `GTA 6 shorts`, `GTA 6 hindi shorts`, `GTA 6 funny moments`, `GTA 6 gameplay`, keeps only videos with 50K+ views, and opens the top 8 for their **real** `tags` array, title and description hashtags.
2. Every tag is weighted by `log10(views)`, so an 85M-view video counts far more than a 60K-view one. Creator tags count fully; description keywords only survive as multi-word or game-specific phrases, so `facebook` / `twitter` / channel names never become tags.
3. The winners are cached in `data/seo_tags_cache.json` for 24 hours and injected into the Gemini prompt as `REAL SEO TAGS LEARNED FROM HIGH-VIEW VIDEOS`.
4. The AI is told to keep 2-4 proven phrases and describe the actual clip with the rest; `seo_tags.merge_tags()` then guarantees the final list starts with the clip's own tags and fills up with proven ones.
5. If YouTube is unreachable the last cache is reused, and if there is no cache at all an evergreen GTA 6 fallback is used - a render never dies because of SEO research.

See the live list in the **SEO Tags From High-View Videos** panel, or run `start-clipper.bat seo`.

## Auto-Upload Top 10 (Task 14)
- At the end of a VOD run every clip is ranked (`viral_index`, then score) and the best `auto_upload_top_n` (default 10) go up as **PRIVATE**.
- The rank floor still applies: `auto_upload_min_score` (default 8) and the 8+ batch quota decide how many clips actually clear it, so a weak batch uploads 3-5 instead of padding to 10 with 6/10 filler.
- Already-uploaded clips are skipped; the daily YouTube cap is respected and stops the loop cleanly.
- In the UI press **Auto-Upload Top 10** to see the exact shortlist (score + title) before anything is uploaded. `start-clipper.bat upload-top --dry-run` prints the same plan in the terminal.

## Cold-Open Teaser (Task 1)
- Every clip of `teaser_min_clip_seconds` (default 20s) or longer gets the strongest beat of the clip moved to **0:00**, so the payoff is the first thing a viewer sees.
- The beat is found locally by `clipper/teaser.py`: FFmpeg 16 kHz mono RMS in 0.25 s windows plus a caption word-burst score, snapped to spoken-word boundaries. No API call, fully deterministic.
- `teaser_mode = "move"` cuts that window out of its normal position (no repetition, clip length unchanged); `"duplicate"` leaves the clip intact and flashes the beat at the start.
- Captions are remapped per segment, so a moved teaser never shows a word twice and never loses a word.

## Upload Rules (Tasks 2, 3, 4, 5)
- **Private only.** `clipper/youtube_upload.py` hard-forces `privacyStatus = private`, whatever `config.toml` says (it logs a warning if `privacy_status` is not `private`).
- **One upload slot per clip.** `clipper/upload_timing.py` derives an IST window from the clip's category, mood, score, duration and id, and skips slots another clip already owns, so no two clips recommend the same time. Stored in `best_upload_time`.
- **Unique titles.** `clipper/titles.py` rewrites only the clips whose title collides with another clip (same sentence, or > 62% token overlap) and builds the replacement from that clip's own strongest caption phrase.
- **All hashtags visible.** The upload description starts with one deduped hashtag block (`#Game`, `#GameShorts`, `#Shorts`, the clip's own tags), so YouTube renders the first three above the title and every tag stays in the description. Previously an empty `hashtags` list left only `#Shorts`.
- **Queued manual uploads.** Clicking Upload on a second clip no longer returns 409; it queues the clip (position shown in the panel and on the button) and one worker uploads them one at a time. Repeat clicks on the same clip are ignored.

## Cover Images / Thumbnails
- `clipper/covers.py` builds **3 designed covers per clip** (1080x1920 JPEG, capped at YouTube's 2 MB limit) from the rendered Short.
- Every cover gets a **cinematic grade** (auto-levels, teal/orange split tone, bloom, vignette) and a **bold caption placed in the emptiest gameplay band** - detail-scored so it never sits on the face or the key action.
- The gamer **face reaction** is the hero: `Reaction Frame` and `Hook Punch` float a polished, lime-bordered, slightly tilted face card over a darkened bed; `Cinematic Banner` keeps the real facecam panel and adds a lime seam line + lower caption banner.
- **Typography**: word-level highlight (one keyword in lime), heavy outline + shadow, auto-shrink to fit. Fonts resolve from `assets/fonts/*.ttf` first, then Arial Black / Impact / Bahnschrift / Franklin Gothic / Agency.
- **Score badge** (`[covers] score_badge_style`): `VIRAL 8-10/10` (lime), `HOT 7/10` (amber), nothing below 7 - a 7/10 is never labelled viral.
- Tunables live in `[covers]` in `config.toml` (`quality`, `face_card`, `caption_band`, `font_primary`, `font_secondary`, `score_badge_style`, `viral_badge_min_score`).

## Final Short Preview (Task 15)
Open any clip: under the video a 9:16 canvas shows the real output - gameplay crop on top, facecam crop below, exactly like `clipper/cut.py` renders it (`1080x(1920 - facecam_panel_height)` + `1080xfacecam_panel_height`, `force_original_aspect_ratio=increase` + center crop).
- Drag or resize the blue/green boxes, change **Face zoom**, or use a preset - the preview redraws on every change.
- Face zoom crops the centre of the green box, matching the renderer's `fw = box_w / zoom`.
- What you see is what **Re-render** produces, because the modal sends those exact boxes to `/api/clips/<id>/rerender`.

## How the Viral Memory Works
1. Every clip rated **8/10 or higher** (or uploaded) is stored with its title, hashtags, tags, category, score and the AI's reason.
2. If a clip is manually uploaded or you press **Went Viral / Flopped** in the review panel, the human note is stored as a lesson.
3. Before cutting the next clip, both the Gemini prompt and the VOD moment ranking read the memory: winning hashtags, title styles, best categories, and "AVOID" flop lessons.
4. `data/viral_memory.json` caps itself (400 clips / 60 lessons) so it never grows forever. Delete it to reset the AI's learning.

## Facecam Crop (Task 7)
Open any clip, then either:
- drag the green box (move) or any of its 8 corner/edge handles (resize),
- click **Top-Right / Top-Left / Bottom-Right / Bottom-Left**,
- click **Auto Detect Face** (downloads a 230 KB model once, works offline after),
- set an exact X / Y / W / H percentage, and use **Face zoom** (1.00x - 2.50x).

Tick "Save this facecam position for future VOD clips" to write `data/facecam_default.json`.

### Facecam clarity (Task 6)
The webcam box in a 1080p recording is only ~400 px wide, so the face panel is scaled up a lot. Two settings keep it crisp without softening the game:
- `[render] facecam_panel_height` (default `840`): the game panel gets the remaining `1920 - 840 = 1080` px, which the source can fill 1:1, so gameplay is never upscaled. Lower values (720) give an even sharper face but cost ~11% game sharpness; 960 is the old layout.
- `[render] face_sharpen` (default `0.7`): applies `unsharp` (edge contrast) plus `cas` (adaptive contrast, luma only) to the face panel after scaling.

## Troubleshooting
- **Viral Pack Locked** - the clip scored below `viral_ready_min_score`, or it was demoted by the batch quota. Press **Re-analyze Rank** for a fresh verdict.
- **"Legacy clip" note** - it was scored by the old prompt (which gave 8/10 to almost everything). Press **Re-analyze Rank** to rank it with the rubric.
- **A good clip disappeared after a week** - that is the 7-day auto-delete. Raise `[storage] clip_retention_days` if you want a longer window.
- **Trend Pulse says OFFLINE FALLBACK** - no internet or Google/YouTube blocked the request; curated evergreen tags are used instead of failing the render.
- **SEO Tags panel says stale / offline fallback** - the 24h refresh failed; the last good tag set (or the evergreen list) is still used, so nothing breaks. Press **Refresh SEO Tags**.
- **Auto-Upload Top 10 says "No clip clears the upload floor"** - nothing is 8+ right now. Re-analyze weak clips or lower `[youtube] auto_upload_min_score` (not recommended below 8).
- **Auto Detect Face fails** - no internet for the one-time model download. Presets and manual dragging still work.
- **Uploaded clips keep showing as pending** - run `start-clipper.bat memory`; `data/UPLOADED.md` is regenerated on every upload and on page load.