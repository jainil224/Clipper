# Clip Any Live Stream or a Video

**Clip Any Live Stream or a Video** is a local AI-powered tool that turns long live streams or video recordings into viral-ready short clips. It finds the best moments, ranks them by real viral potential, adds captions/covers, and gets them ready to post.

> **Code & Design by Jainil Patel**

---

## Real Dashboard (Web UI)

![Dashboard - real web UI](assets/images/dashboard.png)

## Clip Review (Real Web UI)

![Clip review - real web UI](assets/images/clip-review.png)

---

## AI Used to Analyze Videos

- **Google Gemini (Gemini Flash)** - analyzes each clip's audio/content and generates the clip understanding: what happens, hook, captions (Roman Hinglish), title, description, hashtags/tags, mood, and the viral analysis.
- **OpenAI Whisper (local, faster-whisper)** - transcribes the clip audio locally so the AI gets accurate speech/timings for captions and scoring.
- **Built-in ranking engine (signal + AI rubric)** - combines Gemini's rubric (hook, payoff, energy, uniqueness, retention) with real measured signals (speech density, word burst, reactions, category confidence) to produce the final viral rank.

## Benefits

- **Turn any live stream or video into ready-to-post clips** - drop a recording or paste a video link; the app auto-detects the best moments.
- **Honest 1-10 viral rank for every clip** - each clip gets a real score from **1 to 10** (not a fake flat score). The rank is based on hook, payoff, energy, uniqueness, retention, and measured clip signals.
- **Auto-upload for high-rank clips (8+)** - clips that score **8/10 or higher** (viral-ready) unlock the full viral pack (title/description/hashtags/tags/upload tip) and can be **automatically uploaded to your YouTube channel** (private, configurable). Lower-rank clips stay in the review queue so only strong clips go out.
- **Captions, hook & cover ready** - auto captions, a punchy first-2-seconds hook, and cover/thumbnail options.
- **Review before you post** - local web dashboard to preview, re-render, edit, multi-select, and delete clips.
- **Trend/SEO aware** - uses trend and SEO context to suggest stronger titles, tags, and hashtags.

## How It Works

1. **Add a video** - drop a stream recording or paste a video link.
2. **AI finds moments** - detects hype, funny, and high-energy scenes automatically.
3. **Score & rank** - rates each clip on real viral signals (hook, payoff, energy, uniqueness, retention) on a 1-10 scale.
4. **Review & polish** - edit captions, hook text, cover, crop, and layout in one place.
5. **Post** - clips ranked **8+** can auto-upload to your channel; others you review and post manually.

## Features

- **Auto clip detection** - scans a long stream/video and picks the moments worth clipping.
- **Honest viral ranking (1-10)** - natural spread across a batch; 8+ is reserved for genuinely strong clips.
- **Captions & hook overlay** - generates captions and a punchy hook for the first seconds.
- **Cover/thumbnail generation** - creates cover options for clips.
- **Local review dashboard** - review, re-render, select, and manage clips from a web UI at `http://127.0.0.1:8770`.
- **Batch selection & delete** - multi-select clips and delete selected clips at once.
- **Trend/SEO helpers** - pulls trend/SEO context to suggest stronger titles, tags, and hashtags.
- **Auto-upload (optional, 8+ clips)** - uploads top-ranked viral-ready clips to your channel (configurable).

## Quick Start

1. Install dependencies (Python + FFmpeg + project requirements).
2. Copy `.env.example` to `.env` and fill in your own keys (never commit `.env`).
3. Run a health check:
   ```bat
   start-clipper.bat doctor
   ```
4. Start the app and open the review page:
   ```bat
   start-clipper.bat
   ```
   Then open `http://127.0.0.1:8770`.

## Commands

```bat
start-clipper.bat              :: start watcher + review page http://127.0.0.1:8770
start-clipper.bat doctor       :: health check
start-clipper.bat trends       :: show trending context (--refresh to force)
start-clipper.bat memory       :: show learned viral memory
start-clipper.bat process "D:\videos\stream.mkv"   :: clip a local video (auto clip count)
start-clipper.bat process "https://youtube.com/watch?v=..." --clips 12
start-clipper.bat seo          :: show SEO tags learned from high-view videos
start-clipper.bat upload-top   :: upload best-ranked ready clips (--dry-run to preview)
start-clipper.bat rerank       :: re-rank legacy clips with the honest ranker
start-clipper.bat clean        :: delete clips older than retention window
start-clipper.bat youtube-auth :: refresh YouTube OAuth
```

## Configuration

Tune behavior in `config.toml` (clip count, virality/ranking thresholds, storage retention, trends/SEO, upload). Example:

```toml
[virality]
viral_ready_min_score = 8   # 8+ = viral-ready (unlocks pack / eligible for auto-upload)
min_hook_for_viral = 7
min_payoff_for_viral = 7
min_index_for_viral = 7.5
batch_viral_quota_ratio = 0.2

[storage]
clip_retention_days = 7
cleanup_interval_hours = 6
keep_uploaded_clips = true
```

## Project Structure

```text
clipper/        core pipeline (listen, understand, score, cut, covers, upload, web UI)
assets/         fonts and README images
config.toml     local configuration
start-clipper.bat
requirements.txt
```

## Privacy & Safety

- Runs locally. Your `.env`, tokens, and generated `data/` (clips/raw/logs) are **not** committed to git (see `.gitignore`).
- Review clips before posting. Auto-upload is optional and configurable (8+ rank gate).

## Credits

**Code & Design by Jainil Patel.**
