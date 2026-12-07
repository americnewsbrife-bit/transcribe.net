"""
Local Video Transcriber
- Link (YouTube / Instagram / Facebook / most sites) -> only the AUDIO stream is fetched (never the video), transcribed, temp file deleted
- Local video / audio file -> transcribed directly
- Output: segments with millisecond timestamps (+ optional word-level timestamps)
Run:  python app.py
"""
import os
import json
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import uvicorn
import yt_dlp
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from faster_whisper import WhisperModel

try:  # batched decoding = much higher throughput (faster-whisper >= 1.1)
    from faster_whisper import BatchedInferencePipeline
except Exception:  # pragma: no cover
    BatchedInferencePipeline = None

BASE_DIR = Path(__file__).resolve().parent
PORT = int(os.environ.get("PORT", "8765"))
COOKIES_TXT = BASE_DIR / "cookies.txt"
CPU_THREADS = max(4, (os.cpu_count() or 8) // 2)  # ~physical cores; using all logical threads is slower

ALLOWED_MODELS = {"tiny", "base", "small", "medium", "large-v3-turbo", "distil-small.en", "distil-medium.en"}
ALLOWED_BROWSERS = {"chrome", "edge", "firefox", "brave", "opera", "vivaldi"}
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


# ----------------------------------------------------------------------------
# Device / model handling
# ----------------------------------------------------------------------------
def detect_device():
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


STATE = {}
STATE["device"], STATE["compute"] = detect_device()
MODELS = {}
LOCK = threading.RLock()


def load_model(name):
    with LOCK:
        key = (name, STATE["device"])
        if key in MODELS:
            return MODELS[key]
        try:
            model = WhisperModel(
                name,
                device=STATE["device"],
                compute_type=STATE["compute"],
                cpu_threads=CPU_THREADS,
            )
        except Exception:
            if STATE["device"] == "cuda":
                STATE["device"], STATE["compute"] = "cpu", "int8"
                return load_model(name)
            raise
        MODELS[key] = model
        return model


PIPES = {}


def get_pipeline(name, model):
    key = (name, STATE["device"])
    with LOCK:
        if key not in PIPES:
            PIPES[key] = BatchedInferencePipeline(model=model)
        return PIPES[key]


def batch_size():
    return 16 if STATE["device"] == "cuda" else 8


def looks_like_cuda_problem(exc):
    text = str(exc).lower()
    return any(k in text for k in ("cublas", "cudnn", "cuda", "cudart", "nvrtc", ".dll", ".so"))


# ----------------------------------------------------------------------------
# Jobs
# ----------------------------------------------------------------------------
JOBS = {}
EXECUTOR = ThreadPoolExecutor(max_workers=1)  # one transcription at a time, others queue


class Cancelled(Exception):
    pass


class CoarseTimestamps(Exception):
    """Batched mode returned chunk-sized segments; fall back to standard mode for exact timing."""


def friendly_error(exc):
    msg = ANSI.sub("", str(exc)).strip()
    low = msg.lower()
    hint = ""
    if any(k in low for k in ("login", "cookie", "rate-limit", "rate limit", "sign in", "private", "empty media", "checkpoint")):
        hint = (
            "  Tip: for Instagram/Facebook choose your logged-in browser in 'Browser cookies' "
            "(close that browser first if it fails) or put a cookies.txt next to app.py."
        )
    elif "unsupported url" in low:
        hint = "  Tip: paste the direct link of the video / reel."
    elif "javascript" in low or "js runtime" in low or "challenge" in low:
        hint = "  Tip: install Deno (winget install DenoLand.Deno) and run: pip install -U \"yt-dlp[default]\""
    elif "sign in to confirm" in low:
        hint = "  Tip: choose your browser in 'Browser cookies'."
    return (msg[:700] + hint).strip()


def cookie_opts(cookies_mode):
    if cookies_mode == "file" and COOKIES_TXT.exists():
        return {"cookiefile": str(COOKIES_TXT)}
    if cookies_mode in ALLOWED_BROWSERS:
        return {"cookiesfrombrowser": (cookies_mode,)}
    return {}


def download_audio(job, url, workdir, cookies_mode):
    def hook(d):
        if job["cancel"]:
            raise Cancelled()
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            if total:
                job["dl"] = min(1.0, (d.get("downloaded_bytes") or 0) / total)

    opts = {
        "format": "worstaudio/bestaudio/worst/best",  # smallest audio is plenty for speech and fastest to fetch
        "outtmpl": str(workdir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "progress_hooks": [hook],
        "socket_timeout": 20,
        "retries": 5,
        "fragment_retries": 5,
        "concurrent_fragment_downloads": 4,
        "restrictfilenames": True,
    }
    opts.update(cookie_opts(cookies_mode))

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    if info and info.get("entries"):
        entries = [e for e in info["entries"] if e]
        info = entries[0] if entries else info
    files = [p for p in workdir.iterdir() if p.is_file() and p.suffix not in (".part", ".ytdl", ".json")]
    if not files:
        raise RuntimeError("Audio could not be fetched from this link.")
    path = max(files, key=lambda p: p.stat().st_size)
    return path, (info or {})


# ----------------------------------------------------------------------------
# Instant mode: reuse YouTube's own captions (json3 has millisecond timing)
# ----------------------------------------------------------------------------
def parse_json3(data, with_words):
    out = []
    for ev in data.get("events", []):
        parts = ev.get("segs")
        if not parts or "tStartMs" not in ev:
            continue
        text = "".join(p.get("utf8", "") for p in parts).replace("\n", " ").strip()
        if not text:
            continue
        t0 = ev["tStartMs"]
        start = t0 / 1000.0
        dur = ev.get("dDurationMs") or 0
        end = (t0 + dur) / 1000.0
        item = {"s": round(start, 3), "e": round(max(end, start), 3), "t": re.sub(r"\s+", " ", text)}
        if with_words:
            words = []
            for p in parts:
                w = (p.get("utf8", "") or "").replace("\n", " ").strip()
                if w:
                    words.append({"s": round((t0 + p.get("tOffsetMs", 0)) / 1000.0, 3), "e": 0, "w": w})
            if len(words) > 1:
                for i, w in enumerate(words):
                    w["e"] = words[i + 1]["s"] if i + 1 < len(words) else item["e"]
                    if w["e"] < w["s"]:
                        w["e"] = w["s"]
                item["w"] = words
        out.append(item)
    for i in range(len(out) - 1):  # rolling captions overlap; trim so lines do not overlap
        if out[i + 1]["s"] < out[i]["e"] and out[i + 1]["s"] > out[i]["s"]:
            out[i]["e"] = out[i + 1]["s"]
            if out[i].get("w"):
                for w in out[i]["w"]:
                    w["e"] = min(w["e"], out[i]["e"])
                    w["s"] = min(w["s"], out[i]["e"])
    return out


def pick_caption_track(info, lang_pref):
    subs = info.get("subtitles") or {}
    autos = info.get("automatic_captions") or {}
    orig = (info.get("language") or "").split("-")[0].lower()
    want = lang_pref if lang_pref not in ("auto", "hi-latin") else orig
    order = []  # (language label, formats list)
    if want:
        for k, v in subs.items():
            if k.split("-")[0].lower() == want:
                order.append((want, v))
        if autos.get(want + "-orig"):
            order.append((want, autos[want + "-orig"]))
        if want == orig and autos.get(want):
            order.append((want, autos[want]))
    else:
        for k, v in subs.items():
            order.append((k.split("-")[0], v))
            break
        for k, v in autos.items():
            if k.endswith("-orig"):
                order.append((k.split("-")[0], v))
                break
    for label, formats in order:
        for f in formats or []:
            if f.get("ext") == "json3" and f.get("url"):
                return f["url"], label
    return None, ""


def try_youtube_captions(job, url, opts):
    """Returns True when the job was filled from YouTube captions; False means: use Whisper."""
    if not re.search(r"(youtube\.com|youtu\.be)", url, re.I) or opts["language"] == "hi-latin":
        return False
    try:
        base = {
            "quiet": True, "no_warnings": True, "noplaylist": True,
            "socket_timeout": 20, "skip_download": True,
        }
        base.update(cookie_opts(opts["cookies"]))
        with yt_dlp.YoutubeDL(base) as ydl:
            info = ydl.extract_info(url, download=False)
            if info and info.get("entries"):
                info = [e for e in info["entries"] if e][0]
            track_url, label = pick_caption_track(info or {}, opts["language"])
            if not track_url:
                return False
            raw = ydl.urlopen(track_url).read()
        segs = parse_json3(json.loads(raw.decode("utf-8")), opts["words"])
        if len(segs) < 2:
            return False
        job["segments"].extend(segs)
        job["title"] = info.get("title") or url
        job["duration"] = round(float(info.get("duration") or segs[-1]["e"]), 3)
        job["language"] = label or (info.get("language") or "")
        job["lang_prob"] = 0
        job["source"] = "YouTube captions"
        job["engine"] = "instant"
        return True
    except Exception:
        job["segments"].clear()
        return False


def transcribe_file(job, path, opts):
    job["status"] = "loading_model"
    job["message"] = f"Loading model '{opts['model']}' (first run downloads it once)"
    model = load_model(opts["model"])
    job["device"] = STATE["device"]

    job["status"] = "transcribing"
    job["message"] = "Decoding audio and detecting speech (big files need a minute)"

    language = None
    prompt = None
    if opts["language"] == "hi-latin":
        language = "hi"
        prompt = "Namaste dosto, aaj hum is video me baat karenge. Kya haal hai? Main theek hoon, aap batao."
    elif opts["language"] != "auto":
        language = opts["language"]

    beam = 5 if opts["accurate"] else 1
    use_batched = bool(opts.get("batched")) and BatchedInferencePipeline is not None and opts["vad"]

    if use_batched:
        pipe = get_pipeline(opts["model"], model)
        segments, info = pipe.transcribe(
            str(path),
            language=language,
            task="transcribe",
            beam_size=beam,
            batch_size=batch_size(),
            word_timestamps=opts["words"],
            initial_prompt=prompt,
            without_timestamps=False,
        )
    else:
        segments, info = model.transcribe(
            str(path),
            language=language,
            task="transcribe",
            beam_size=beam,
            vad_filter=opts["vad"],
            word_timestamps=opts["words"],
            initial_prompt=prompt,
            condition_on_previous_text=False,
        )
    job["engine"] = "turbo" if use_batched else "standard"
    job["message"] = "Transcribing"
    job["duration"] = round(info.duration or 0, 3)
    job["language"] = info.language
    job["lang_prob"] = round(info.language_probability or 0, 3)

    for seg in segments:
        if job["cancel"]:
            raise Cancelled()
        item = {
            "s": round(seg.start, 3),
            "e": round(seg.end, 3),
            "t": (seg.text or "").strip(),
        }
        if opts["words"] and seg.words:
            item["w"] = [
                {"s": round(w.start, 3), "e": round(w.end, 3), "w": w.word.strip()}
                for w in seg.words
                if w.word.strip()
            ]
        job["segments"].append(item)
        if job["duration"]:
            job["progress"] = min(1.0, seg.end / job["duration"])
        if use_batched and not opts["words"] and len(job["segments"]) == 4:
            d = sorted(x["e"] - x["s"] for x in job["segments"])
            if (d[1] + d[2]) / 2 > 20:  # chunk-sized segments = timestamps not fine enough
                raise CoarseTimestamps()


def run_job(job_id, kind, source, opts):
    job = JOBS[job_id]
    workdir = Path(job["workdir"])
    t0 = time.time()
    try:
        if job["cancel"]:
            raise Cancelled()
        path = None
        captions_done = False
        if kind == "url":
            if opts.get("captions"):
                job["status"] = "downloading"
                job["message"] = "Checking for YouTube captions"
                captions_done = try_youtube_captions(job, source, opts)
            if not captions_done:
                job["status"] = "downloading"
                job["message"] = "Fetching audio only (no video download)"
                path, info = download_audio(job, source, workdir, opts["cookies"])
                job["title"] = info.get("title") or source
                job["source_duration"] = info.get("duration")
        else:
            path = Path(source)

        if not captions_done:
            for attempt in range(3):
                try:
                    job["segments"].clear()
                    job["progress"] = 0
                    transcribe_file(job, path, opts)
                    break
                except Cancelled:
                    raise
                except Exception as exc:
                    if attempt < 2 and STATE["device"] == "cuda" and looks_like_cuda_problem(exc):
                        STATE["device"], STATE["compute"] = "cpu", "int8"
                        job["message"] = "GPU libraries not found, switching to CPU"
                        continue
                    if attempt < 2 and opts.get("batched"):
                        opts["batched"] = False
                        job["message"] = "Turbo mode not available here, using standard mode"
                        continue
                    raise

        job["progress"] = 1.0
        job["status"] = "done"
        job["message"] = "Done" + (" (used YouTube captions)" if captions_done else "")
    except Cancelled:
        job["status"] = "cancelled"
        job["message"] = "Cancelled"
    except Exception as exc:
        if job["cancel"]:
            job["status"] = "cancelled"
            job["message"] = "Cancelled"
        else:
            job["status"] = "error"
            job["error"] = friendly_error(exc)
    finally:
        job["elapsed"] = round(time.time() - t0, 2)
        shutil.rmtree(workdir, ignore_errors=True)


def prune_jobs():
    if len(JOBS) <= 30:
        return
    finished = [k for k, v in JOBS.items() if v["status"] in ("done", "error", "cancelled")]
    for k in finished[: len(JOBS) - 30]:
        JOBS.pop(k, None)


# ----------------------------------------------------------------------------
# API
# ----------------------------------------------------------------------------
app = FastAPI(title="Local Video Transcriber")


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "device": STATE["device"],
        "compute": STATE["compute"],
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "cookies_txt": COOKIES_TXT.exists(),
        "yt_dlp": getattr(yt_dlp.version, "__version__", ""),
    }


@app.post("/api/transcribe")
def start_transcribe(
    url: str = Form(""),
    model: str = Form("small"),
    language: str = Form("auto"),
    accurate: str = Form("0"),
    vad: str = Form("1"),
    words: str = Form("1"),
    cookies: str = Form("none"),
    captions: str = Form("1"),
    turbo: str = Form("1"),
    path: str = Form(""),
    file: Optional[UploadFile] = File(None),
):
    url = (url or "").strip()
    local_path = (path or "").strip().strip('"').strip("'")
    has_file = file is not None and bool(file.filename)
    if not url and not has_file and not local_path:
        return JSONResponse({"error": "Paste a link or choose a file."}, status_code=400)
    if local_path and not has_file and not Path(local_path).is_file():
        return JSONResponse({"error": "File not found at that path. Check the path and try again."}, status_code=400)
    if model not in ALLOWED_MODELS:
        model = "small"

    prune_jobs()
    job_id = uuid.uuid4().hex[:12]
    workdir = Path(tempfile.mkdtemp(prefix="transcriber_"))

    if local_path and not has_file:
        kind, source, title = "file", str(Path(local_path)), Path(local_path).name
    elif has_file:
        suffix = Path(file.filename).suffix[:10] or ".bin"
        dest = workdir / f"upload{suffix}"
        with open(dest, "wb") as out:
            shutil.copyfileobj(file.file, out, 1024 * 1024)
        kind, source, title = "file", str(dest), file.filename
    else:
        kind, source, title = "url", url, url

    opts = {
        "model": model,
        "language": language,
        "accurate": accurate == "1",
        "vad": vad == "1",
        "words": words == "1",
        "cookies": cookies,
        "captions": captions == "1",
        "batched": turbo == "1",
    }
    JOBS[job_id] = {
        "id": job_id,
        "status": "queued",
        "message": "Waiting in queue",
        "progress": 0.0,
        "dl": 0.0,
        "title": title,
        "duration": 0,
        "language": "",
        "lang_prob": 0,
        "device": STATE["device"],
        "error": "",
        "source": "",
        "engine": "",
        "elapsed": 0,
        "segments": [],
        "cancel": False,
        "workdir": str(workdir),
        "started": time.time(),
    }
    EXECUTOR.submit(run_job, job_id, kind, source, opts)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str, since: int = 0):
    job = JOBS.get(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    segs = job["segments"]
    live_elapsed = job["elapsed"] or round(time.time() - job["started"], 1)
    return {
        "status": job["status"],
        "message": job["message"],
        "progress": job["progress"],
        "dl": job["dl"],
        "title": job["title"],
        "duration": job["duration"],
        "language": job["language"],
        "lang_prob": job["lang_prob"],
        "device": job["device"],
        "error": job["error"],
        "source": job["source"],
        "engine": job["engine"],
        "elapsed": live_elapsed,
        "total": len(segs),
        "segments": segs[since:],
    }


PING = {"t": None}


@app.get("/api/ping")
def ping():
    PING["t"] = time.time()
    return {"ok": True}


def idle_watch():
    """Launcher mode only: quit by itself when the app window is closed and nothing is running."""
    started = time.time()
    while True:
        time.sleep(10)
        busy = any(j["status"] in ("queued", "downloading", "loading_model", "transcribing") for j in JOBS.values())
        if busy:
            continue
        last = PING["t"] or started
        limit = 180 if PING["t"] else 240
        if time.time() - last > limit:
            os._exit(0)


@app.post("/api/jobs/{job_id}/cancel")
def job_cancel(job_id: str):
    job = JOBS.get(job_id)
    if job:
        job["cancel"] = True
    return {"ok": True}


if __name__ == "__main__":
    print("")
    print(f"  Local Video Transcriber  ->  http://127.0.0.1:{PORT}")
    print(f"  Device: {STATE['device']} ({STATE['compute']})  |  CPU threads: {CPU_THREADS}")
    print("  Press Ctrl+C to stop.")
    print("")
    if os.environ.get("NO_BROWSER") != "1":
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    if os.environ.get("AUTO_QUIT") == "1":
        threading.Thread(target=idle_watch, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")