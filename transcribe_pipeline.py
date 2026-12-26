#!/usr/bin/env python3
"""
Pipelined faster-whisper transcription runner for GS Economy UPSC lectures.
- Skips lectures 01-10 completely.
- Processes 11..63 + Prelims Sprint 31, 32, 33, 34, 36 (58 videos total).
- Extracts 16kHz mono WAV for video N+1 in parallel while transcribing video N on GPU.
- Writes transcripts atomically (.tmp -> .txt) and deletes temp WAV immediately.
- Formats output into clean, readable prose paragraphs (no noisy timestamps).
- Updates /content/transcribe_state.json and /content/transcribe.log for the live dashboard.
"""

import argparse
import concurrent.futures
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

# Ensure cuBLAS 12 / CUDA runtime 12 libs are discoverable by ctranslate2 on CUDA 13 images
import ctypes as _ctypes
for _pkg_sub in ("nvidia/cublas/lib", "nvidia/cuda_runtime/lib"):
    for _base in ("/usr/local/lib/python3.13/dist-packages", "/usr/local/lib/python3.12/dist-packages", "/usr/local/lib/python3.11/dist-packages"):
        _d = Path(_base) / _pkg_sub
        if _d.is_dir():
            for _so in sorted(_d.glob("*.so*")):
                try:
                    _ctypes.CDLL(str(_so), mode=_ctypes.RTLD_GLOBAL)
                except OSError:
                    pass

SOURCE_DIR = Path("/content/drive/MyDrive/GS Economy")
OUTPUT_DIR = SOURCE_DIR / "transcripts"
TMP_DIR = Path("/content/transcribe_tmp")
STATE_FILE = Path("/content/transcribe_state.json")
LOG_FILE = Path("/content/transcribe.log")
DURATIONS_CACHE = Path("/content/video_durations.json")

# Optional Hinglish Romanizer (keeps every Hindi word in English/Roman script without dropping anything)
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, "/content")
    from hinglish import to_hinglish as _to_hinglish
except Exception:
    _to_hinglish = None

INITIAL_PROMPT = (
    "Welcome to this UPSC GS Economy lecture in Indian English. Today we will discuss "
    "monetary policy and fiscal policy using examples from the RBI, MPC, NCERT, Prelims, "
    "and Mains. Key concepts include CRR, SLR, NDTL, repo rate, reverse repo rate, SDF, "
    "MSF, bank rate, OMO, LAF, basis points, cash reserve ratio, statutory liquidity ratio, "
    "priority sector lending or PSL, GDP, GNP, NNP, inflation, deflation, stagflation, CPI, "
    "WPI, MSP, balance of payments, current account deficit, capital account, IMF, World Bank, "
    "WTO, SEBI, NABARD, SIDBI, gross NPA, Basel III, fiscal deficit, primary deficit, revenue "
    "deficit, GST, FRBM, Finance Commission, NITI Aayog, exchange rate, rupees, crore, lakh, "
    "dollar, and forex reserves."
)

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]+")
INLINE_REPEAT_RE = re.compile(r"\b([^\s,]{1,24}(?:[,\s]+[^\s,]{1,24}){0,5})(?:[,\s]+\1){3,}(?:[,\s]+[^\s,]{0,2})?", re.IGNORECASE)
DOLLAR_REPEAT_RE = re.compile(r"(\$\d+(?:\.\d+)?)(?:[,\s]+\1){3,}(?:[,\s]+\$)?")
MAIN_NUM_RE = re.compile(r"^(\d+)\.\s+")
SPRINT_NUM_RE = re.compile(r"^Prelims Sprint\s+(\d+)\.", re.IGNORECASE)

STOP_REQUESTED = False
LOG_LOCK = threading.Lock()
STATE_LOCK = threading.Lock()


def log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    with LOG_LOCK:
        print(line, flush=True)
        try:
            with LOG_FILE.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass


def handle_signal(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    log(f"WARN: Received signal {signum}; will stop cleanly after current step.")


def discover_videos(source_dir: Path, output_dir: Path, skip_numbered_upto: int = 10) -> List[Dict]:
    main_vids = []
    sprint_vids = []
    other_vids = []
    for p in source_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() not in (".mp4", ".mov", ".mkv", ".webm"):
            continue
        m_main = MAIN_NUM_RE.match(p.name)
        if m_main:
            num = int(m_main.group(1))
            if skip_numbered_upto > 0 and num <= skip_numbered_upto:
                continue  # Already transcribed; never touch
            main_vids.append((num, p))
            continue
        m_sprint = SPRINT_NUM_RE.match(p.name)
        if m_sprint:
            num = int(m_sprint.group(1))
            sprint_vids.append((num, p))
            continue
        other_vids.append(p)
    main_vids.sort(key=lambda x: x[0])
    sprint_vids.sort(key=lambda x: x[0])
    other_vids.sort(key=lambda x: x.name.lower())
    ordered = [p for _, p in main_vids] + [p for _, p in sprint_vids] + other_vids

    items = []
    for idx, p in enumerate(ordered, start=1):
        out_path = output_dir / f"{p.stem}.txt"
        items.append(
            {
                "index": idx,
                "filename": p.name,
                "stem": p.stem,
                "video_path": str(p),
                "output_path": str(out_path),
                "duration_sec": None,
                "status": "queued",
                "progress": 0.0,
                "processed_sec": 0.0,
                "speed_x": None,
                "elapsed_sec": 0.0,
                "segments": 0,
                "words": 0,
                "output_bytes": 0,
                "devanagari_count": 0,
                "deduped_segments": 0,
                "error": None,
            }
        )
    return items


def load_durations_cache() -> Dict[str, float]:
    if DURATIONS_CACHE.exists():
        try:
            return json.loads(DURATIONS_CACHE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_durations_cache(cache: Dict[str, float]):
    try:
        tmp = DURATIONS_CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        os.replace(tmp, DURATIONS_CACHE)
    except Exception:
        pass


def ffprobe_duration(video_path: str) -> Optional[float]:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v", "error",
                "-err_detect", "ignore_err",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                video_path,
            ],
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        val = float(out.decode("utf-8").strip())
        return val if val > 0 else None
    except Exception:
        return None


def probe_durations_background(items: List[Dict], state: Dict, save_fn):
    cache = load_durations_cache()
    changed = False
    for it in items:
        if STOP_REQUESTED:
            break
        fn = it["filename"]
        if fn in cache and cache[fn] > 0:
            with STATE_LOCK:
                it["duration_sec"] = cache[fn]
            continue
        dur = ffprobe_duration(it["video_path"])
        if dur:
            cache[fn] = round(dur, 2)
            changed = True
            with STATE_LOCK:
                it["duration_sec"] = round(dur, 2)
            save_fn()
    if changed:
        save_durations_cache(cache)
    save_fn()


def extract_audio_wav(video_path: str, wav_path: Path) -> Tuple[Path, float]:
    """Extract 16kHz mono PCM WAV atomically with ffmpeg, tolerating minor MP4 header quirks."""
    t0 = time.time()
    part_path = wav_path.with_suffix(".wav.part")
    attempts = [
        [
            "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
            "-threads", "1",
            "-err_detect", "ignore_err",
            "-i", video_path,
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav",
            str(part_path),
        ],
        [
            "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
            "-threads", "1",
            "-fflags", "+genpts+igndts+discardcorrupt",
            "-err_detect", "ignore_err",
            "-i", video_path,
            "-map", "0:a:0",
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav",
            str(part_path),
        ],
    ]
    last_err = ""
    for i, cmd in enumerate(attempts):
        if part_path.exists():
            part_path.unlink(missing_ok=True)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and part_path.exists() and part_path.stat().st_size >= 1024:
            os.replace(part_path, wav_path)
            return wav_path, time.time() - t0
        last_err = f"attempt {i+1} rc={proc.returncode}: {proc.stderr.strip()[:350]}"
        part_path.unlink(missing_ok=True)
    raise RuntimeError(f"ffmpeg failed ({last_err})")


def wav_duration_sec(wav_path: Path) -> float:
    # 16kHz mono s16le = 32000 bytes/sec, minus 44-byte header approx
    sz = max(0, wav_path.stat().st_size - 44)
    return sz / 32000.0


def load_wav_float32(wav_path: Path) -> np.ndarray:
    """Read 16kHz mono PCM s16le WAV directly via stdlib wave (bypasses PyAV API break)."""
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getframerate() != 16000 or wf.getsampwidth() != 2:
            raise RuntimeError(
                f"Unexpected WAV format: ch={wf.getnchannels()} sr={wf.getframerate()} sw={wf.getsampwidth()}"
            )
        pcm = wf.readframes(wf.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def collapse_inline_repetitions(text: str) -> Tuple[str, int]:
    """Collapse runaway token/phrase repetition loops inside a single Whisper segment."""
    count = 0
    def _repl(m):
        nonlocal count
        count += 1
        return m.group(1)
    text = DOLLAR_REPEAT_RE.sub(_repl, text)
    text = INLINE_REPEAT_RE.sub(_repl, text)
    # Clean stray trailing ' $' left if a loop got truncated
    text = re.sub(r",\s*\$(?=\s|$)", "", text)
    return text, count


def format_paragraphs(
    segments: List[Tuple[float, float, str]],
    devanagari_mode: str = "strip",
) -> Tuple[str, int, int]:
    """
    Join segments into clean readable paragraphs (plain text, no timestamps).
    devanagari_mode:
      - 'strip': remove Devanagari chars (English-only lectures)
      - 'romanize': convert Devanagari -> readable Hinglish ASCII script (lossless!)
      - 'keep': preserve Devanagari verbatim
    Returns (text, devanagari_char_count_seen, deduped_count).
    """
    paragraphs: List[str] = []
    cur_parts: List[str] = []
    cur_words = 0
    prev_end: Optional[float] = None
    prev_norm = ""
    repeat_streak = 0
    deduped = 0
    devanagari_count = 0

    for start, end, raw_text in segments:
        txt = re.sub(r"\s+", " ", (raw_text or "").replace("\ufffd", "").strip())
        if not txt:
            continue
        dev_matches = DEVANAGARI_RE.findall(txt)
        if dev_matches:
            devanagari_count += sum(len(m) for m in dev_matches)
            if devanagari_mode == "strip":
                txt = re.sub(r"\s+", " ", DEVANAGARI_RE.sub("", txt)).strip()
                if not txt:
                    continue
            elif devanagari_mode == "romanize":
                if _to_hinglish is None:
                    raise RuntimeError("hinglish.py not found for romanize mode")
                txt = re.sub(r"\s+", " ", _to_hinglish(txt)).strip()
                if not txt:
                    continue
            # 'keep' leaves txt untouched

        txt, inline_fixes = collapse_inline_repetitions(txt)
        if inline_fixes:
            deduped += inline_fixes

        norm = re.sub(r"[^a-z0-9]+", " ", txt.lower()).strip()
        if norm and norm == prev_norm:
            repeat_streak += 1
            if repeat_streak >= 2:
                deduped += 1
                continue
        else:
            repeat_streak = 0
            prev_norm = norm

        gap = (start - prev_end) if prev_end is not None else 0.0
        ends_sent = bool(cur_parts) and cur_parts[-1].endswith((".", "?", "!"))

        if cur_parts and ((gap >= 2.2 and cur_words >= 25) or (cur_words >= 100 and ends_sent) or cur_words >= 150):
            paragraphs.append(" ".join(cur_parts))
            cur_parts = []
            cur_words = 0

        cur_parts.append(txt)
        cur_words += len(txt.split())
        prev_end = end

    if cur_parts:
        paragraphs.append(" ".join(cur_parts))

    final_text = "\n\n".join(p.strip() for p in paragraphs if p.strip()).strip() + "\n"
    return final_text, devanagari_count, deduped


def write_atomic(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp"
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def is_completed_output(path: Path) -> bool:
    try:
        return path.exists() and path.is_file() and path.stat().st_size > 50
    except Exception:
        return False


def main():
    global SOURCE_DIR, OUTPUT_DIR, STATE_FILE, LOG_FILE, DURATIONS_CACHE
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", default=str(SOURCE_DIR))
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--title", default="GS Economy Lecture Transcription")
    parser.add_argument("--skip-numbered-upto", type=int, default=10, help="Skip videos numbered <= N (0 to include all)")
    parser.add_argument("--prompt", default="", help="Custom initial_prompt override")
    parser.add_argument("--devanagari-mode", default="strip", choices=["strip", "romanize", "keep"])
    parser.add_argument("--multilingual", action="store_true", help="Enable per-chunk multilingual detection")
    parser.add_argument("--durations-cache", default=str(DURATIONS_CACHE))
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    parser.add_argument("--language", default="en", help="Language code or 'auto' for auto-detect")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=0, help="0 = standard WhisperModel; >0 = BatchedInferencePipeline")
    parser.add_argument("--vad-min-silence-ms", type=int, default=500)
    parser.add_argument("--only", type=str, default="", help="Comma-separated 1-based lecture indices or exact prefix tokens")
    parser.add_argument("--limit", type=int, default=0, help="Max number of uncompleted videos to process in this run (0 = all)")
    parser.add_argument("--overwrite", action="store_true", help="Re-transcribe even if .txt already exists")
    parser.add_argument("--preview-only", action="store_true", help="List discovered videos and exit")
    args = parser.parse_args()

    SOURCE_DIR = Path(args.source_dir)
    OUTPUT_DIR = Path(args.output_dir) if args.output_dir else (SOURCE_DIR / "transcripts")
    DURATIONS_CACHE = Path(args.durations_cache)
    active_prompt = args.prompt if args.prompt else INITIAL_PROMPT
    lang_cfg = None if (not args.language or args.language.lower() == "auto") else args.language

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    videos = discover_videos(SOURCE_DIR, OUTPUT_DIR, skip_numbered_upto=args.skip_numbered_upto)
    if args.preview_only:
        print(f"Discovered {len(videos)} videos in {SOURCE_DIR}:")
        for v in videos:
            print(f"  {v['index']:2d}. {v['filename']}  ->  {Path(v['output_path']).name}")
        return

    # Populate cached durations & check already completed transcripts
    dur_cache = load_durations_cache()
    for v in videos:
        if v["filename"] in dur_cache:
            v["duration_sec"] = dur_cache[v["filename"]]
        out_p = Path(v["output_path"])
        if not args.overwrite and is_completed_output(out_p):
            v["status"] = "done"
            v["progress"] = 100.0
            v["output_bytes"] = out_p.stat().st_size
            try:
                txt = out_p.read_text(encoding="utf-8", errors="ignore")
                v["words"] = len(txt.split())
                v["devanagari_count"] = sum(len(m) for m in DEVANAGARI_RE.findall(txt))
            except Exception:
                pass

    # Filter which ones to run in this invocation
    only_tokens = [t.strip() for t in args.only.split(",") if t.strip()]
    def matches_only(v: Dict) -> bool:
        if not only_tokens:
            return True
        for tok in only_tokens:
            if tok.isdigit():
                if v["index"] == int(tok) or v["filename"].startswith(f"{tok}. "):
                    return True
                continue
            if tok.lower() in v["filename"].lower():
                return True
        return False

    todo = [v for v in videos if matches_only(v) and (args.overwrite or v["status"] != "done")]
    if args.limit > 0:
        todo = todo[: args.limit]

    run_start = time.time()
    state = {
        "title": args.title,
        "status": "starting",
        "model": args.model,
        "compute_type": args.compute_type,
        "task": args.task,
        "language": lang_cfg or "auto",
        "devanagari_mode": args.devanagari_mode,
        "beam_size": args.beam_size,
        "batch_size": args.batch_size,
        "total_videos": len(videos),
        "completed_videos": sum(1 for v in videos if v["status"] == "done"),
        "error_videos": 0,
        "overall_progress_pct": 0.0,
        "avg_speed_x": 0.0,
        "eta_sec": 0.0,
        "elapsed_sec": 0.0,
        "processed_audio_sec": 0.0,
        "total_audio_sec": 0.0,
        "known_duration_count": 0,
        "prefetch_status": "idle",
        "active": None,
        "videos": videos,
        "updated_at": time.time(),
    }

    last_write_ts = [0.0]
    speed_samples: List[Tuple[float, float]] = []  # (audio_sec, wall_sec)

    def recompute_and_save(force: bool = False):
        now = time.time()
        if not force and (now - last_write_ts[0]) < 1.2:
            return
        with STATE_LOCK:
            done_cnt = sum(1 for v in videos if v["status"] == "done")
            err_cnt = sum(1 for v in videos if v["status"] == "error")
            known_durs = [v["duration_sec"] for v in videos if v["duration_sec"]]
            tot_known = sum(known_durs)
            avg_dur = (tot_known / len(known_durs)) if known_durs else 5400.0
            est_total_dur = sum((v["duration_sec"] or avg_dur) for v in videos)

            proc_audio = 0.0
            for v in videos:
                d = v["duration_sec"] or avg_dur
                if v["status"] == "done":
                    proc_audio += d
                elif v["status"] in ("transcribing", "writing"):
                    proc_audio += min(d, max(0.0, v["processed_sec"]))

            overall_pct = (proc_audio / est_total_dur * 100.0) if est_total_dur > 0 else 0.0

            # Speed from completed runs in this session + active sample if available
            tot_s_audio = sum(a for a, _ in speed_samples)
            tot_s_wall = sum(w for _, w in speed_samples)
            act = state.get("active")
            if act and act.get("speed_x") and act.get("processed_sec", 0) > 60:
                tot_s_audio += act["processed_sec"]
                tot_s_wall += act["processed_sec"] / max(0.1, act["speed_x"])
            avg_spd = (tot_s_audio / tot_s_wall) if tot_s_wall > 0 else 0.0

            rem_audio = max(0.0, est_total_dur - proc_audio)
            eta = (rem_audio / avg_spd) if avg_spd > 0 else 0.0

            state["completed_videos"] = done_cnt
            state["error_videos"] = err_cnt
            state["known_duration_count"] = len(known_durs)
            state["total_audio_sec"] = round(tot_known, 1)
            state["processed_audio_sec"] = round(proc_audio, 1)
            state["overall_progress_pct"] = round(min(100.0, overall_pct), 2)
            state["avg_speed_x"] = round(avg_spd, 2)
            state["eta_sec"] = round(eta, 1)
            state["elapsed_sec"] = round(now - run_start, 1)
            state["updated_at"] = now

            tmp_s = STATE_FILE.with_suffix(".tmp")
            tmp_s.write_text(json.dumps(state), encoding="utf-8")
            os.replace(tmp_s, STATE_FILE)
            last_write_ts[0] = now

    recompute_and_save(force=True)

    # Probe remaining durations in background thread (only when running full/multi batch)
    if len(todo) > 1 or not args.only:
        probe_thread = threading.Thread(
            target=probe_durations_background, args=(videos, state, recompute_and_save), daemon=True
        )
        probe_thread.start()

    if not todo:
        log("Nothing to transcribe — all matching targets already completed!")
        state["status"] = "completed"
        recompute_and_save(force=True)
        return

    log(
        f"Starting transcription run: {len(todo)} video(s) queued | "
        f"model={args.model} | compute={args.compute_type} | task={args.task} | "
        f"lang={args.language or 'auto'} | beam={args.beam_size} | batch={args.batch_size}"
    )

    from faster_whisper import WhisperModel, BatchedInferencePipeline

    t_load = time.time()
    log(f"Loading faster-whisper model '{args.model}' on CUDA ({args.compute_type})...")
    base_model = WhisperModel(args.model, device="cuda", compute_type=args.compute_type)
    if args.batch_size > 0:
        model = BatchedInferencePipeline(model=base_model)
    else:
        model = base_model
    log(f"Model loaded in {time.time() - t_load:.1f}s")

    state["status"] = "running"
    recompute_and_save(force=True)

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    prefetch_futures: Dict[int, concurrent.futures.Future] = {}

    def submit_prefetch(v: Dict):
        wav_path = TMP_DIR / f"vid_{v['index']:02d}.wav"
        with STATE_LOCK:
            if v["status"] == "queued":
                v["status"] = "prefetching"
            state["prefetch_status"] = f"Extracting #{v['index']} {v['filename'][:45]}"
        recompute_and_save(force=True)
        return executor.submit(extract_audio_wav, v["video_path"], wav_path)

    # Kick off prefetch for the first video
    if todo:
        prefetch_futures[todo[0]["index"]] = submit_prefetch(todo[0])

    try:
        for pos, v in enumerate(todo):
            if STOP_REQUESTED:
                break

            idx = v["index"]
            out_path = Path(v["output_path"])
            wav_path = TMP_DIR / f"vid_{idx:02d}.wav"

            # Wait for current video's audio extraction
            with STATE_LOCK:
                v["status"] = "extracting_audio"
                v["error"] = None
                state["active"] = {
                    "index": idx,
                    "filename": v["filename"],
                    "stage": "extracting_audio",
                    "progress": 0.0,
                    "processed_sec": 0.0,
                    "duration_sec": v["duration_sec"] or 0.0,
                    "speed_x": 0.0,
                    "segments": 0,
                    "words": 0,
                    "latest_text": "Extracting 16kHz mono audio with ffmpeg...",
                }
            recompute_and_save(force=True)

            try:
                fut = prefetch_futures.pop(idx, None)
                if fut is None:
                    log(f"Extracting audio for #{idx}: {v['filename']}")
                    wav_path, ext_sec = extract_audio_wav(v["video_path"], wav_path)
                else:
                    log(f"Waiting for audio prefetch #{idx}: {v['filename']}")
                    wav_path, ext_sec = fut.result()

                audio_dur = wav_duration_sec(wav_path)
                with STATE_LOCK:
                    v["duration_sec"] = round(audio_dur, 2)
                log(
                    f"Audio ready for #{idx} ({audio_dur/60:.1f} min, "
                    f"{wav_path.stat().st_size/1e6:.1f} MB) in {ext_sec:.1f}s"
                )

                # Cache duration right away
                dc = load_durations_cache()
                dc[v["filename"]] = round(audio_dur, 2)
                save_durations_cache(dc)

                # Immediately launch prefetch for N+1 while GPU transcribes N!
                if pos + 1 < len(todo) and not STOP_REQUESTED:
                    nxt = todo[pos + 1]
                    if nxt["index"] not in prefetch_futures:
                        prefetch_futures[nxt["index"]] = submit_prefetch(nxt)
                else:
                    with STATE_LOCK:
                        state["prefetch_status"] = "none (last video)"

                # Transcribe on GPU
                t_vid = time.time()
                with STATE_LOCK:
                    v["status"] = "transcribing"
                    state["active"].update(
                        {
                            "stage": "transcribing",
                            "duration_sec": round(audio_dur, 2),
                            "latest_text": "Starting GPU transcription...",
                        }
                    )
                recompute_and_save(force=True)

                lang_arg = lang_cfg
                kw = dict(
                    task=args.task,
                    language=lang_arg,
                    beam_size=args.beam_size,
                    initial_prompt=active_prompt,
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=args.vad_min_silence_ms, speech_pad_ms=250),
                    condition_on_previous_text=False,
                    without_timestamps=False,
                    repetition_penalty=1.08,
                    compression_ratio_threshold=2.2,
                )
                if args.multilingual:
                    kw["multilingual"] = True
                if args.batch_size > 0:
                    kw["batch_size"] = args.batch_size
                    # BatchedInferencePipeline handles condition_on_previous_text internally
                    kw.pop("condition_on_previous_text", None)

                audio_arr = load_wav_float32(wav_path)
                segments_gen, info = model.transcribe(audio_arr, **kw)
                log(
                    f"Transcribing #{idx} | detected_lang={info.language} "
                    f"(p={info.language_probability:.2f}) | audio={audio_dur/60:.1f}m"
                )

                collected: List[Tuple[float, float, str]] = []
                word_count = 0
                seg_count = 0

                for seg in segments_gen:
                    if STOP_REQUESTED:
                        break
                    txt = (seg.text or "").strip()
                    collected.append((float(seg.start), float(seg.end), txt))
                    seg_count += 1
                    word_count += len(txt.split())

                    elapsed = max(0.1, time.time() - t_vid)
                    pos_sec = min(audio_dur, float(seg.end))
                    pct = (pos_sec / audio_dur * 100.0) if audio_dur > 0 else 0.0
                    spd = pos_sec / elapsed

                    if _to_hinglish and args.devanagari_mode == "romanize":
                        live_snippet = _to_hinglish(txt)[-280:] if txt else ""
                    else:
                        live_snippet = txt[-280:] if txt else ""
                    with STATE_LOCK:
                        v["processed_sec"] = round(pos_sec, 1)
                        v["progress"] = round(min(99.5, pct), 1)
                        v["speed_x"] = round(spd, 2)
                        v["elapsed_sec"] = round(elapsed, 1)
                        v["segments"] = seg_count
                        v["words"] = word_count
                        state["active"].update(
                            {
                                "progress": v["progress"],
                                "processed_sec": v["processed_sec"],
                                "speed_x": v["speed_x"],
                                "segments": seg_count,
                                "words": word_count,
                                "latest_text": live_snippet,
                            }
                        )
                    recompute_and_save(force=False)

                if STOP_REQUESTED:
                    with STATE_LOCK:
                        v["status"] = "queued"
                        v["progress"] = 0.0
                    recompute_and_save(force=True)
                    log(f"WARN: Stopped during #{idx}; leaving incomplete video un-saved.")
                    break

                # Format & write atomically
                with STATE_LOCK:
                    v["status"] = "writing"
                    state["active"]["stage"] = "writing"
                recompute_and_save(force=True)

                text_out, dev_cnt, dedup_cnt = format_paragraphs(collected, devanagari_mode=args.devanagari_mode)
                if len(text_out.strip()) < 20:
                    raise RuntimeError("Transcript output unexpectedly empty!")

                write_atomic(out_path, text_out)
                wall_sec = max(0.1, time.time() - t_vid)
                final_spd = audio_dur / wall_sec
                out_bytes = out_path.stat().st_size
                final_words = len(text_out.split())
                speed_samples.append((audio_dur, wall_sec))

                with STATE_LOCK:
                    v["status"] = "done"
                    v["progress"] = 100.0
                    v["processed_sec"] = round(audio_dur, 1)
                    v["speed_x"] = round(final_spd, 2)
                    v["elapsed_sec"] = round(wall_sec, 1)
                    v["segments"] = seg_count
                    v["words"] = final_words
                    v["output_bytes"] = out_bytes
                    v["devanagari_count"] = dev_cnt
                    v["deduped_segments"] = dedup_cnt
                recompute_and_save(force=True)

                warn_bits = []
                if dev_cnt:
                    verb = "romanized" if args.devanagari_mode == "romanize" else ("kept" if args.devanagari_mode == "keep" else "stripped")
                    warn_bits.append(f"{verb} {dev_cnt} Devanagari chars")
                if dedup_cnt:
                    warn_bits.append(f"deduped {dedup_cnt} repeated segs")
                extra = (" | " + ", ".join(warn_bits)) if warn_bits else ""
                log(
                    f"DONE #{idx}: {out_path.name} | {audio_dur/60:.1f}m audio in "
                    f"{wall_sec:.1f}s ({final_spd:.1f}x) | {final_words} words | "
                    f"{out_bytes/1024:.1f} KB{extra}"
                )

            except Exception as e:
                log(f"ERROR #{idx} ({v['filename']}): {e}")
                with STATE_LOCK:
                    v["status"] = "error"
                    v["error"] = str(e)[:300]
                recompute_and_save(force=True)

            finally:
                # Delete temp WAV immediately after each video finishes
                for p in (wav_path, wav_path.with_suffix(".wav.part")):
                    if p.exists():
                        try:
                            p.unlink()
                        except Exception:
                            pass

    finally:
        for fut in prefetch_futures.values():
            fut.cancel()
        executor.shutdown(wait=False)
        # Clean up any leftover temp wavs
        for p in TMP_DIR.glob("*.wav*"):
            try:
                p.unlink()
            except Exception:
                pass

    with STATE_LOCK:
        state["active"] = None
        state["prefetch_status"] = "idle"
        if STOP_REQUESTED:
            state["status"] = "stopped"
        elif all(v["status"] == "done" for v in videos):
            state["status"] = "completed"
        else:
            state["status"] = "idle"
    recompute_and_save(force=True)
    log(
        f"COMPLETED RUN: status={state['status']} | "
        f"done={state['completed_videos']}/{state['total_videos']} | "
        f"errors={state['error_videos']}"
    )


if __name__ == "__main__":
    main()
