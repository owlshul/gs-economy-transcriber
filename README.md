# GS Economy Lecture Transcriber (Colab T4 Pipeline)

High-speed, resumable, pipelined transcription workflow built for transcribing **58 UPSC GS Economics lectures** (Indian English with Hinglish portions) from Google Drive using `faster-whisper` (`large-v3-turbo`) on a Google Colab **Tesla T4 GPU**, with a live dark-mode web dashboard and auto-reconnecting public tunnel.

## Key Features

- **Fast T4 GPU Inference**: Uses `faster-whisper` `large-v3-turbo` (`float16`, `BatchedInferencePipeline`, `batch_size=8`, `beam_size=5`, `vad_filter=True`) — achieving **~67.7x realtime** (a **2h 10m lecture finishes in under 2 minutes**).
- **Overlapped I/O Pipeline**: Extracts 16 kHz mono PCM WAV for video `N+1` via `ffmpeg` on CPU while the GPU transcribes video `N`. Temp audio is deleted immediately after each video finishes.
- **Resumable & Atomic Writes**: Skips any already completed non-empty `.txt` file in `transcripts/`. Writes transcripts atomically (`.tmp` → `fsync` → `os.replace`).
- **Quality-Tuned for UPSC Economics**:
  - Natural sentence-style `initial_prompt` containing UPSC/Indian economy acronyms (`RBI`, `CRR`, `SLR`, `NDTL`, `MSF`, `SDF`, `OMO`, `LAF`, `MPC`, `PSL`, `NCERT`, `MSP`, `GDP`, `CPI`, `WPI`, `IMF`, `GST`, `NPA`, `FRBM`, `NITI Aayog`, etc.) with lowercase nouns to prevent Title-Case mimicry.
  - `repetition_penalty=1.08`, `compression_ratio_threshold=2.2`, and `collapse_inline_repetitions()` to eliminate Whisper silence/pause loops.
  - Clean prose paragraphs (no noisy timestamps), English/Latin script only (Devanagari count logged and stripped if ever emitted).
- **Live Dark-Mode Dashboard + Public Tunnel**:
  - `live_dashboard.py` (`aiohttp`, polls every 5s so tunnels aren't rate-limited): shows overall progress, ETA, avg speed (`x realtime`), GPU util/VRAM/temp/power, active lecture progress & live text snippet, N+1 prefetch status, searchable/filterable 58-lecture table, and live log tail.
  - `tunnel_manager.py`: exposes the dashboard via `cloudflared` quick tunnel (`trycloudflare.com`) with automatic fallback/reconnect via `localhost.run` SSH tunnel.

## T4 Benchmark Results (Lecture #11, 4-min clip)

| Precision | Mode | Time (240s clip) | Speed | Words | Notes |
|---|---|---:|---:|---:|---|
| `float16` | Sequential, `beam=5`, transcribe | 6.34s | 37.9x | 257 | Good accuracy |
| `float16` | Sequential, `beam=1`, transcribe | 5.51s | 43.5x | 257 | Fast |
| `float16` | Sequential, `beam=5`, translate | 4.62s | 51.9x | 239 | Dropped opening phrase |
| `float16` | Batched (`batch=8`), `beam=1` | 2.99s | 80.2x | 257 | Very fast & clean |
| `float16` | Batched (`batch=16`), `beam=1` | 2.83s | 84.8x | 257 | Fastest |
| **`float16`** | **Batched (`batch=8`), `beam=5`** | **3.86s** | **62.2x** | **265** | **Selected: best accuracy & capitalization** |
| `int8_float16` | Batched (`batch=16`), `beam=5` | 4.39s | 54.7x | 252 | Slower than `float16` on T4 Tensor Cores |

Full Lecture #11 validation run (129.8 min / 2h 10m):
- Audio extraction (`ffmpeg`): **33.6s** (249.2 MB temp WAV, deleted immediately after)
- GPU transcription: **115.0s (67.7x realtime)**
- Output: **10,083 words**, **54.1 KB**, **107 clean paragraphs**, **0 Devanagari characters**, **0 repetition loops**
- High term accuracy: `RBI` (191), `Repo` (222), `Reverse Repo` (94), `MSF` (36), `SDF` (29), `Bank Rate` (30), `UPSC` (13), `Prelims` (13), `Gross NPA` (2)

## Compatibility Fixes Included (Colab 2026 / CUDA 13 Images)

1. **`libcublas.so.12` not found**: Colab ships CUDA 13 (`libcublas.so.13`), while `ctranslate2` links against CUDA 12. Fix: install `nvidia-cublas-cu12` and `nvidia-cuda-runtime-cu12`. `transcribe_pipeline.py` automatically preloads them via `ctypes.CDLL(..., RTLD_GLOBAL)` at startup.
2. **PyAV `metadata_errors` TypeError**: `faster-whisper 1.2.1` passes `metadata_errors="ignore"` to `av.open()`, which breaks on newer PyAV releases. Fix: read extracted 16 kHz mono PCM WAV directly into `float32` NumPy arrays using Python's stdlib `wave` module.
3. **MP4 header quirks (`contradictory STSC and STCO`)**: Fixed by adding `-err_detect ignore_err` (and a fallback retry with `-fflags +genpts+igndts+discardcorrupt -map 0:a:0`) in `ffmpeg` and `ffprobe`.
4. **Output muxer error on `.wav.part`**: Added explicit `-f wav` when extracting to temporary `.wav.part` files before atomic rename.

## Setup & Usage (Google Colab T4 Runtime)

```bash
# 1. Verify T4 GPU
nvidia-smi

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Download cloudflared for quick tunnels
curl -sSL -o /content/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
chmod +x /content/cloudflared

# 4. Start live dashboard & public tunnel
python3 live_dashboard.py &
python3 tunnel_manager.py &

# Or backup tunnel directly via localhost.run:
ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -T -R 80:127.0.0.1:8765 nokey@localhost.run

# 5. Preview discovered videos (skips lectures 01-10)
python3 transcribe_pipeline.py --preview-only

# 6. Test Lecture #11 first
python3 transcribe_pipeline.py --only "11. " --limit 1 --model large-v3-turbo --compute-type float16 --batch-size 8 --beam-size 5

# 7. Run full resumable batch (skips completed files automatically)
python3 transcribe_pipeline.py --model large-v3-turbo --compute-type float16 --batch-size 8 --beam-size 5
```

## Files

- `transcribe_pipeline.py` — Main pipelined GPU transcription runner with atomic writes, resumability, repetition/Devanagari cleanup, and live state reporting.
- `live_dashboard.py` — Dark-mode `aiohttp` live progress dashboard (polls `/api/state` every 5s).
- `tunnel_manager.py` — Auto-reconnecting tunnel wrapper (`cloudflared` primary, `localhost.run` fallback).
- `bench_11.py` — Benchmark script comparing `float16` vs `int8_float16`, sequential vs batched, `beam_size=1` vs `5`, and `transcribe` vs `translate`.
- `requirements.txt` — Python dependencies.
