#!/usr/bin/env python3
import subprocess, time, wave
from pathlib import Path
import numpy as np
from faster_whisper import WhisperModel, BatchedInferencePipeline

def load_wav_f32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        pcm = wf.readframes(wf.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

WAV = Path("/content/transcribe_tmp/test_11.wav")
CLIP = Path("/content/transcribe_tmp/clip_11.wav")
PROMPT = (
    "UPSC GS Economy lecture in Indian English. Key terms: UPSC, Prelims, Mains, "
    "RBI, Reserve Bank of India, Monetary Policy, MPC, Fiscal Policy, CRR, SLR, "
    "NDTL, Repo Rate, Reverse Repo Rate, SDF, MSF, Bank Rate, OMO, LAF, GDP, "
    "Inflation, CPI, WPI, PSL, Priority Sector Lending, NCERT, MSP, "
    "Balance of Payments, IMF, World Bank, GST, Fiscal Deficit, NPA."
)

# Extract 4-minute sample (from 10:00 to 14:00)
subprocess.run([
    "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
    "-ss", "600", "-t", "240", "-i", str(WAV), "-c", "copy", str(CLIP)
], check=True)
CLIP_AUDIO = load_wav_f32(CLIP)

for compute_type in ("float16", "int8_float16"):
    print(f"\n=== LOADING large-v3-turbo ({compute_type}) ===", flush=True)
    t0 = time.time()
    m = WhisperModel("large-v3-turbo", device="cuda", compute_type=compute_type)
    print(f"Loaded in {time.time()-t0:.1f}s", flush=True)

    if compute_type == "float16":
        for mode, batch_size, beam, task in [
            ("seq_transcribe_b5", 0, 5, "transcribe"),
            ("seq_transcribe_b1", 0, 1, "transcribe"),
            ("seq_translate_b5", 0, 5, "translate"),
            ("batch8_transcribe_b1", 8, 1, "transcribe"),
            ("batch16_transcribe_b1", 16, 1, "transcribe"),
            ("batch8_transcribe_b5", 8, 5, "transcribe"),
        ]:
            runner = BatchedInferencePipeline(m) if batch_size > 0 else m
            kw = dict(
                task=task, language="en", beam_size=beam,
                initial_prompt=PROMPT, vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=250),
                without_timestamps=False,
            )
            if batch_size > 0:
                kw["batch_size"] = batch_size
            else:
                kw["condition_on_previous_text"] = False
            t1 = time.time()
            segs, info = runner.transcribe(CLIP_AUDIO, **kw)
            texts = [s.text.strip() for s in segs if s.text.strip()]
            dt = time.time() - t1
            joined = " ".join(texts)
            print(f"\n[{compute_type} | {mode}] time={dt:.2f}s ({240/dt:.1f}x) words={len(joined.split())}", flush=True)
            print("SAMPLE:", joined[:420], flush=True)
    else:
        runner = BatchedInferencePipeline(m)
        t1 = time.time()
        segs, info = runner.transcribe(
            CLIP_AUDIO, task="transcribe", language="en", beam_size=5,
            initial_prompt=PROMPT, vad_filter=True, batch_size=16,
            vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=250),
        )
        texts = [s.text.strip() for s in segs if s.text.strip()]
        dt = time.time() - t1
        joined = " ".join(texts)
        print(f"\n[{compute_type} | batch16_transcribe_b5] time={dt:.2f}s ({240/dt:.1f}x) words={len(joined.split())}", flush=True)
        print("SAMPLE:", joined[:420], flush=True)
    del m
