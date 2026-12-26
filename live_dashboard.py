#!/usr/bin/env python3
"""Live dark-mode web dashboard for GS Economy lecture transcription."""

import asyncio
import json
import os
import subprocess
import time
from collections import deque
from pathlib import Path
from aiohttp import web

STATE_FILE = Path("/content/transcribe_state.json")
LOG_FILE = Path("/content/transcribe.log")
URL_FILE = Path("/content/dashboard_url.txt")
PORT = int(os.environ.get("DASHBOARD_PORT", "8765"))

GPU_CACHE = {
    "name": "Tesla T4",
    "util_gpu": 0,
    "util_mem": 0,
    "mem_used_mb": 0,
    "mem_total_mb": 15360,
    "temp_c": 0,
    "power_w": 0.0,
    "updated_at": 0.0,
}

TUNNEL_INFO = {
    "url": "",
    "provider": "",
}


async def poll_gpu_loop():
    while True:
        try:
            proc = await asyncio.create_subprocess_exec(
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5)
            line = stdout.decode("utf-8", errors="ignore").strip().splitlines()
            if line:
                parts = [p.strip() for p in line[0].split(",")]
                if len(parts) >= 7:
                    GPU_CACHE.update(
                        {
                            "name": parts[0],
                            "util_gpu": int(float(parts[1])) if parts[1] != "N/A" else 0,
                            "util_mem": int(float(parts[2])) if parts[2] != "N/A" else 0,
                            "mem_used_mb": int(float(parts[3])) if parts[3] != "N/A" else 0,
                            "mem_total_mb": int(float(parts[4])) if parts[4] != "N/A" else 15360,
                            "temp_c": int(float(parts[5])) if parts[5] != "N/A" else 0,
                            "power_w": round(float(parts[6]), 1) if parts[6] != "N/A" else 0.0,
                            "updated_at": time.time(),
                        }
                    )
        except Exception:
            pass

        try:
            if URL_FILE.exists():
                txt = URL_FILE.read_text(encoding="utf-8").strip()
                if txt:
                    lines = txt.splitlines()
                    TUNNEL_INFO["url"] = lines[0].strip()
                    TUNNEL_INFO["provider"] = lines[1].strip() if len(lines) > 1 else "tunnel"
        except Exception:
            pass

        await asyncio.sleep(4)


def read_tail_lines(path: Path, n: int = 80):
    if not path.exists():
        return []
    try:
        dq = deque(maxlen=n)
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                dq.append(line.rstrip("\n"))
        return list(dq)
    except Exception as e:
        return [f"[dashboard] log read error: {e}"]


def read_state():
    if not STATE_FILE.exists():
        return {
            "status": "initializing",
            "total_videos": 58,
            "completed_videos": 0,
            "error_videos": 0,
            "videos": [],
            "active": None,
            "model": "large-v3-turbo",
            "compute_type": "float16",
            "batch_size": 0,
            "updated_at": time.time(),
        }
    try:
        with STATE_FILE.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        return {"status": "reading_error", "error": str(e), "videos": []}


async def handle_state(request):
    state = read_state()
    state["gpu"] = GPU_CACHE
    state["tunnel"] = TUNNEL_INFO
    state["logs"] = read_tail_lines(LOG_FILE, 80)
    state["server_time"] = time.time()
    return web.json_response(state)


async def handle_health(request):
    return web.json_response({"ok": True, "ts": time.time()})


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>GS Economy Transcription Dashboard</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #121826;
    --panel-2: #172033;
    --border: #243047;
    --text: #e6edf7;
    --muted: #8ea0bd;
    --accent: #38bdf8;
    --accent-2: #818cf8;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at top right, #142038 0%, var(--bg) 42%);
    color: var(--text);
    line-height: 1.45;
  }
  .wrap { max-width: 1400px; margin: 0 auto; padding: 20px; }
  header {
    display: flex; flex-wrap: wrap; gap: 12px;
    justify-content: space-between; align-items: center;
    margin-bottom: 18px;
  }
  .title-block h1 {
    margin: 0; font-size: 1.45rem; font-weight: 700; letter-spacing: -0.02em;
  }
  .subtitle {
    margin-top: 4px; color: var(--muted); font-size: 0.85rem;
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
  }
  .chip {
    display: inline-flex; align-items: center; gap: 6px;
    background: var(--panel-2); border: 1px solid var(--border);
    padding: 3px 10px; border-radius: 999px; font-size: 0.78rem; color: var(--text);
  }
  .pulse {
    width: 8px; height: 8px; border-radius: 50%; background: var(--green);
    box-shadow: 0 0 0 0 rgba(52,211,153,0.7);
    animation: pulse 2s infinite;
  }
  .pulse.idle { background: var(--amber); animation: none; }
  .pulse.err { background: var(--red); animation: none; }
  @keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(52,211,153,0.7); }
    70% { box-shadow: 0 0 0 8px rgba(52,211,153,0); }
    100% { box-shadow: 0 0 0 0 rgba(52,211,153,0); }
  }
  .grid-kpi {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 12px; margin-bottom: 16px;
  }
  .card {
    background: rgba(18, 24, 38, 0.92);
    border: 1px solid var(--border);
    border-radius: 14px; padding: 15px 17px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.22);
  }
  .kpi-label {
    color: var(--muted); font-size: 0.74rem; text-transform: uppercase;
    letter-spacing: 0.06em; margin-bottom: 6px;
  }
  .kpi-val {
    font-size: 1.55rem; font-weight: 700; letter-spacing: -0.02em;
  }
  .kpi-sub { color: var(--muted); font-size: 0.8rem; margin-top: 4px; }
  .bar-bg {
    width: 100%; height: 10px; background: #0e1421;
    border-radius: 999px; overflow: hidden; border: 1px solid #1f2b42;
  }
  .bar-fill {
    height: 100%; width: 0%;
    background: linear-gradient(90deg, var(--accent), var(--accent-2), var(--green));
    transition: width 0.5s ease;
  }
  .bar-fill.sm { height: 8px; }
  .overall-box { margin-bottom: 16px; }
  .overall-head {
    display: flex; justify-content: space-between; align-items: baseline;
    margin-bottom: 8px; font-size: 0.9rem;
  }
  .active-grid {
    display: grid; grid-template-columns: 1.55fr 1fr; gap: 14px; margin-bottom: 16px;
  }
  @media (max-width: 960px) { .active-grid { grid-template-columns: 1fr; } }
  .section-title {
    margin: 0 0 10px 0; font-size: 0.95rem; font-weight: 600;
    display: flex; justify-content: space-between; align-items: center;
  }
  .snippet {
    margin-top: 10px; background: #0d1320; border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px; font-size: 0.84rem;
    color: #c7d4ea; min-height: 54px; max-height: 110px; overflow-y: auto;
  }
  .kv-row {
    display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px;
    font-size: 0.82rem; color: var(--muted);
  }
  .kv-row b { color: var(--text); }
  .logs-box {
    background: #0a0f19; border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px; height: 220px; overflow-y: auto;
    font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.74rem; white-space: pre-wrap; word-break: break-word; color: #b7c6de;
  }
  .log-warn { color: var(--amber); }
  .log-err { color: var(--red); }
  .log-ok { color: var(--green); }
  .controls {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 10px;
  }
  .btn {
    background: var(--panel-2); color: var(--muted); border: 1px solid var(--border);
    border-radius: 8px; padding: 5px 11px; font-size: 0.79rem; cursor: pointer;
  }
  .btn.active, .btn:hover { color: var(--text); border-color: var(--accent); background: rgba(56,189,248,0.12); }
  input[type="search"] {
    background: #0d1320; border: 1px solid var(--border); border-radius: 8px;
    color: var(--text); padding: 6px 11px; font-size: 0.82rem; min-width: 220px; margin-left: auto;
  }
  .table-wrap { overflow-x: auto; max-height: 560px; overflow-y: auto; border-radius: 10px; border: 1px solid var(--border); }
  table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
  th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid #1a2438; white-space: nowrap; }
  th {
    position: sticky; top: 0; background: #141c2d; color: var(--muted);
    font-weight: 600; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.04em; z-index: 2;
  }
  tr:hover td { background: rgba(56,189,248,0.04); }
  tr.row-active td { background: rgba(56,189,248,0.09); }
  .fname { white-space: normal; min-width: 260px; font-weight: 500; }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.7rem;
    font-weight: 700; letter-spacing: 0.03em; text-transform: uppercase;
  }
  .b-done { background: rgba(52,211,153,0.16); color: var(--green); border: 1px solid rgba(52,211,153,0.35); }
  .b-active { background: rgba(56,189,248,0.18); color: var(--accent); border: 1px solid rgba(56,189,248,0.45); }
  .b-prefetch { background: rgba(167,139,250,0.16); color: var(--purple); border: 1px solid rgba(167,139,250,0.35); }
  .b-queued { background: rgba(142,160,189,0.12); color: var(--muted); border: 1px solid rgba(142,160,189,0.22); }
  .b-error { background: rgba(248,113,113,0.16); color: var(--red); border: 1px solid rgba(248,113,113,0.4); }
  .mono { font-family: "JetBrains Mono", ui-monospace, Menlo, monospace; }
  .muted { color: var(--muted); }
  .mini-bar { width: 88px; height: 6px; background: #0e1421; border-radius: 99px; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 6px; }
  .mini-fill { height: 100%; background: var(--accent); }
  .mini-fill.done { background: var(--green); }
  .mini-fill.err { background: var(--red); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="title-block">
      <h1 id="page-title">Lecture Transcription Dashboard</h1>
      <div class="subtitle">
        <span class="chip"><span id="status-dot" class="pulse"></span><span id="run-status">Loading...</span></span>
        <span class="chip" id="model-chip">Model: —</span>
        <span class="chip" id="gpu-chip">GPU: —</span>
        <span class="chip" id="poll-chip">Poll: 5s</span>
      </div>
    </div>
    <div class="subtitle">
      <span id="last-updated">Updated: —</span>
    </div>
  </header>

  <div class="grid-kpi">
    <div class="card">
      <div class="kpi-label">Completed</div>
      <div class="kpi-val" id="kpi-done">0 / 58</div>
      <div class="kpi-sub" id="kpi-done-sub">0.0% done · 0 errors</div>
    </div>
    <div class="card">
      <div class="kpi-label">Avg Speed</div>
      <div class="kpi-val" id="kpi-speed">—</div>
      <div class="kpi-sub" id="kpi-speed-sub">Realtime multiplier</div>
    </div>
    <div class="card">
      <div class="kpi-label">ETA Remaining</div>
      <div class="kpi-val" id="kpi-eta">—</div>
      <div class="kpi-sub" id="kpi-elapsed">Elapsed: —</div>
    </div>
    <div class="card">
      <div class="kpi-label">Audio Processed</div>
      <div class="kpi-val" id="kpi-audio">—</div>
      <div class="kpi-sub" id="kpi-audio-sub">of — total known</div>
    </div>
    <div class="card">
      <div class="kpi-label">GPU Health</div>
      <div class="kpi-val" id="kpi-gpu">0%</div>
      <div class="kpi-sub" id="kpi-gpu-sub">VRAM — · —°C · —W</div>
    </div>
  </div>

  <div class="card overall-box">
    <div class="overall-head">
      <span>Overall Batch Progress</span>
      <span class="mono" id="overall-pct">0.0%</span>
    </div>
    <div class="bar-bg"><div id="overall-bar" class="bar-fill"></div></div>
  </div>

  <div class="active-grid">
    <div class="card">
      <div class="section-title">
        <span>Active Lecture</span>
        <span id="active-stage" class="badge b-queued">IDLE</span>
      </div>
      <div id="active-name" style="font-size:1.03rem;font-weight:600;margin-bottom:8px;">Waiting for pipeline...</div>
      <div class="bar-bg"><div id="active-bar" class="bar-fill sm"></div></div>
      <div class="kv-row">
        <span>Progress: <b id="active-pct" class="mono">0%</b></span>
        <span>Position: <b id="active-pos" class="mono">00:00 / 00:00</b></span>
        <span>Speed: <b id="active-speed" class="mono">—</b></span>
        <span>Segments: <b id="active-segs" class="mono">0</b></span>
        <span>Words: <b id="active-words" class="mono">0</b></span>
      </div>
      <div class="kv-row" style="margin-top:6px;">
        <span>Prefetch (N+1): <b id="prefetch-name" class="muted">—</b></span>
      </div>
      <div class="snippet" id="active-snippet">Latest transcribed text will appear here once processing begins...</div>
    </div>

    <div class="card">
      <div class="section-title">
        <span>Recent Logs</span>
        <span class="muted" style="font-size:0.75rem;">tail -n 80</span>
      </div>
      <div class="logs-box" id="logs-box">Waiting for logs...</div>
    </div>
  </div>

  <div class="card">
    <div class="section-title">
      <span>All Lectures</span>
      <span class="muted" id="table-count" style="font-size:0.78rem;">0 items</span>
    </div>
    <div class="controls">
      <button class="btn active" data-filter="all">All</button>
      <button class="btn" data-filter="active">Active</button>
      <button class="btn" data-filter="done">Done</button>
      <button class="btn" data-filter="queued">Queued</button>
      <button class="btn" data-filter="error">Error</button>
      <input type="search" id="search-input" placeholder="Search lecture name..." />
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Video</th>
            <th>Duration</th>
            <th>Status</th>
            <th>Progress</th>
            <th>Speed</th>
            <th>Elapsed</th>
            <th>Words</th>
            <th>Size</th>
            <th>Devanagari</th>
          </tr>
        </thead>
        <tbody id="videos-tbody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
let currentFilter = 'all';
let searchTerm = '';
let lastData = null;

function fmtDur(sec) {
  if (sec == null || !isFinite(sec) || sec <= 0) return '—';
  sec = Math.round(sec);
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  if (h > 0) return `${h}:${String(m).padStart(2,'0')}:${String(s).padStart(2,'0')}`;
  return `${String(m).padStart(2,'0')}:${String(s).padStart(2,'0')}`;
}
function fmtHours(sec) {
  if (sec == null || !isFinite(sec) || sec <= 0) return '0.00h';
  return (sec / 3600).toFixed(2) + 'h';
}
function fmtETA(sec) {
  if (sec == null || !isFinite(sec) || sec <= 0) return '—';
  sec = Math.round(sec);
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}
function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function badgeClass(status) {
  if (status === 'done') return 'b-done';
  if (status === 'transcribing' || status === 'extracting_audio' || status === 'writing') return 'b-active';
  if (status === 'prefetching' || status === 'prefetched') return 'b-prefetch';
  if (status === 'error') return 'b-error';
  return 'b-queued';
}

function renderTable(data) {
  const videos = data.videos || [];
  const filtered = videos.filter(v => {
    const st = v.status || 'queued';
    if (currentFilter === 'active' && !['transcribing','extracting_audio','writing','prefetching','prefetched'].includes(st)) return false;
    if (currentFilter === 'done' && st !== 'done') return false;
    if (currentFilter === 'queued' && st !== 'queued') return false;
    if (currentFilter === 'error' && st !== 'error') return false;
    if (searchTerm && !v.filename.toLowerCase().includes(searchTerm)) return false;
    return true;
  });
  document.getElementById('table-count').textContent = `${filtered.length} of ${videos.length} items`;
  const tbody = document.getElementById('videos-tbody');
  tbody.innerHTML = filtered.map(v => {
    const st = v.status || 'queued';
    const pct = Math.max(0, Math.min(100, Number(v.progress || 0)));
    const isAct = ['transcribing','extracting_audio','writing'].includes(st);
    const fillCls = st === 'done' ? 'done' : (st === 'error' ? 'err' : '');
    const kb = v.output_bytes ? (v.output_bytes / 1024).toFixed(1) + ' KB' : '—';
    const dev = v.devanagari_count > 0 ? `<span style="color:var(--amber);font-weight:600">${v.devanagari_count}</span>` : (st === 'done' ? '<span style="color:var(--green)">0</span>' : '—');
    return `<tr class="${isAct ? 'row-active' : ''}">
      <td class="mono muted">${v.index}</td>
      <td class="fname">${esc(v.filename)}${v.error ? `<div style="color:var(--red);font-size:0.74rem;margin-top:2px;">${esc(v.error)}</div>` : ''}</td>
      <td class="mono">${fmtDur(v.duration_sec)}</td>
      <td><span class="badge ${badgeClass(st)}">${esc(st.replace('_',' '))}</span></td>
      <td class="mono"><span class="mini-bar"><span class="mini-fill ${fillCls}" style="width:${pct.toFixed(1)}%"></span></span>${pct.toFixed(1)}%</td>
      <td class="mono">${v.speed_x ? v.speed_x.toFixed(1) + 'x' : '—'}</td>
      <td class="mono">${fmtDur(v.elapsed_sec)}</td>
      <td class="mono">${v.words ? v.words.toLocaleString() : '—'}</td>
      <td class="mono">${kb}</td>
      <td class="mono">${dev}</td>
    </tr>`;
  }).join('');
}

function render(data) {
  lastData = data;
  if (data.title) {
    document.getElementById('page-title').textContent = data.title;
    document.title = data.title;
  }
  const status = data.status || 'initializing';
  document.getElementById('run-status').textContent = status.toUpperCase();
  const dot = document.getElementById('status-dot');
  dot.className = 'pulse' + (status === 'error' ? ' err' : (status === 'running' ? '' : ' idle'));

  const batchTag = data.batch_size > 0 ? ` · batch=${data.batch_size}` : ' · seq';
  document.getElementById('model-chip').textContent = `Model: ${data.model || '—'} (${data.compute_type || '—'}${batchTag})`;
  const gpu = data.gpu || {};
  document.getElementById('gpu-chip').textContent = `${gpu.name || 'GPU'}: ${gpu.util_gpu ?? 0}%`;

  const total = data.total_videos || (data.videos ? data.videos.length : 58) || 58;
  const done = data.completed_videos || 0;
  const errs = data.error_videos || 0;
  const pct = data.overall_progress_pct != null ? data.overall_progress_pct : (total ? (done / total) * 100 : 0);

  document.getElementById('kpi-done').textContent = `${done} / ${total}`;
  document.getElementById('kpi-done-sub').textContent = `${(done/total*100).toFixed(1)}% files · ${errs} error${errs===1?'':'s'}`;
  document.getElementById('overall-pct').textContent = `${pct.toFixed(1)}%`;
  document.getElementById('overall-bar').style.width = `${Math.max(0, Math.min(100, pct))}%`;

  const avgSpd = data.avg_speed_x || 0;
  document.getElementById('kpi-speed').textContent = avgSpd > 0 ? `${avgSpd.toFixed(1)}x` : '—';
  document.getElementById('kpi-speed-sub').textContent = avgSpd > 0 ? `~${(60/avgSpd).toFixed(1)} min per 1h lecture` : 'Calculating...';

  document.getElementById('kpi-eta').textContent = data.eta_sec > 0 ? fmtETA(data.eta_sec) : (done === total && total > 0 ? 'Done' : '—');
  document.getElementById('kpi-elapsed').textContent = `Elapsed: ${fmtETA(data.elapsed_sec)}`;

  const procAudio = data.processed_audio_sec || 0;
  const totAudio = data.total_audio_sec || 0;
  document.getElementById('kpi-audio').textContent = fmtHours(procAudio);
  document.getElementById('kpi-audio-sub').textContent = totAudio > 0 ? `of ${fmtHours(totAudio)} (${data.known_duration_count || 0}/${total} probed)` : 'Probing durations...';

  document.getElementById('kpi-gpu').textContent = `${gpu.util_gpu ?? 0}%`;
  document.getElementById('kpi-gpu-sub').textContent = `VRAM ${gpu.mem_used_mb ?? 0}/${gpu.mem_total_mb ?? 0} MiB · ${gpu.temp_c ?? 0}°C · ${gpu.power_w ?? 0}W`;

  const act = data.active || null;
  if (act && act.filename) {
    document.getElementById('active-name').textContent = `#${act.index}  ${act.filename}`;
    const stBadge = document.getElementById('active-stage');
    const st = act.stage || 'working';
    stBadge.textContent = st.replace('_', ' ').toUpperCase();
    stBadge.className = 'badge ' + badgeClass(st);
    const ap = Math.max(0, Math.min(100, Number(act.progress || 0)));
    document.getElementById('active-bar').style.width = `${ap}%`;
    document.getElementById('active-pct').textContent = `${ap.toFixed(1)}%`;
    document.getElementById('active-pos').textContent = `${fmtDur(act.processed_sec)} / ${fmtDur(act.duration_sec)}`;
    document.getElementById('active-speed').textContent = act.speed_x ? `${act.speed_x.toFixed(1)}x` : '—';
    document.getElementById('active-segs').textContent = (act.segments || 0).toLocaleString();
    document.getElementById('active-words').textContent = (act.words || 0).toLocaleString();
    document.getElementById('active-snippet').textContent = act.latest_text || 'Transcribing...';
  } else {
    document.getElementById('active-name').textContent = done === total ? 'All lectures completed!' : 'Idle / waiting for batch...';
    const stBadge = document.getElementById('active-stage');
    stBadge.textContent = status.toUpperCase();
    stBadge.className = 'badge ' + (done === total ? 'b-done' : 'b-queued');
    document.getElementById('active-bar').style.width = done === total ? '100%' : '0%';
  }
  document.getElementById('prefetch-name').textContent = data.prefetch_status || '—';

  const logsBox = document.getElementById('logs-box');
  const nearBottom = logsBox.scrollHeight - logsBox.clientHeight <= logsBox.scrollTop + 40;
  const lines = data.logs || [];
  logsBox.innerHTML = lines.map(l => {
    let cls = '';
    if (/ERROR|Traceback|Exception|FAILED/i.test(l)) cls = 'log-err';
    else if (/WARN|Devanagari|retry|drop/i.test(l)) cls = 'log-warn';
    else if (/DONE|COMPLETED|Saved/i.test(l)) cls = 'log-ok';
    return `<div class="${cls}">${esc(l)}</div>`;
  }).join('') || 'No logs yet.';
  if (nearBottom) logsBox.scrollTop = logsBox.scrollHeight;

  const upd = new Date().toLocaleTimeString();
  document.getElementById('last-updated').textContent = `Updated: ${upd}`;

  renderTable(data);
}

async function fetchState() {
  try {
    const res = await fetch('/api/state', { cache: 'no-store' });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    render(data);
    document.getElementById('poll-chip').textContent = 'Poll: 5s ✓';
  } catch (e) {
    document.getElementById('poll-chip').textContent = 'Poll: retrying...';
  }
}

document.querySelectorAll('.btn[data-filter]').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.btn[data-filter]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentFilter = btn.dataset.filter;
    if (lastData) renderTable(lastData);
  });
});
document.getElementById('search-input').addEventListener('input', e => {
  searchTerm = e.target.value.trim().toLowerCase();
  if (lastData) renderTable(lastData);
});

fetchState();
setInterval(fetchState, 5000);
</script>
</body>
</html>
"""


async def handle_index(request):
    return web.Response(text=HTML_PAGE, content_type="text/html", charset="utf-8")


async def on_startup(app):
    app["gpu_task"] = asyncio.create_task(poll_gpu_loop())


async def on_cleanup(app):
    app["gpu_task"].cancel()


def main():
    app = web.Application()
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/state", handle_state)
    app.router.add_get("/health", handle_health)
    web.run_app(app, host="127.0.0.1", port=PORT, access_log=None)


if __name__ == "__main__":
    main()
