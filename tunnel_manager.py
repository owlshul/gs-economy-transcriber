#!/usr/bin/env python3
"""Auto-reconnecting public tunnel manager (cloudflared primary, localhost.run fallback)."""

import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

PORT = int(os.environ.get("DASHBOARD_PORT", "8765"))
URL_FILE = Path("/content/dashboard_url.txt")
TUNNEL_LOG = Path("/content/tunnel.log")
CLOUDFLARED = Path("/content/cloudflared")

CF_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
LHR_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.lhr\.life")

STOP = False


def log(msg: str):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with TUNNEL_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_url(url: str, provider: str):
    tmp = URL_FILE.with_suffix(".tmp")
    tmp.write_text(f"{url}\n{provider}\n", encoding="utf-8")
    os.replace(tmp, URL_FILE)
    log(f"LIVE URL ({provider}): {url}")


def handle_sig(signum, frame):
    global STOP
    STOP = True


def run_provider(cmd, regex, provider: str) -> bool:
    log(f"Starting {provider}: {' '.join(cmd)}")
    got_url = False
    start = time.time()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if STOP:
                break
            line = line.rstrip("\n")
            if line:
                with TUNNEL_LOG.open("a", encoding="utf-8") as f:
                    f.write(f"[{provider}] {line}\n")
                m = regex.search(line)
                if m and not got_url:
                    got_url = True
                    save_url(m.group(0), provider)
            if not got_url and (time.time() - start) > 30:
                log(f"{provider} did not return a URL within 30s, switching...")
                proc.terminate()
                break
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    return got_url


def main():
    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)
    attempt = 0
    while not STOP:
        attempt += 1
        use_cf = CLOUDFLARED.exists() and os.access(CLOUDFLARED, os.X_OK) and (attempt % 2 == 1 or True)
        if use_cf:
            ok = run_provider(
                [str(CLOUDFLARED), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"],
                CF_RE,
                "cloudflared",
            )
            if STOP:
                break
            if not ok:
                log("cloudflared failed; trying localhost.run fallback...")
                run_provider(
                    [
                        "ssh",
                        "-o", "StrictHostKeyChecking=no",
                        "-o", "UserKnownHostsFile=/dev/null",
                        "-o", "ServerAliveInterval=30",
                        "-o", "ServerAliveCountMax=3",
                        "-o", "ExitOnForwardFailure=yes",
                        "-T",
                        "-R", f"80:127.0.0.1:{PORT}",
                        "nokey@localhost.run",
                    ],
                    LHR_RE,
                    "localhost.run",
                )
        else:
            run_provider(
                [
                    "ssh",
                    "-o", "StrictHostKeyChecking=no",
                    "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "ServerAliveInterval=30",
                    "-o", "ServerAliveCountMax=3",
                    "-o", "ExitOnForwardFailure=yes",
                    "-T",
                    "-R", f"80:127.0.0.1:{PORT}",
                    "nokey@localhost.run",
                ],
                LHR_RE,
                "localhost.run",
            )
        if STOP:
            break
        log("Tunnel exited; reconnecting in 5s...")
        time.sleep(5)


if __name__ == "__main__":
    main()
