#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Resumable multi-threaded yt-dlp downloader.
Run: python download.py
"""

import os
import sys
import subprocess
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

# -------------------- Configuration --------------------
CSV_FILE = os.getenv("YOUTUBE_CSV_FILE", "./YouTube/YouTubeTection_clean.csv")
OUTPUT_DIR = os.getenv("YOUTUBE_OUTPUT_DIR", "./downloads/YT_clean")
ARCHIVE_FILE = os.getenv("YOUTUBE_ARCHIVE_FILE", "./downloads/YT_clean/downloaded.txt")
MAX_WORKERS = int(os.getenv("YOUTUBE_MAX_WORKERS", "4"))
# -------------------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load existing download archive entries (yt-dlp appends automatically)
if os.path.exists(ARCHIVE_FILE):
    with open(ARCHIVE_FILE, encoding="utf-8") as f:
        downloaded = set(f.read().splitlines())
else:
    downloaded = set()

# Ensure yt-dlp is installed
def check_yt_dlp():
    try:
        subprocess.run(["yt-dlp", "--version"], capture_output=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("[ERROR] yt-dlp is not available. Install it with: pip install -U yt-dlp")
        sys.exit(1)

check_yt_dlp()

# Download logic for one row
def download_row(row: pd.Series):
    """
    Returns (videoId, state, message)
    state = 'skip' / 'ok' / 'error'
    """
    videoId = str(row["videoId"]).strip()
    title = str(row["title"]).strip()
    url      = f"https://www.youtube.com/watch?v={videoId}"

    # Fast local skip with two checks: in-memory set + yt-dlp archive
    if videoId in downloaded:
        return videoId, "skip", "already recorded in local archive"

    cmd = [
    "yt-dlp",
    # 1) General options
    "--no-color",
    "--no-warnings",
    "--compat-options", "no-live-chat",
    # "--locale", "en_US",
    "-f", "best[ext=mp4]",
    "--merge-output-format", "mp4",
    "-o", os.path.join(OUTPUT_DIR, "%(title)s.%(ext)s"),
    "--download-archive", ARCHIVE_FILE,
    # 2) URL should be the last argument
    url
]

    try:
        subprocess.run(cmd, check=True, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
        return videoId, "ok", "downloaded"
    except subprocess.CalledProcessError as e:
        return videoId, "error", e.stderr.strip() or str(e)
    except Exception as e:
        return videoId, "error", str(e)

# Main workflow
def main():
    if not os.path.isfile(CSV_FILE):
        print(f"[ERROR] CSV file not found: {CSV_FILE}")
        sys.exit(1)

    df = pd.read_csv(CSV_FILE)
    if {"videoId", "title"} - set(df.columns):
        print("[ERROR] CSV must include both 'videoId' and 'title' columns")
        sys.exit(1)

    total = len(df)
    print(f"Total tasks: {total}. Starting download with {MAX_WORKERS} workers...")

    ok = skip = err = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(download_row, row) for _, row in df.iterrows()]
        for fut in as_completed(futures):
            vid, state, msg = fut.result()
            if state == "skip":
                skip += 1
                print(f"[SKIP] {vid}  {msg}")
            elif state == "ok":
                ok += 1
                print(f"[DONE] {vid}")
            else:
                err += 1
                print(f"[FAIL] {vid} -> {msg}")

    print(f"All tasks finished. Success: {ok} / Skipped: {skip} / Failed: {err}")

if __name__ == "__main__":
    main()