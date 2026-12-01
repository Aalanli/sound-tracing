#!/usr/bin/env python3
"""Fetch a small part of the MAESTRO dataset for the evaluation harness.

The full dataset is a 108 GB zip archive. This script unpacks the MIDI-only
archive (56 MB, all pieces plus the CSV index) and then downloads the audio of
a few pieces straight out of the remote archive with HTTP range requests, so
only the bytes of the chosen recordings are transferred.

    python3 scripts/fetch_maestro_subset.py --count 4

Result: data/maestro-v3.0.0/ in the standard MAESTRO layout, with audio for the
chosen pieces only. The harness skips pieces without audio.
"""

import argparse
import csv
import io
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0"
FULL_ZIP = f"{BASE}/maestro-v3.0.0.zip"
MIDI_ZIP = f"{BASE}/maestro-v3.0.0-midi.zip"
USER_AGENT = "maestro-subset-fetch/1.0"


def http_get(url, start=None, end=None, retries=5):
    """GET a URL, optionally a byte range (inclusive), with retries."""
    headers = {"User-Agent": USER_AGENT}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except Exception as error:  # noqa: BLE001 - retry on any network error
            if attempt == retries - 1:
                raise
            print(f"  retrying after error: {error}", file=sys.stderr)
            time.sleep(2 * (attempt + 1))


def content_length(url):
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"])


class HttpFile(io.RawIOBase):
    """A read-only, seekable file backed by HTTP range requests."""

    BLOCK = 4 << 20

    def __init__(self, url):
        self.url = url
        self.size = content_length(url)
        self.pos = 0
        self.blocks = {}
        self.order = []
        self.transferred = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def _block(self, index):
        if index not in self.blocks:
            start = index * self.BLOCK
            end = min(start + self.BLOCK, self.size) - 1
            self.blocks[index] = http_get(self.url, start, end)
            self.transferred += end - start + 1
            self.order.append(index)
            if len(self.order) > 8:
                del self.blocks[self.order.pop(0)]
        return self.blocks[index]

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.pos
        size = max(0, min(size, self.size - self.pos))
        out = bytearray()
        while len(out) < size:
            index, offset = divmod(self.pos, self.BLOCK)
            chunk = self._block(index)[offset : offset + size - len(out)]
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=4, help="number of recordings to fetch")
    parser.add_argument("--out", type=Path, default=Path("data"), help="output directory")
    parser.add_argument("--midi-zip", type=Path, default=Path("maestro-v3.0.0-midi.zip"),
                        help="local copy of the MIDI-only archive; downloaded when missing")
    parser.add_argument("--split", default=None, help="only pieces of this split (train, validation, test)")
    parser.add_argument("--max-duration", type=float, default=None, help="skip pieces longer than this, seconds")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    root = args.out / "maestro-v3.0.0"

    # 1. MIDI files and the index.
    if not (root / "maestro-v3.0.0.csv").exists():
        if not args.midi_zip.exists():
            print(f"downloading {MIDI_ZIP}")
            args.midi_zip.write_bytes(http_get(MIDI_ZIP))
        print(f"unpacking {args.midi_zip} into {args.out}")
        with zipfile.ZipFile(args.midi_zip) as archive:
            archive.extractall(args.out)

    # 2. Choose the shortest pieces: they keep the download small.
    with open(root / "maestro-v3.0.0.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.split:
        rows = [row for row in rows if row["split"] == args.split]
    if args.max_duration:
        rows = [row for row in rows if float(row["duration"]) <= args.max_duration]
    rows.sort(key=lambda row: float(row["duration"]))
    chosen = rows[: args.count]

    # 3. Pull their audio out of the remote archive.
    missing = [row for row in chosen if not (root / row["audio_filename"]).exists()]
    if missing:
        remote = HttpFile(FULL_ZIP)
        print(f"reading the index of the {remote.size / 1e9:.0f} GB archive")
        with zipfile.ZipFile(remote) as archive:
            for row in missing:
                name = "maestro-v3.0.0/" + row["audio_filename"]
                target = root / row["audio_filename"]
                info = archive.getinfo(name)
                print(f"fetching {row['audio_filename']} ({info.file_size / 1e6:.1f} MB, {float(row['duration']):.0f} s)")
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_suffix(".part")
                with archive.open(info) as source, open(partial, "wb") as sink:
                    shutil.copyfileobj(source, sink, 1 << 20)
                partial.rename(target)
        print(f"transferred {remote.transferred / 1e6:.1f} MB")

    print("pieces with audio:")
    for row in chosen:
        print(f"  {row['split']:10s} {float(row['duration']):6.1f} s  {row['midi_filename']}")


if __name__ == "__main__":
    main()
