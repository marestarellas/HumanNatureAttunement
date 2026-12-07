#!/usr/bin/env python3
"""Record the EEG, packet-counter, marker and frame streams to one ``.npz`` file.

A small stand-in for LabRecorder, for quick tests. It keeps the raw LSL stamp
of every sample, which ``HNA.acquisition.sync`` needs for the device-clock
fit. Streams that appear later (the session streams start with PsychoPy) are
added while it runs. It stops on the ``session_end`` marker, after
``--duration`` seconds, or on Ctrl-C.

    "C:\\Program Files\\PsychoPy\\python.exe" record_lsl.py sub-test_run-01.npz

Needs numpy and pylsl. LabRecorder with an ``.xdf`` file works as well.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from pylsl import StreamInlet, local_clock, resolve_streams

WANTED = ("EEG", "Misc", "Markers", "Frames")


def labels_of(info):
    out = []
    ch = info.desc().child("channels").child("channel")
    while not ch.empty():
        out.append(ch.child_value("label"))
        ch = ch.next_sibling("channel")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds (0: until session_end)")
    ap.add_argument("--require-eeg", action="store_true", help="exit when no EEG stream is found within 10 s")
    args = ap.parse_args()

    streams = {}                   # uid -> dict

    def scan(wait):
        for info in resolve_streams(wait):
            uid = info.source_id() or info.name()
            if uid in streams or info.type() not in WANTED:
                continue
            inlet = StreamInlet(info, max_buflen=600, processing_flags=0)
            inlet.open_stream(timeout=5.0)
            full = inlet.info()
            try:
                tc = inlet.time_correction(timeout=2.0)
            except Exception:
                tc = 0.0
            streams[uid] = dict(name=info.name(), type=info.type(), srate=info.nominal_srate(),
                                labels=labels_of(full), inlet=inlet, data=[], t=[], time_correction=tc,
                                string=info.channel_format() == 3)
            print(f"  + {info.name()} ({info.type()}, {info.channel_count()} ch, {info.nominal_srate():g} Hz)",
                  flush=True)

    print("Looking for streams ...", flush=True)
    t_first = time.time()
    scan(2.0)
    while args.require_eeg and not any(s["type"] == "EEG" for s in streams.values()):
        if time.time() - t_first > 10:
            raise SystemExit("no EEG stream on the network")
        scan(1.0)
    print("Recording. Ctrl-C to stop.", flush=True)
    t_start, last_scan, done_at = time.time(), time.time(), None
    try:
        while True:
            for s in streams.values():
                x, ts = s["inlet"].pull_chunk(timeout=0.0, max_samples=8192)
                if ts:
                    s["data"].extend(x)
                    s["t"].extend(ts)
                    if s["type"] == "Markers" and any('"session_end"' in m[0] for m in x):
                        done_at = done_at or time.time() + 1.0
            now = time.time()
            if done_at and now > done_at:
                break
            if args.duration and now - t_start > args.duration:
                break
            if now - last_scan > 1.0 and not {"Frames", "Markers"} <= {s["type"] for s in streams.values()}:
                scan(0.2)
                last_scan = time.time()
            time.sleep(0.005)
    except KeyboardInterrupt:
        pass

    arrays, meta = {}, {}
    for s in streams.values():
        key = re.sub(r"\W", "_", s["name"])
        data = np.array([r[0] for r in s["data"]], dtype=object) if s["string"] else np.asarray(s["data"], float)
        arrays[f"{key}__data"] = data
        arrays[f"{key}__t"] = np.asarray(s["t"], float)
        meta[s["name"]] = dict(key=key, type=s["type"], srate=s["srate"], labels=s["labels"],
                               time_correction=s["time_correction"])
        print(f"  {s['name']}: {len(s['t'])} samples", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, __streams__=json.dumps(meta), __saved_lsl__=local_clock(), **arrays)
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
