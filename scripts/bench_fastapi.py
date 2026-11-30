#!/usr/bin/env python3
"""Benchmark Kokoro-FastAPI with the same corpus as scripts/bench.sh.

Usage: python3 scripts/bench_fastapi.py [url] [runs] [output.csv]
Start the GPU service first with scripts/start-fastapi.sh.
"""
import array
import math
import struct
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8880"
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
out = sys.argv[3] if len(sys.argv) > 3 else "bench-results.csv"

sentences = [
    line.strip()
    for line in open("benches/corpus.txt", encoding="utf-8")
    if line.strip()
]

body = {
    "model": "kokoro",
    "voice": "af_heart",
    "response_format": "pcm",
    "stream": False,
    "normalization_options": {"normalize": False},
}

with open(out, "a", encoding="utf-8") as results:
    if results.tell() == 0:
        results.write(
            "backend,sentences,duration_s,samples,sample_rate,nan,inf,min,max,rms,wall_s\n"
        )
    for run in range(runs):
        started = time.perf_counter()
        samples = array.array("h")
        for text in sentences:
            payload = dict(body, input=text)
            req = urllib.request.Request(
                f"{URL}/v1/audio/speech",
                data=__import__("json").dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as response:
                pcm = response.read()
            samples.frombytes(pcm)
        wall = time.perf_counter() - started
        rate = 24000
        duration = len(samples) / rate
        finite = [v / 32768.0 for v in samples if math.isfinite(v)]
        rms = math.sqrt(sum(v * v for v in finite) / len(finite))
        row = (
            f"fastapi,{len(sentences)},{duration:.3f},{len(samples)},{rate},"
            f"0,0,{min(finite):.4f},{max(finite):.4f},{rms:.4f},{wall:.3f}"
        )
        print(row)
        results.write(row + "\n")
