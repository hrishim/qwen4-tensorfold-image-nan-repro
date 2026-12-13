#!/usr/bin/env python3
"""Send one chat request with photos to an OpenAI-compatible server and report whether the reply is broken.

Python 3 standard library only. The request is a single user message: the text "Describe these photos." followed by
the photos, all in that one message. Two ways to choose the photos (photos/photo_1.jpg ... photo_9.jpg, CC0):
    python3 repro.py                      # 7 copies of photo_6.jpg (the default)
    python3 repro.py --copies 3           # 3 copies of photo_6.jpg
    python3 repro.py --copies 4 --photo 3 # 4 copies of photo_3.jpg
    python3 repro.py --photos 9           # photo_1.jpg to photo_9.jpg, each once
    python3 repro.py --url http://127.0.0.1:8888/v1 --model Qwen4-35B-FP8

A broken reply is one whose first token is "!" (the sign of NaN logits), or an error such as ProposalNonfinite,
or a dropped connection (the engine crashed).
"""
import argparse
import base64
import json
import urllib.request
from pathlib import Path

PHOTOS = Path(__file__).resolve().parent / "photos"


def image_part(path):
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", type=int, metavar="N", choices=range(1, 10),
                    help="send the first N different photos, photo_1.jpg to photo_N.jpg (1 to 9)")
    ap.add_argument("--copies", type=int, default=7, metavar="N",
                    help="send N copies of one photo (default 7); ignored when --photos is given")
    ap.add_argument("--photo", type=int, default=6, metavar="K", choices=range(1, 10),
                    help="which photo --copies repeats, photo_K.jpg (default 6)")
    ap.add_argument("--url", default="http://127.0.0.1:8888/v1")
    ap.add_argument("--model", default=None, help="default: the first model the server lists")
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args()

    model = a.model
    if not model:
        with urllib.request.urlopen(f"{a.url}/models", timeout=30) as r:
            model = json.load(r)["data"][0]["id"]

    if a.photos:
        parts = [image_part(PHOTOS / f"photo_{i + 1}.jpg") for i in range(a.photos)]
        what = f"photo_1.jpg to photo_{a.photos}.jpg, each once"
    else:
        parts = [image_part(PHOTOS / f"photo_{a.photo}.jpg")] * a.copies
        what = f"{a.copies} copies of photo_{a.photo}.jpg"
    body = {"model": model, "stream": True, "max_tokens": a.max_tokens,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Describe these photos."}] + parts}]}

    req = urllib.request.Request(f"{a.url}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    text, error = "", ""
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data: {"):
                    continue
                try:
                    d = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue
                if "error" in d:
                    error = d["error"].get("message", str(d["error"]))
                for c in d.get("choices", []):
                    delta = c.get("delta", {})
                    text += (delta.get("reasoning_content") or delta.get("reasoning") or "") + (delta.get("content") or "")
    except Exception as e:  # a crashed engine drops the connection
        error = error or f"connection ended: {e!r}"

    print(f"model {model}, {what}, in one message")
    print(f"reply starts: {text[:80]!r}")
    if error:
        print(f"error: {error}")
    broken = bool(error) or text.startswith("!")
    print("RESULT: BROKEN (NaN output)" if broken else "RESULT: OK")
    return 1 if broken else 0


if __name__ == "__main__":
    raise SystemExit(main())
