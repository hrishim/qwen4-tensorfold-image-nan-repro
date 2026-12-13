# Qwen4-35B-A3B FP8 on TensorFold: NaN from the first token with one photo sent 7 times in a message (FP8 KV cache)

Sending one photo 7 times in a single message makes Qwen4-35B-A3B FP8, served by TensorFold, produce NaN output from the very first token, every time. Which requests fail depends on the exact images, and also on how TensorFold was started: with the recipe's plain settings (13 Dec), 7 copies of `photo_6.jpg` and 4 copies of `photo_9.jpg` fail every time; with TensorFold's drafter trace on (12 Dec, the tables below) more cases failed, including 4 copies of `photo_6.jpg`. Within one running server a request gives the same result every time. It happens with the recipe's default FP8 KV cache; with a BF16 KV cache (`KV_DTYPE=bf16`) every failing case works. Same bug as MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark#8 (https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark/issues/8). Found while using the Pi coding agent, which reads several photos into one conversation; this folder reproduces it with one plain request and public-domain photos.

## Setup

- One NVIDIA DGX Spark (GB10, 128 GB), Ubuntu 24.04.5 LTS, kernel 7.0.0-1019-nvidia, driver 580.178.04 (CUDA 13.0), Docker 29.6.2.
- Recipe: https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark at commit `9d5ad0d9143afea23876a37e557eddc2b4670fc4`, which bundles TensorFold's source (https://github.com/ashhart/TensorFold); image built from the recipe (`tensorfold:source`), `tensorfold-native --version`: `tensorfold-native 1.3.8`.
- Weights `Qwen/Qwen4-35B-A3B-FP8` (snapshot `96ea0a85…`), drafter `RadixArk/Qwen4-35B-A3B-Dflash2` (snapshot `162f0a55…`).
- Recipe defaults (512K context, 16 parallel, FP8 KV cache, thinking on, vision on, DFlash2 drafter). Tested with the command `./start.sh` builds, changed only to bind 127.0.0.1 (with `--allowed-host` entries), `MAX_TOKENS=262144`, `DROP_CACHES=0` and running in the foreground; the requests were sent straight to the engine's port.

## Run

```bash
./start.sh                       # in the recipe folder; serves on http://127.0.0.1:8888/v1

# one photo, sent several times
python3 repro.py                 # 7 copies of photo_6.jpg -> RESULT: BROKEN (NaN output)
python3 repro.py --photo 9 --copies 4   # 4 copies of photo_9.jpg -> RESULT: BROKEN

# all the photos, each once
python3 repro.py --photos 9      # photo_1.jpg to photo_9.jpg (BROKEN on 12 Dec, OK with plain settings on 13 Dec)
python3 repro.py --photos 8      # photo_1.jpg to photo_8.jpg -> RESULT: OK
```

`repro.py` uses only the Python standard library. It sends one user message: the text "Describe these photos." followed by the photos, all in that one message. The photos are 9 CC0 photos from StockSnap in `photos/` (kitchen and food scenes, 960 pixels wide; sources in `photos/SOURCES.md`). Options:

- `--photos N`: send the first N different photos, `photo_1.jpg` to `photo_N.jpg` (1 to 9).
- `--copies N`: send N copies of one photo (default 7); ignored when `--photos` is given.
- `--photo K`: which photo `--copies` repeats (default 6, `photo_6.jpg`).
- `--url` (default `http://127.0.0.1:8888/v1`), `--model` (default: the first model the server lists), `--max-tokens` (default 64).

## Results

These tables were measured on 12 Dec, with TensorFold's drafter trace on (`TF_Q35_DFLASH_TRACE`). On 13 Dec, with the recipe's plain settings, the cases marked BROKEN were run again: only 7 copies of `photo_6.jpg` and 4 copies of `photo_9.jpg` failed (each every time); the others worked. Each case was run at least twice, always with the same outcome on the same running server.

All the photos, each once (`--photos N`):

| N | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Result | OK | OK | OK | OK | OK | OK | BROKEN | OK | BROKEN |

One photo, sent N times (`--copies N`, `photo_6.jpg`):

| N | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Result | OK | OK | OK | BROKEN | OK | OK | BROKEN | OK | BROKEN |

Each photo sent 1, 4, 7 and 9 times (`--photo K --copies N`):

| Photo | 1 copy | 4 copies | 7 copies | 9 copies |
|---|---|---|---|---|
| `photo_1.jpg` | OK | OK | OK | OK |
| `photo_2.jpg` | OK | OK | OK | BROKEN |
| `photo_3.jpg` | OK | BROKEN | OK | OK |
| `photo_4.jpg` | OK | OK | OK | BROKEN |
| `photo_5.jpg` | OK | OK | BROKEN | OK |
| `photo_6.jpg` | OK | BROKEN | BROKEN | BROKEN |
| `photo_7.jpg` | OK | OK | OK | BROKEN |
| `photo_8.jpg` | OK | OK | OK | BROKEN |
| `photo_9.jpg` | OK | BROKEN | OK | BROKEN |

So it is not simply "too many photos": a given request always fails or always works, and one more photo can make a failing request work again.

## FP8 KV cache is the trigger

With only the KV cache changed to BF16 (`KV_DTYPE=bf16`, which makes `start.sh` pass `--kv-cache bf16`; context, parallel slots, drafter and everything else as above), every failing case works:

| Request | FP8 KV cache (recipe default) | BF16 KV cache |
|---|---|---|
| 4, 7 and 9 copies of `photo_6.jpg` | BROKEN | OK |
| `--photos 7`, `--photos 9` | BROKEN | OK |
| 4 copies of `photo_3.jpg`, 4 copies of `photo_9.jpg` | BROKEN | OK |

(BF16 runs: the 7 requests above once each, plus 4 copies of `photo_6.jpg` and `--photos 9` a second time; all OK.) This matches the finding in MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark#8, where a single 1500x2000 photo fails the same way with the FP8 KV cache and works with BF16, with both the DFlash2 and the MTP drafter. Workaround: `KV_DTYPE=bf16 ./start.sh` (more memory per token of context; the recipe's defaults of 512K context and 16 slots still loaded on one DGX Spark).

## What happens

The stream opens, the first reasoning token is `!`, then the engine sends an error. Output of `repro.py` for 4 copies of `photo_6.jpg` on 12 Dec (this server serves the model under the name `qwen4-35b-fp8`; the recipe's default name is `Qwen4-35B-FP8`):

```text
model qwen4-35b-fp8, 4 copies of photo_6.jpg, in one message
reply starts: '!'
error: ProposalNonfinite
RESULT: BROKEN (NaN output)
```

Engine log (DFlash2 drafter, freshly started engine; the only request before it was a one-word "hi"):

```text
info: prompt cache: 2434 tokens, resumed at 15, kept 1; 3 states, 220 MiB and 0 MiB spare of 16384 MiB (hits 1, misses 1, evicted 0, refused 0, failed 0, trimmed 0)
Flash Next ProposalNonfinite stream=request kind=verify row=0 rows=5 len=2433 cap=2530 top=-inf lse=nan cache=own input=not_captured scores=raw row_finite=null
warning: lane host: a round failed (ProposalNonfinite): the round's streams fail
[tensorfold] ended chatcmpl-1cc18f381932db117f05adde0f249aac reason=error (ProposalNonfinite) prompt=2434 tokens=1 after=1.92s
[tensorfold] stream error: ProposalNonfinite
```

## The original failure, in the coding agent

The fault was first hit through Pi, with a longer conversation (22 messages, 9 different photos read with Pi's `read` tool). Replaying that one request on its own gave:

| Engine setting | Result |
|---|---|
| DFlash2 drafter (default) | engine **crashed** (trace below), every time (the 4 times the coding agent sent it, and a later replay) |
| Built-in MTP drafter (`DFLASH=0`) | `ProposalNonfinite` error, 3 sends out of 3 |
| No drafter (`DRAFTS=0`) | endless `!!!!…` (11,071 tokens of `!` before the request was cancelled; sent once) |

With the photos in that request replaced by text, it worked. The MTP log shows the main model's output is already non-finite before any drafting:

```text
Flash Next ProposalNonfinite stream=request len=6772 cap=39572 top=-inf lse=nan cache=own batched=false input=head_streams input_finite=false row_finite=false
```

The crash (DFlash2), with the engine log lines just before it. The two `done` lines are the coding agent's previous requests in the same conversation; the last `prompt cache` line is the crashing request (6,772 prompt tokens). The prompt cache was full at this point (16,303 of 16,384 MiB, 200 entries evicted), but a later replay of the same request on a freshly started engine crashed the same way.

```text
[tensorfold] done chatcmpl-3077053813a6377934c7f6e82325607a prompt=5567 cached=4533 thinking=True effort=high tokens=171 sha=866a5989dbcc finish=stop rounds=40 accepted=130/290 ttft=0.778 decode=1.661 elapsed=2.439 queued=0.000 tok/s=102.3 seed=4459437769703572533 cache=none
[tensorfold] 127.0.0.1 "POST /v1/chat/completions HTTP/1.1" 200 -
info: prompt cache: 6404 tokens, resumed at 1672, kept 1; 71 states, 16144 MiB and 0 MiB spare of 16384 MiB (hits 286, misses 2, evicted 200, refused 0, failed 0, trimmed 6)
[tensorfold] done chatcmpl-33c463cf78fb24dbced5f8900e215117 prompt=6404 cached=1672 thinking=True effort=high tokens=66 sha=70169e18b5d4 finish=stop rounds=15 accepted=50/154 ttft=2.726 decode=0.680 elapsed=3.406 queued=0.000 tok/s=95.6 seed=2168260886197497545 cache=prompt_changed at=2143 lost=471
[tensorfold] 127.0.0.1 "POST /v1/chat/completions HTTP/1.1" 200 -
info: prompt cache: 6772 tokens, resumed at 1672, kept 1; 72 states, 16303 MiB and 0 MiB spare of 16384 MiB (hits 287, misses 2, evicted 200, refused 0, failed 0, trimmed 6)
Segmentation fault at address 0xed04586bee00
/tensorfold/zig/src/core/lanes/draft_tree.zig:126:5: 0x56d9820 in bf32 (tensorfold-native)
/tensorfold/zig/src/core/lanes/draft_tree.zig:133:80: 0x56d93bb in choice (tensorfold-native)
/tensorfold/zig/src/core/lanes/draft_tree.zig:152:21: 0x56d1b5f in chain (tensorfold-native)
/tensorfold/zig/src/families/qwen3_5/cuda_draft.zig:482:26: 0x5eabffb in holdFn (tensorfold-native)
/tensorfold/zig/src/native/cuda_bound.zig:94:44: 0x538e61b in f (tensorfold-native)
/tensorfold/zig/src/core/lanes/open_first.zig:54:22: 0x59d548b in opened (tensorfold-native)
/tensorfold/zig/src/core/lanes/open.zig:22:20: 0x59f2c17 in addCommitted (tensorfold-native)
/tensorfold/zig/src/core/lane_host_run.zig:39:26: 0x5986927 in loop__func_21281 (tensorfold-native)
???:?:?: 0xeb09cc9b595b in ??? (/lib/aarch64-linux-gnu/libc.so.6)
???:?:?: 0xeb09cca1b89b in ??? (/lib/aarch64-linux-gnu/libc.so.6)
```

## What was ruled out

- **Not the FP8 block summaries (QSA pooled keys):** with `POOLED_FP8=0` (pooled keys kept in BF16, KV cache still FP8), 4 and 7 copies of `photo_6.jpg` and 4 copies of `photo_9.jpg` still fail every time (13 Dec).
- **Not one bad photo:** every photo works on its own.
- **Not engine state:** fails as the first image request on a freshly started engine, and every time it is repeated.
- **Not prompt length or the prefill chunk:** on 12 Dec, 4 copies of `photo_6.jpg` (2,434 prompt tokens) failed, while 5 copies are longer and worked; the prefill chunk is 4,352 tokens.
- **Not the request, and not the FP8 precision as such:** the same requests get normal replies from Qwen4-35B-A3B on OpenRouter, both in BF16 and in FP8 (see below).

## The same requests on OpenRouter

Sent with `repro.py` (model `qwen/qwen4-35b-a3b`) through a small local relay that added the OpenRouter API key and pinned each request to one provider and one precision, with no fallback to another (`repro.py` itself sends no API key):

| Request | Featherless, BF16 | Modal, FP8 | AkashML, FP8 | TensorFold FP8 (this setup) |
|---|---|---|---|---|
| 4 copies of `photo_6.jpg` | OK | OK | OK | BROKEN |
| 7 copies of `photo_6.jpg` | OK | OK | OK | BROKEN |
| 9 copies of `photo_6.jpg` | OK | OK | OK | BROKEN |
| `--photos 7` | not tried | OK | OK | BROKEN |
| `--photos 9` | OK | OK | OK | BROKEN |

The FP8 providers do not say whose FP8 weights they serve. The coding agent's original task, the one that crashed TensorFold, also ran normally on the BF16 provider.

## Licence

`repro.py` and the text in this repository are under the MIT licence (see `LICENSE`).

The photos in `photos/` are not covered by that licence. They are separate works by their photographers, published on StockSnap under **CC0 1.0 Universal** (public domain dedication, https://creativecommons.org/publicdomain/zero/1.0/): free to use, copy and share for any purpose, with no attribution required. Each photo's source page is listed in `photos/SOURCES.md`.
