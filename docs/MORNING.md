# Report, 30 December 2026: 128K context

Measured with 120,000 tokens in a context of 131,072, one slot, q8_0 KV cache, 224 GB of RAM (channel A one module short), unless marked
"estimate". Everything is on branch `phase5-128k`, nothing is pushed or merged. The report of the first night is `MORNING-2026-12-29.md`.

## 1. Result

| | Stock, command of the brief | Stock, best settings | Neptune | From settings | From code |
|---|---|---|---|---|---|
| Prompt | 28 tok/s | 112 tok/s | **253 tok/s** | 4.0x | 2.3x |
| Generation | 5.7 to 9.6 tok/s | 9.4 tok/s | **28.6 tok/s** (20.5 in the first answer after a start) | about none | 3.0x |

- Five alternating runs of the last two, two runs of the first. The first answer is slower because the expert cache is still cold.
- **The target of 30 tok/s is missed by about 5% on normal text.** N-gram drafts lift repeated code (an edit of a file)
  from 27.0 to 35.5 tok/s at 120K, but text with wrong guesses drops from 28.8 to 26.1 (two runs each). `serve.sh` has them on.
- Generation is about the same at 4K, 32K and 64K (27.7 to 27.8, a slightly older build). Prompts: 265, 260 and 251 tok/s.
- Start: `bench/serve.sh` (port 8080). Repeat the comparison: `bench/stock.sh run 1024 1000 0`, commands and all runs in `bench/results-deep.csv`.

## 2. Where the time goes (34.4 ms per token)

| GPU | of which waiting for the CPU | Between tokens | Preparing | Waiting outside the GPU | CPU experts, mostly hidden behind the GPU |
|---|---|---|---|---|---|
| 31.4 ms | 1.4 ms | 1.5 ms | 0.7 ms | 0.8 ms | 15.4 ms |

Pure GPU work went from 28.9 to about 25 ms when measured per operation. Below 25 ms is not reached: reading the weights alone takes
13.4 ms, the rest is spread over many small steps with a wait between them.

VRAM: weights 4379 MiB, KV cache 680, state 54, compute 976, expert cache 1600 (501 experts).
With `-c 32768` the KV cache takes 170 MiB instead of 680, everything else is the same.

## 3. Your points

- **Reuse:** a follow-up reads only its new tokens (7 to 61 tokens, 2 to 4 s in total). After a restart too (8 tokens). An edit in the
  middle of a long message goes back to the last checkpoint before it, so it reads at most 8192 tokens more than needed.
- **Quality at 128K:** 12 of 12 facts found at depths of 2 to 98%, in both directions.
  Against f16, Neptune (KL 0.0011) is as close as stock (0.0014). Stock also finds 12 of 12. Neptune against stock: same best token 64 of 64.
- **Text can differ from run to run.** Greedy answers can change after some tokens when the cache or drafts put an expert on the CPU instead
  of the GPU, because both round differently.
- **Slow first long prompt:** the compute buffer was freed and allocated again, sometimes in system memory. Fixed.
- **MTP:** works, no checkpoint restores, but slower (measured in a short context): 1 draft token 22 to 26 tok/s, 2 tokens 22 to 30, no draft 29 to 30.
- **BF16 tensors:** there are none, the other weights are Q8_0 and F32. Nothing to convert.
- **PolyStrata** (newest, 30 December): slower, dropped. At 120K it reads 70 tok/s and writes 21.8, against 253 and 28.6 for Neptune.
- **Refilling the expert cache after a prompt:** no gain (28.5 with and without), not kept.

## 4. Incidents

- No GPU fault. The comparison runs reached 82 C at most, without a pause. Longer runs reached 87 C at the junction sensor: the script then paused them until 70 C,
  as the brief asks, and marked the results.
- **Your 2 TB SSD is failing** (`/dev/sda`, Samsung 870 EVO, `/mnt/SamsungSSD`, 1.6 TB used): thousands of read errors today, always in the same few
  places. Neptune is not on it. Back it up.

## 5. Decisions for you

1. **Merge `phase5-128k` into `neptune`?** I recommend it. It is 43 commits. `docs/decisions.md` lists them, nearly every part has a switch.
2. **30 tok/s:** about 1.1 ms per token is missing. The eighth RAM module would save at most 2 ms (estimate), so it could be just enough. More fusing of
   small GPU steps gives little each. I recommend to stop here.
3. **N-gram drafts on or off by default?** On, if you mostly edit code. For prose, remove the `--spec-type` line from `bench/serve.sh`.
4. `polystrata-qwen4.service` (your Qwen4) is still off. It cannot run next to Neptune, both need the whole Vega.
