# Neptune

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) tuned for one PC: it runs Mistral 5 Nano (95B MoE, 53 GB) with 128K context on an 8 GB Vega 56.
The experts stay in RAM. The CPU and the GPU compute them together, and the GPU keeps the ones used most in a cache.

## Results

Tokens per second, one chat at a time:

| | Reading (pp) | Writing (tg) |
|---|---|---|
| Coding agent session, up to 21K context | 354 | 36.9 |
| At 110K to 131K context | 426 to 464 | 34 |
| A 112K document from the start | 492 | - |
| Stock llama.cpp at 120K, its best settings | 112 | 9.4 |

The agent session has many short messages, which read slower per token. Long messages (2,900 to 12,000 tokens) were used at 110K and above.
Stock was measured on 30 December 2026 with a similar test, the others on 2 January 2027: two rounds of the agent session, one run of the rest.
Quality at 120K: 24 of 24 hidden facts found, and the token probabilities are as close to the reference (f16 KV cache) as those of stock llama.cpp.

## Hardware

- GPU: Radeon RX Vega 56, 8 GB, 165 W limit, PCIe 3.0 x16, Mesa 26.3 (RADV)
- CPU: Threadripper 2990WX, 16 threads used
- RAM: 256 GB DDR4-2400, about 100 GB needed
- Linux 7.3 (Gentoo). A second card drives the monitors, the model needs almost all of the VRAM

## Config

- Model: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`, with its MTP head in Q8_0 for drafts of one token
- 131072 context, KV cache in q8_0, batch 6144 / 3072, expert cache 1634 MiB
- All settings are in [`bench/serve.sh`](bench/serve.sh), what was tried and measured until 1 January in [`docs/decisions.md`](docs/decisions.md)

```sh
bench/build.sh . && bench/freeze.sh . serve   # build, the model files go to models-local/
bench/serve.sh                                # OpenAI API on 127.0.0.1:8080
bench/serve.sh --ngram                        # n-gram drafts in place of MTP: reads a little faster, writes slower, may be better for repeated code
```

The settings fit this PC. On other hardware the numbers will differ, and the cache sizes need to be changed.
