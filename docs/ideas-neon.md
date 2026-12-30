# Suggestions of Google's assistant, checked on 30 December 2026

Investigated only, no engine change. Tools: `bench/ideas_sim.py` (expert traces), `bench/first.py` (time and clocks of each token), `bench/vk_barrier` (cost of a
barrier), `GGML_VK_SYNC_LOGGER=1` (number of barriers). Everything at 120K tokens of context, except the traces (short contexts and a 4K document).

| Suggestion | He expects | Found | Verdict |
|---|---|---|---|
| Pin the GPU clocks, for generation | 2.0 to 3.5 ms | The core reaches 1,500 to 1,560 MHz by itself after about 30 tokens, memory stays at 800. The card is then at 162 to 164 of 165 W | No gain once it runs. The first 16 tokens are 1 to 5 ms slower each |
| Fuse router, top-K and cache lookup | 1.0 to 1.8 ms | Router, top-K and weights are one step already. One more fusion saves 28 barriers, 0.06 to 0.09 ms | No |
| Fuse Gate, Up and SwiGLU | 1.5 to 2.5 ms | The model has no gate and no SwiGLU. Up and its ReLU^2 are one step already | Does not apply |
| Remove barriers | part of 3 to 5 ms | 638 barriers per token, 2.0 to 3.2 us each (5.7 us after long steps): 1.3 to 2.0 ms for all. Independent steps already run without one | A fraction of that, perhaps 0.5 ms (estimate) |
| Record the commands once | 1.0 to 1.5 ms | Recording takes 0.7 ms, and the GPU is idle then. The 1.5 ms between tokens are something else | At most 0.7 ms. The best idea for generation, medium effort |
| Global slot pool | 0.8 to 1.4 ms with the next line | It is one pool for all 28 layers already | Exists |
| 2-hit admission, S3-FIFO, W-TinyLFU | +5 to +10 points of hits | Now 42.9%. 2-hit 41.3 to 41.6, S3-FIFO 40.7, TinyLFU 36.9, quota per layer 42.3. All but TinyLFU copy 4 to 7 times more experts | Worse. Knowing the future would give 62.7% |
| Keep the experts of the end of the prompt, seed the cache from disk | 6 to 10 ms for 50 to 100 tokens | An empty cache is back at a normal hit rate after 4 tokens | No. The cause is another one, see below |
| CPU kernel that loads an expert once for several tokens | 1.5 to 3 ms per check | Exists, for up to 8 tokens | Exists |
| MTP is slow because of more experts | 16 to 19 experts for 2 tokens, 22 to 27 for 3 | 16.1 to 17.1 and 21.5 to 23.1 | He is right about the cause |
| RAM fix unlocks MTP | CPU part 15.4 -> 9.5 to 10.5 ms | The CPU reads each node locally: 22.5 + 32.6 GB/s now, about 2 x 32.6 after the fix. That gives about 12.6 ms (estimate) | Helps less than he expects. Measure after the fix |

## New: why the first answer is slow

One stall of 1.3 to 1.4 s at the second token, the rest runs at normal speed. The main thread compiles shaders then (`shaderc_compile_into_spv` from
`ggml_vk_compile_shader_variant`). llama.cpp compiles them when the first graph with one token needs them, after every start of the server.
A dummy request of 4 tokens after the start (2.6 s) cuts the stall to 0.35 s. The first 192 tokens then run at 26.7 instead of 24.5 tok/s.

## New: memory clock during prompts

While the card reads a prompt, the memory clock is at 167 MHz for 55% of the time and at 800 MHz for the rest. The card is at its limit of 165 W all the time, and the
junction reaches 87 to 89 C. If the slow memory costs time, pinning it to 800 MHz would make prompts faster. It could also take power from the core and gain nothing.
Only a test can tell. It needs root, and the brief does not allow clock settings, so the user has to decide. His commands use `card0`: the Vega is `card2`.

## Corrections of our own report

- "The first answer is slower because the expert cache is still cold" was wrong, see above.
- "The core runs at about 1,050 to 1,250 MHz, because the load comes in short pieces" was wrong. That was an average that included the start.
