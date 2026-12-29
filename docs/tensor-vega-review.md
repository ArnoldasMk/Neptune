# Review of the 14 Tensor Vega patches

Source: https://huggingface.co/Elorenzojr/Tensor-Vega, v2.0, MIT, Copyright (c) 2026 Tensor Games. Base: llama.cpp b13638,
the same commit as Neptune. Reviewed by reading the patches. "Gain" is the author's claim, none was measured here yet.

What matters for our model:

- Experts are **MXFP4**; all other matrices are **Q8_0**. There is no Q3_K or Q4_K tensor.
- Experts are 768 wide inside (latent size) with 4096 hidden units, 10 of 512 per token.
- Attention heads are 256 wide. Only 8 of 40 layers have a K/V cache with one K/V head for 16 query heads. The other 32 are
  recurrent layers. The attention patches can therefore only speed up 8 layers.

| Patch | What it does | Applies to this model? | Hang risk |
|---|---|---|---|
| 0001 | Mask pre-pass for attention on GCN without FP16 | No, Polaris only | Low |
| 0002 | Unpacks 16 Q3_K weights at a time in the matrix shader | No, Q3_K only | Low |
| 0003 | Spreads matrix rows over the shader threads, so that reads do not hit the same shared-memory bank | **Yes**, every tiled matrix product: MXFP4 experts and Q8_0 matrices in prompts | Low, same work per dispatch |
| 0004 | Larger matrix tile for GCN without FP16 | No, Polaris only | Low |
| 0005 | Mask pre-pass for Vega with RADV | Maybe: 8 attention layers, prompts only. Not where the sparse path is used | Low |
| 0006 | New prompt-attention shader `flash_attn_mm.comp`, 64 and 128 wide heads | No, our heads are 256 wide. Needed by 0009, 0012, 0013 | Medium: new shader, long dispatches |
| 0007 | 128x128 matrix tile for Q3_K and Q4_K | No, wrong types. The same idea could be tried for MXFP4 | Low |
| 0008 | Multiplies the expert routing weights in while the matrix product is stored | **Yes**, one pass less per MoE layer when the GPU computes a prompt | Low. Touches the push constants of every expert product |
| 0009 | 0006 for 256-wide heads, from 8,192 cached tokens | Only long prompts, 8 layers | Medium |
| 0010 | Cuts small dense matrix products along K to fill the card | Yes for prompts | **Not overnight**: linked to hangs by the author |
| 0011 | One thread keeps all four query rows of a K/V head while generating | No: made for 4 query heads per K/V head, we have 16 | **Not overnight** |
| 0012 | Reads a q8_0 cache directly in the 0009 shader | Only long prompts, 8 layers | **Not overnight** |
| 0013 | Packs the queries next to K and V, for vision encoders | No | **Not overnight** |
| 0014 | Sizes the GPU jobs of a large graph that follows small ones by its own work, not by the last graph | **Yes**, and it matters: a prompt after a single-token request is otherwise sent as a few undivided jobs | **Lowers the risk** |

## Recommendation

1. **0014 first.** It is a safety fix. The author links the bug it fixes to the last hangs. In b13638 the work per
   submission comes from the previous graph: after a single-token graph, `flops_per_submit` is 0 and nothing is split.
2. **0003 next**, the safest one that could make prompts faster.
3. 0008 after that, only for prompts that run on the GPU.
4. Skip 0001, 0002, 0004, 0007 and 0013: they do not touch this model.
