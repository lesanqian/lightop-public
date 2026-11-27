# gfx928 (K100_AI) prebuilt asm 鈥?mqa_logits

This directory ships the assembled kernel blob `mqa_logits/test_mqa_logits.co` for
**gfx928** (Hygon K100_AI, gcnArchName `gfx928:sramecc+:xnack-`, 120 CU), which the
repo previously had no prebuilt tree for (only gfx936 and gfx938 existed), so
`LIGHTOP_ASM_DIR` fell back to `<repo>/third_party/hsa/gfx928/...` and
`hipModuleLoad` failed with `HIP error (file not found)`.

## Why it is a copy of the gfx936 blob

1. Disassembly of the shipped gfx936 and gfx938 blobs is identical except for the
   source-filename comment lines (`diff` = 4 lines); opcode mix is generic CDNA3 MMA
   (`v_mmac_f32_16x16x16_f16`, `v_mmac_f32_16x16x16_bf16`, `v_fma_f32`, ...).
2. `csrc/mqa_logits/mqa_logits_asm.cu` compiles gfx936 and gfx928 through the SAME
   branch: `#if defined(__gfx936__) || defined(__gfx928__)` using
   `__builtin_amdgcn_mmac_f32_16x16x16f16` / `...bf16`; only gfx938 uses the
   `__builtin_hcu_mmac_*_lit_lts` variant.
3. `setup.py` already lists gfx928 in its default arch set
   (`default_archs = 'gfx928;gfx936;gfx938'`).
4. `hipModuleLoad` accepts the gfx936 blob on gfx928 hardware and returns `hipSuccess`.

md5 of this blob: `7e0d94f7d09dfb19a033b0ada3d70e69` (identical to `hsa/gfx936/mqa_logits/test_mqa_logits.co`).

## Validation on gfx928 (torch 2.13.0+dtk2610, lightop 0.6.0, K100_AI)

| case | result |
|---|---|
| BF16, q=16 kv=66 h=8 | PASS, mask_eq=True, maxerr 1.14e-05 |
| BF16, q=127 kv=4096 h=64 | PASS, mask_eq=True, maxerr 6.10e-05 |
| FP8 | NOT supported on gfx928 鈥?see below |

FP8 is intentionally unavailable here: `builtin_amdgcn_mmac_fp8` is a no-op
(`return;`) for gfx936/gfx928 and only emits `__builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts`
on gfx938. Use `lightop.fp8_fp4_mqa_logits` (deep_gemm path) if FP8 logits are required.

## Files

- `mqa_logits/test_mqa_logits.co` 鈥?the device blob (`mqa_logits_128x128x32`).
- `mqa_logits/test_mqa_logits.co.disasm` 鈥?`llvm-objdump -d` listing of the blob,
  kept for reference / review.
