# PoM CUDA fatbin manifest

0.16.2 lock-step walk: `pom_mine_v5_lockstep_seeded` (four nonces per warp) and
`pom_mine_v5_lockstep2_seeded` (two nonces per warp) walk the H15/H16 context-pad
jobs over one contiguous copy of the model weights in the walk's canonical layout.
The nonces of one warp advance in lock-step, one lane group per nonce, so the
snippet fold is computed once per nonce instead of once per lane, and tile copies
are coalesced. The lock-step kernels require the contiguous canonical blob: on
mining-only cards the raw weight upload, on inference cards the engine's own
weights when the engine places them in canonical order (`KERYX_CANONICAL_WEIGHTS`,
default on).

Before first use on a card, the host cross-checks both widths and tile layouts
against the established fast kernel on the live job and times the exact candidates;
a mismatch leaves the card on the established kernel. The lock-step kernels are
selected only on compute capability 8.0 and newer. `KERYX_POM_V5_LOCKSTEP=0`
disables them. All earlier entry points (including `pom_mine_v5_ncf_fast_seeded`
with its SM80/SM86 cached asynchronous tile loads) are retained unchanged in
behavior and remain the fallback.

0.19.4 additions: `pom_mine_v4_classic_sf_seeded` and the check kernels `pom_check_v4_seeded` /
`pom_check_v4_classic_sf_seeded` (walk for cards without int8 tensor cores; the legacy package
compiles them from source), the lock-step layouts `pom_mine_v5_inplace{2_ldsm_w2,3_ldsm_w4,4_ldsm_w4,5_ldsm,6_ldsm}_{ms,msf}_seeded`
and `pom_check_v5_folds`. Every new kernel gives the results of the established ones; the host
compares them on the live job before use (the classic one on every nonce of its first batch, the
fold table entry by entry) and times them per card. All earlier entry points keep their sm_80
machine code (checked by `cuda/regenerate-pom-fatbin.sh` against the 0.19.3 image).

- Compiler: NVIDIA CUDA 13.4, `nvcc V13.4.92`
- Source: `src/pom_mine.cu`
- Source SHA-256: `db6a884389cc4be7951e7a783853773992d47202185ef15fd70a5869bdd962dc`
- Artifact: `cuda/pom_mine.fatbin`
- Artifact SHA-256: `18fd07eb91a7f6cf09e094d24e2a3ccdaf1375b13251b018a6fdc023325cc6a5`
- Artifact size: 37848584 bytes
- Native SASS: sm_75, sm_80, sm_86, sm_87, sm_88, sm_89, sm_90, sm_100, sm_103, sm_110,
  sm_120, sm_121
- Forward-compatible PTX: compute_75 and compute_80

The host selects the established fast entry point for context-pad jobs on sm_80, sm_86 and
sm_120 when the lock-step walk is unavailable or disabled. Other architectures and pre-H15
jobs retain the established solver. `KERYX_POM_V5_FAST=0` selects the established path for
diagnosis.

Rebuild with `cuda/regenerate-pom-fatbin.sh OUTPUT BASELINE`; retain the baseline
for the established-kernel SASS comparison.

The optional `pom_mine_v5_inplace2_seeded` and `pom_mine_v5_inplace4_seeded`
kernels preload the matrix fragments before reusing one tile buffer, reducing
shared memory from 3 KiB to 2 KiB per nonce. Merkle parents from independent
nonces share the finish phase. A warmed, interleaved per-card comparison selects
the layout; a new layout must beat the established one by at least 0.5%.
`KERYX_POM_V5_INPLACE=0` excludes the new layouts for diagnosis. All 168
established native functions across the 12 architectures are instruction-identical
to the v0.16.2 baseline; the additional layouts have separate entry points.
