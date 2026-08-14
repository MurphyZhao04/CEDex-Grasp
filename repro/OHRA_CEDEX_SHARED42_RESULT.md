# OHRA-initialized CEDex static-grasp result

Run id: `ohra_cedex_shared42_seed0`

This is a controlled integration result, not a reproduction of the full CEDex
paper benchmark.  It evaluates the 42 distinct objects that have both an exact
OHRA mesh and an eligible Allegro decoder action in the specified bundle.

## Frozen protocol

- Eligible OHRA records: `mode=cross`, `metric=pose`, Allegro target and
  evaluator, and `strict_valid=true`.
- Duplicate objects: lexicographically smallest action id, decided before any
  simulator call.
- Contact prior: one sample from the official CEDex ContactGen checkpoint per
  exact OHRA mesh, with seed `object_index`.
- Optimization: official CEDex losses, 64 particles, learning rate `0.01`, and
  200 iterations (150 full-objective plus 50 penetration-only).
- Candidate lock: minimum final CEDex analytic energy; no simulator query.
- Final evaluation: official CEDex Isaac validator.  It closes the hand, applies
  six sequential orthogonal forces for one second each, and succeeds when total
  object displacement is at most 2 cm.
- Denominator: all 42 frozen objects.  Missing candidates and evaluation errors
  cannot be removed from the denominator.

## Result

| Method | Successful objects | Rate | Wilson 95% interval |
|---|---:|---:|---:|
| Raw OHRA decoder output | 24 / 42 | 57.14% | 42.21%–70.88% |
| CEDex, official random initialization | 42 / 42 | 100.00% | 91.62%–100.00% |
| **CEDex, OHRA `q_initial`** | **41 / 42** | **97.62%** | **87.68%–99.58%** |

CEDex refinement raises this OHRA cohort by 17 successful objects, or 40.48
percentage points.  The requested OHRA-initialized method exceeds 90% on this
cohort, but it does **not** beat the same-condition CEDex random-initialization
control (41/42 versus 42/42).  The only OHRA-initialized failure is
`core-cellphone-39359aaddcc4b761b0a79e28606cb167`, frozen action
`pair_000500|cross|pose`; no post-hoc replacement was performed.

The Random/OHRA labels were identical when evaluated once as two-method batches
and again as three-method batches including raw OHRA.  Thus, the reported
method comparison did not change with batch size 2 versus 3 in these runs.

## Integrity witnesses

| Artifact | SHA-256 |
|---|---|
| OHRA decoded-action bundle | `440c2dcfb9da55700ba7d38a6a1c9307a2ca90c7fa1b671930b5e5cb7edd425f` |
| Official ContactGen checkpoint | `e47fc25bdb427f149f73c112647b7145ed8b194b17b8b25f315f96686d75de51` |
| Frozen 42-object manifest | `9266c9891401964c6fcfe1a54f4364050d30743b7a3b46424d8ec4cf793bb3f0` |
| Frozen contact maps | `b16e58b50a7e7ccfbdc9e6fedfa45ea57699e9857b4ce5dfe77f7bea45181640` |
| Raw OHRA locked grasps | `f291b4956bfe0387f2a93a3dd8a3171d68b99df04ff8117e1261aeb5201b0283` |
| Random-init CEDex locked grasps | `0cd56ad30981b9dfa01f6238fa704245ea5211686217877cb2f4409027ee7867` |
| OHRA-init CEDex locked grasps | `e47a16986fc905abeb6810ac33f1ac4dcf56434de172f2bf76b43c694caa5073` |
| Three-method evaluation summary | `eb19c53b994bdafcd3c12280e776848c34f39c2bb76dc67c5fdbfeb609393f16` |

The result aggregator reported `claim_ready=true`, 42/42 candidates for each
method, zero missing result files, zero invalid results, and zero evaluator
errors.  The pre-simulation output audit also passed for both optimized methods.

## Scope limits

- The 42-object cohort is determined by overlap with an existing OHRA decoder
  bundle; it is not the full official CEDex object suite.
- This run establishes static terminal-grasp success under the official CEDex
  validator.  It does not test pregrasp motion, a real robot, or a second
  physics engine.
- Published baseline numbers from different object sets or success rules are
  not directly comparable to this 42-object rate.
- Because the same-condition random-init control is 42/42, no claim of beating
  CEDex itself is supported by this experiment.
