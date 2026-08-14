# OHRA initialization for CEDex-Grasp

This branch keeps the official CEDex contact-map objective, physical losses,
200-step Adam schedule, analytic-energy ranking, and Isaac Gym validation.  It
adds one controlled method change: CEDex's random Allegro initialization can be
replaced by an OHRA encoder-decoder output, `q_initial`.

The implementation targets a **static terminal grasp**.  It does not optimize
a pregrasp trajectory or use simulator outcomes to select candidates.

## Pose conversion

OHRA stores Allegro actions as 31 values:

```text
[canonical_xyz, canonical_rot6d, 22 canonical joints]
```

CEDex stores 25 values:

```text
[Allegro_base_xyz, Allegro_base_rot6d, 16 Allegro joints]
```

Both projects use the same column-based 6D rotation representation.  OHRA's
canonical palm has translation `[0, 0, -0.095]` in the original Allegro base
frame, so the inverse frame conversion is

```text
t_cedex = t_ohra + R_ohra @ [0, 0, 0.095].
```

`utils/ohra_initialization.py` also applies OHRA's own Allegro joint-order
metadata.  `tests/test_ohra_initialization.py` covers the 16-DOF mapping,
round-trip pose conversion, invalid inputs, and deterministic particle tiling.

## Frozen comparison protocol

The broad comparison uses this order:

1. Freeze eligible objects and one decoder action per object before simulation.
2. Run the official ContactGen checkpoint once per exact OHRA mesh.
3. Optimize the same contact map twice: official random initialization and
   OHRA initialization.  All other optimizer settings remain equal.
4. Lock exactly one candidate per method by final CEDex analytic energy.
5. Evaluate the locked method pair together in one Isaac batch per object.
6. Aggregate over the complete frozen object denominator.

The deterministic manifest rule is `mode=cross`, `metric=pose`, Allegro target
and evaluator, and `strict_valid=true`.  Duplicate objects retain the
lexicographically smallest action id.  No simulator result enters this rule.

## Commands

Paths below are examples and should be replaced with local absolute paths.

```bash
python repro/build_ohra_allegro_manifest.py \
  --bundle /path/to/decoded_actions.pt \
  --asset_root /path/to/OHRA/scaled_assets \
  --output experiments/shared_seed0/manifest.json

python contactgen/inf_mesh_manifest.py \
  --manifest experiments/shared_seed0/manifest.json \
  --output experiments/shared_seed0/contact_maps.pt \
  --seed 0

python repro/prepare_manifest_assets.py \
  --manifest experiments/shared_seed0/manifest.json \
  --output_root data/object/ohra_manifest_shared

python generate_manifest_ohra.py \
  --manifest experiments/shared_seed0/manifest.json \
  --contact_map_file experiments/shared_seed0/contact_maps.pt \
  --output_dir experiments/shared_seed0/random_init \
  --initialization random --num_particles 64 --save_top_k 16 \
  --learning_rate 0.01 --max_iter 200 --seed 0

python generate_manifest_ohra.py \
  --manifest experiments/shared_seed0/manifest.json \
  --contact_map_file experiments/shared_seed0/contact_maps.pt \
  --output_dir experiments/shared_seed0/ohra_init \
  --initialization ohra --ohra_bundle /path/to/decoded_actions.pt \
  --num_particles 64 --save_top_k 16 --learning_rate 0.01 \
  --max_iter 200 --seed 0

# Optional optimization-effect ablation: lock the same raw decoder output.
python repro/export_manifest_ohra_initials.py \
  --manifest experiments/shared_seed0/manifest.json \
  --bundle /path/to/decoded_actions.pt \
  --output_dir experiments/shared_seed0/raw_ohra
```

For evaluation, make Isaac Gym importable and expose its compiler tools.  Run
different shards on different physical GPUs; each process sees its assigned
GPU as local device zero.

```bash
export PYTHONPATH=/path/to/isaacgym/python:$PYTHONPATH
export PATH=$CONDA_PREFIX/bin:$PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

CUDA_VISIBLE_DEVICES=3 python repro/evaluate_manifest_grasps.py \
  --manifest experiments/shared_seed0/manifest.json \
  --asset_root data/object/ohra_manifest_shared \
  --method random=experiments/shared_seed0/random_init/allegro_top1.pt \
  --method ohra=experiments/shared_seed0/ohra_init/allegro_top1.pt \
  --output_dir experiments/shared_seed0/evaluation \
  --shard_index 0 --num_shards 4 --gpu 0

python repro/aggregate_manifest_eval.py \
  --manifest experiments/shared_seed0/manifest.json \
  --results_dir experiments/shared_seed0/evaluation/objects \
  --method random --method ohra \
  --output experiments/shared_seed0/evaluation/summary.json
```

The evaluator writes a per-input success mask instead of requiring stdout
parsing.  Missing optimization outputs, evaluator errors, and missing object
results never disappear from the denominator.  `claim_ready` is true only if
every frozen object has both locked candidates and a valid simulator result.

## Relevant files

- `utils/ohra_initialization.py`: validated OHRA-to-CEDex conversion.
- `generate_manifest_ohra.py`: paired optimizer entry point; no simulator import.
- `contactgen/inf_mesh_manifest.py`: exact-mesh ContactGen inference.
- `repro/build_ohra_allegro_manifest.py`: pre-simulation cohort freeze.
- `repro/evaluate_manifest_grasps.py`: paired, sharded final evaluation.
- `repro/aggregate_manifest_eval.py`: strict full-denominator aggregation.
- `repro/export_manifest_ohra_initials.py`: frozen pre-optimization ablation.
- `repro/check_allegro_fk_mapping.py`: independent FK/visual-frame witness.
