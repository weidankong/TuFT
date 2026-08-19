#!/usr/bin/env python3
"""Issue #140 end-to-end verification (seeded run must own its own checkpoint).

This exercises the FIX: when a training run is seeded from another run's
checkpoint (cross-run ``load_state``), the destination run materializes a
checkpoint of its own, so restart recovery can resume it instead of recreating
a fresh adapter.

Two phases, mirroring what you'd do by hand:

  Phase "seed"   start a source run, train it, save a checkpoint; start a
                 second (destination) run and load the source checkpoint into
                 it. Assert the destination now owns its own checkpoint.

  Phase "check"  run AFTER killing and restarting the server (so restart
                 recovery ran). Re-attach to the destination run from its own
                 checkpoint and assert it can still train — the seeded weights
                 survived the restart.

Usage:
  # terminal 1: server with persistence (README section 6)
  #   ./examples/cpu_run/run_example.sh --port 10610   (config persistence.mode: FILE|REDIS)
  uv run python examples/cpu_run/verify_seeded_restart.py --phase seed
  #   ^ prints the destination run id; then KILL the server and restart it
  uv run python examples/cpu_run/verify_seeded_restart.py --phase check --run-id <id>
"""

from __future__ import annotations

import argparse
import sys

import tinker
from tinker import types


def _connect(base_url: str, api_key: str) -> tinker.ServiceClient:
    return tinker.ServiceClient(base_url=base_url, api_key=api_key)


def _datum() -> types.Datum:
    """Small fake datum; token ids are placeholders (dummy/CPU backend)."""
    return types.Datum(
        model_input=types.ModelInput.from_ints([3, 4, 5, 6]),
        loss_fn_inputs={
            "target_tokens": types.TensorData(
                data=[7, 8, 9, 10], dtype="int64", shape=[4]
            ),
            "weights": types.TensorData(data=[1.0, 1.0, 1.0, 1.0], dtype="float32", shape=[4]),
        },
    )


def phase_seed(args: argparse.Namespace) -> int:
    client = _connect(args.base_url, args.api_key)
    rest = client.create_rest_client()

    # --- source run: train a bit and save a checkpoint ---
    source = client.create_lora_training_client(base_model=args.base_model, rank=args.rank)
    source.forward_backward([_datum()], "cross_entropy").result(timeout=60)
    source.optim_step(types.AdamParams(learning_rate=1e-4)).result(timeout=60)
    saved = source.save_state(args.source_ckpt_name).result(timeout=60)
    print(f"[1] source run trained; checkpoint at: {saved.path}")

    # --- destination run seeded from the source checkpoint ---
    dest = client.create_lora_training_client(base_model=args.base_model, rank=args.rank)
    dest_run_id = dest.get_info().model_id
    print(f"[2] destination run created: {dest_run_id}")

    before = rest.list_checkpoints(dest_run_id).result(timeout=30)
    assert len(before.checkpoints) == 0, "destination run should start with no checkpoint"

    # The FIX under test: seeding via cross-run load must materialize a
    # checkpoint owned by the destination run.
    dest.load_state_with_optimizer(saved.path).result(timeout=60)
    ckpts = rest.list_checkpoints(dest_run_id).result(timeout=30)
    print(f"[3] checkpoints owned by destination after load: {len(ckpts.checkpoints)}")
    for ck in ckpts.checkpoints:
        print(f"      * type={ck.checkpoint_type} path={ck.tinker_path}")

    if not ckpts.checkpoints:
        print("FAIL: destination run owns no checkpoint after cross-run load.", file=sys.stderr)
        return 1

    seed_type = ckpts.checkpoints[0].checkpoint_type
    if seed_type != "training":
        print(f"FAIL: expected a 'training' checkpoint, got '{seed_type}'.", file=sys.stderr)
        return 1

    print("\n[PASS] destination run owns its own materialized checkpoint (the fix).")
    print("\nNow verify restart recovery:")
    print(f"  1. kill the server  (simulated crash)")
    print(f"  2. restart it with the SAME persistence store (README section 6)")
    print(f"  3. run:  uv run python examples/cpu_run/verify_seeded_restart.py \\")
    print(f"             --phase check --run-id {dest_run_id}")
    return 0


def phase_check(args: argparse.Namespace) -> int:
    client = _connect(args.base_url, args.api_key)
    rest = client.create_rest_client()

    try:
        run = rest.get_training_run(args.run_id).result(timeout=30)
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: could not look up run {args.run_id}: {exc}", file=sys.stderr)
        print("Hint: restart recovery only works if the server was restarted with the",
              "same persistence store (persistence.mode: FILE or REDIS in the config).",
              file=sys.stderr)
        return 1

    print(f"[1] run found after restart: id={run.training_run_id} "
          f"base_model={run.base_model} corrupted={run.corrupted}")
    if run.corrupted:
        print("FAIL: the run was flagged corrupted on recovery.", file=sys.stderr)
        return 1

    ckpts = rest.list_checkpoints(args.run_id).result(timeout=30)
    train_ckpts = [c for c in ckpts.checkpoints if c.checkpoint_type == "training"]
    print(f"[2] checkpoints after restart: {len(train_ckpts)} training checkpoint(s)")
    if not train_ckpts:
        print("FAIL: destination run has no training checkpoint after restart.", file=sys.stderr)
        return 1
    resume_path = train_ckpts[-1].tinker_path
    print(f"      resuming from {resume_path}")

    # Re-attach from the run's OWN checkpoint and verify training still works.
    resumed = client.create_training_client_from_state_with_optimizer(
        resume_path, base_model=args.base_model
    )
    fwdbwd = resumed.forward_backward([_datum()], "cross_entropy").result(timeout=60)
    print(f"[3] forward_backward on recovered run OK; metrics={fwdbwd.metrics}")
    print("\n[PASS] restart recovery restored the seeded run with its weights "
          "(no fresh adapter, no failed futures).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["seed", "check"], required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:10610")
    parser.add_argument("--api-key", default="tml-local-dev-key")
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--source-ckpt-name", default="seed-source")
    parser.add_argument("--run-id", help="(check phase) destination run id printed by seed phase")
    args = parser.parse_args()

    if args.phase == "seed":
        return phase_seed(args)
    return phase_check(args)


if __name__ == "__main__":
    raise SystemExit(main())