
#!/usr/bin/env python3
"""
Keep only the newest 256 transitions in a TD3 checkpoint,
while expanding replay-buffer capacity to 100,000.

Usage:
    python trim_checkpoint_buffer.py td3_checkpoint.pt

    python trim_checkpoint_buffer.py td3_checkpoint.pt \
        --output td3_checkpoint_100k.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch


KEEP = 256
NEW_CAPACITY = 10000


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()

    if isinstance(value, np.ndarray):
        return value

    return None


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()

    source = args.checkpoint

    output = args.output or source.with_name(
        source.stem + "_100k" + source.suffix
    )

    if not source.is_file():
        raise FileNotFoundError(source)

    if output.resolve() == source.resolve():
        raise ValueError("Output must differ from original checkpoint.")

    checkpoint = torch.load(
        source,
        map_location="cpu",
        weights_only=True
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("Expected checkpoint dictionary.")

    if "replay-buffer" not in checkpoint:
        raise KeyError("Missing replay-buffer entry.")

    rb = checkpoint["replay-buffer"]

    if not isinstance(rb, dict):
        raise TypeError("Replay-buffer state must be a dictionary.")

    # Identify metadata fields.
    size_key = next(
        (k for k in ("size", "_size", "current_size") if k in rb),
        None
    )

    ptr_key = next(
        (k for k in ("ptr", "_ptr", "position", "write_index") if k in rb),
        None
    )

    capacity_key = next(
        (k for k in ("max_size", "capacity", "_max_size") if k in rb),
        None
    )

    if size_key is None or ptr_key is None:
        raise KeyError(f"Could not identify metadata: {list(rb.keys())}")

    size = int(rb[size_key])
    ptr = int(rb[ptr_key])

    # Collect arrays.
    arrays = {}

    for key, value in rb.items():

        arr = to_numpy(value)

        if arr is not None and arr.ndim >= 1:
            arrays[key] = (value, arr)

    # Determine original capacity.
    if capacity_key is not None:
        old_capacity = int(rb[capacity_key])
    else:
        likely = [
            arr.shape[0]
            for key, (_, arr) in arrays.items()
            if key not in (size_key, ptr_key)
            and arr.shape[0] >= max(size, 1)
        ]

        if not likely:
            raise ValueError("Could not infer original capacity.")

        old_capacity = max(likely)

    if size < 0 or size > old_capacity:
        raise ValueError("Invalid buffer size.")

    if ptr < 0 or ptr >= old_capacity:
        raise ValueError("Invalid buffer pointer.")

    if NEW_CAPACITY < KEEP:
        raise ValueError("New capacity must be at least KEEP.")

    # Identify transition arrays.
    transition_fields = {
        key: pair
        for key, pair in arrays.items()
        if key not in (size_key, ptr_key, capacity_key)
        and pair[1].shape[0] == old_capacity
    }

    if not transition_fields:
        raise ValueError("No transition arrays identified.")

    # Conventional ring-buffer chronology.
    if size < old_capacity and ptr != size:
        raise ValueError(
            "Unexpected pointer for partially filled buffer."
        )

    keep = min(KEEP, size)

    if size == old_capacity:
        indices = (
            np.arange(ptr - keep, ptr) % old_capacity
        ).astype(np.int64)
    else:
        indices = np.arange(
            size - keep,
            size,
            dtype=np.int64
        )

    # Expand every transition array to NEW_CAPACITY.
    for key, (original, arr) in transition_fields.items():

        expanded = np.zeros(
            (NEW_CAPACITY,) + arr.shape[1:],
            dtype=arr.dtype
        )

        selected = arr[indices].copy()

        expanded[:keep] = selected

        if isinstance(original, torch.Tensor):
            rb[key] = torch.as_tensor(
                expanded,
                dtype=original.dtype
            )
        else:
            rb[key] = expanded

    # Update replay-buffer metadata.
    rb[size_key] = keep
    rb[ptr_key] = keep % NEW_CAPACITY

    if capacity_key is not None:
        rb[capacity_key] = NEW_CAPACITY

    # Save new checkpoint.
    torch.save(checkpoint, output)

    print("\n========== CHECKPOINT EXPANDED ==========")

    print(f"Original checkpoint : {source}")
    print(f"New checkpoint      : {output}")

    print(f"Old capacity        : {old_capacity}")
    print(f"New capacity        : {NEW_CAPACITY}")

    print(f"Old transitions     : {size}")
    print(f"Transitions kept    : {keep}")

    print(f"New buffer size     : {rb[size_key]}")
    print(f"New buffer pointer  : {rb[ptr_key]}")

    print("Actor/critic weights preserved.")
    print("Other checkpoint fields preserved.")

    print("=========================================\n")


if __name__ == "__main__":
    main()

