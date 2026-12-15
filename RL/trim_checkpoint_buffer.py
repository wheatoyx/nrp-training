
#!/usr/bin/env python3
"""
Prepare a TD3 checkpoint for a new training level.

Features:
    - Keep a freely selected number of newest replay transitions.
    - Expand or change replay-buffer capacity.
    - Optionally reset critic and critic target networks.
    - Reset critic optimizer state when resetting critics.
    - Preserve actor, actor target and actor optimizer.

Examples:

    # Reset critic and clear replay buffer
    python trim_checkpoint_buffer.py checkpoint.pt \
        --keep 0 --new-capacity 50000 --reset-critic

    # Reset critic and retain newest 1000 transitions
    python trim_checkpoint_buffer.py checkpoint.pt \
        --keep 1000 --new-capacity 50000 --reset-critic

    # Keep all transitions
    python trim_checkpoint_buffer.py checkpoint.pt --keep all

    # Keep newest 500 transitions
    python trim_checkpoint_buffer.py checkpoint.pt --keep 500
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import model_structure
import rl_utils as cfg


def to_numpy(value):

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()

    if isinstance(value, np.ndarray):
        return value

    return None


def scalar_value(value):
    """Convert scalar metadata to Python int."""

    if isinstance(value, torch.Tensor):
        return int(value.item())

    return int(value)


def preserve_scalar_type(original, value):
    """Preserve tensor metadata where applicable."""

    if isinstance(original, torch.Tensor):
        return torch.tensor(value, dtype=original.dtype)

    return value


def find_key(dictionary, candidates):

    for key in candidates:
        if key in dictionary:
            return key

    return None


def reset_critic(checkpoint):

    print("\nResetting critic networks...")

    # Create a freshly initialised TD3 agent.
    device = "cpu"

    fresh_agent = model_structure.TD3(
        cfg.STATE_DIM,
        128,
        device=device
    )

    # Identify critic attributes.
    if not hasattr(fresh_agent, "critic"):
        raise AttributeError(
            "TD3 agent has no 'critic' attribute."
        )

    if not hasattr(fresh_agent, "critic_target"):
        raise AttributeError(
            "TD3 agent has no 'critic_target' attribute."
        )

    # Identify checkpoint keys.
    critic_key = find_key(
        checkpoint,
        ["critic", "critic_state_dict"]
    )

    critic_target_key = find_key(
        checkpoint,
        ["critic_target", "critic_target_state_dict"]
    )

    optimizer_key = find_key(
        checkpoint,
        ["critic_optimizer", "critic_optim"]
    )

    if critic_key is None:
        raise KeyError("Could not find critic in checkpoint.")

    if critic_target_key is None:
        raise KeyError("Could not find critic_target in checkpoint.")

    # Replace critic weights with fresh initialisation.
    checkpoint[critic_key] = fresh_agent.critic.state_dict()

    checkpoint[critic_target_key] = (
        fresh_agent.critic_target.state_dict()
    )

    # Reset critic optimizer state.
    if optimizer_key is not None:
        checkpoint[optimizer_key] = (
            fresh_agent.critic_optimizer.state_dict()
        )
        print("Critic optimizer reset.")

    print("Critic network reset.")
    print("Critic target reset.")
    print("Actor weights preserved.")
    print("Actor target preserved.")


def main():

    parser = argparse.ArgumentParser(
        description="Prepare TD3 checkpoint for a new training level."
    )

    parser.add_argument(
        "checkpoint",
        type=Path,
        help="Input TD3 checkpoint."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output checkpoint path."
    )

    parser.add_argument(
        "--keep",
        type=str,
        default="0",
        help="Number of newest replay transitions to retain, or 'all'."
    )

    parser.add_argument(
        "--new-capacity",
        type=int,
        default=50000,
        help="New replay-buffer capacity."
    )

    parser.add_argument(
        "--reset-critic",
        action="store_true",
        help="Reinitialise critic, critic target and critic optimizer."
    )

    args = parser.parse_args()

    source = args.checkpoint

    output = args.output or source.with_name(
        source.stem + "_prepared" + source.suffix
    )

    if not source.is_file():
        raise FileNotFoundError(source)

    if output.resolve() == source.resolve():
        raise ValueError(
            "Output must differ from original checkpoint."
        )

    if args.new_capacity <= 0:
        raise ValueError("New capacity must be positive.")

    # Parse KEEP.
    if args.keep.lower() == "all":
        keep_all = True
        requested_keep = None
    else:
        keep_all = False
        requested_keep = int(args.keep)

        if requested_keep < 0:
            raise ValueError("--keep cannot be negative.")

    # Load checkpoint.
    checkpoint = torch.load(
        source,
        map_location="cpu",
        weights_only=False
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("Expected checkpoint dictionary.")

    # --------------------------------------------------
    # Replay buffer
    # --------------------------------------------------

    if "replay_buffer" not in checkpoint:
        raise KeyError("Missing replay_buffer entry.")

    rb = checkpoint["replay_buffer"]

    if not isinstance(rb, dict):
        raise TypeError("Replay-buffer state must be a dictionary.")

    size_key = find_key(
        rb,
        ["size", "_size", "current_size"]
    )

    ptr_key = find_key(
        rb,
        ["ptr", "_ptr", "position", "write_index"]
    )

    capacity_key = find_key(
        rb,
        ["max_size", "capacity", "_max_size"]
    )

    if size_key is None or ptr_key is None:
        raise KeyError(
            f"Could not identify replay-buffer metadata: {list(rb.keys())}"
        )

    original_size = rb[size_key]
    original_ptr = rb[ptr_key]

    size = scalar_value(original_size)
    ptr = scalar_value(original_ptr)

    # Collect arrays.
    arrays = {}

    for key, value in rb.items():

        arr = to_numpy(value)

        if arr is not None and arr.ndim >= 1:
            arrays[key] = (value, arr)

    # Determine original capacity.
    if capacity_key is not None:

        original_capacity = rb[capacity_key]
        old_capacity = scalar_value(original_capacity)

    else:

        likely = [
            arr.shape[0]
            for key, (_, arr) in arrays.items()
            if key not in (size_key, ptr_key)
            and arr.shape[0] >= max(size, 1)
        ]

        if not likely:
            raise ValueError(
                "Could not infer original buffer capacity."
            )

        old_capacity = max(likely)

    if size < 0 or size > old_capacity:
        raise ValueError("Invalid replay-buffer size.")

    if ptr < 0 or ptr >= old_capacity:
        raise ValueError("Invalid replay-buffer pointer.")

    # Identify transition arrays.
    transition_fields = {
        key: pair
        for key, pair in arrays.items()
        if key not in (size_key, ptr_key, capacity_key)
        and pair[1].shape[0] == old_capacity
    }

    if not transition_fields:
        raise ValueError("No transition arrays identified.")

    # Validate conventional ring-buffer chronology.
    if size < old_capacity and ptr != size:
        raise ValueError(
            "Unexpected pointer for partially filled buffer. "
            "Check your replay-buffer implementation."
        )

    # Determine number of transitions to keep.
    if keep_all:
        keep = size
    else:
        keep = min(requested_keep, size)

    if keep > args.new_capacity:
        raise ValueError(
            "Number of transitions to keep exceeds new capacity."
        )

    # Get newest transitions in chronological order.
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

    # Resize transition arrays.
    for key, (original, arr) in transition_fields.items():

        expanded = np.zeros(
            (args.new_capacity,) + arr.shape[1:],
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

    # Update metadata.
    rb[size_key] = preserve_scalar_type(original_size, keep)

    rb[ptr_key] = preserve_scalar_type(
        original_ptr,
        keep % args.new_capacity
    )

    if capacity_key is not None:

        rb[capacity_key] = preserve_scalar_type(
            rb[capacity_key],
            args.new_capacity
        )

    # --------------------------------------------------
    # Reset critic if requested.
    # --------------------------------------------------

    if args.reset_critic:
        reset_critic(checkpoint)

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    output.parent.mkdir(parents=True, exist_ok=True)

    torch.save(checkpoint, output)

    print("\n========== CHECKPOINT PREPARED ==========")

    print(f"Input checkpoint  : {source}")
    print(f"Output checkpoint : {output}")

    print(f"Old capacity      : {old_capacity}")
    print(f"New capacity      : {args.new_capacity}")

    print(f"Old transitions   : {size}")
    print(f"Transitions kept  : {keep}")

    print(f"New buffer size   : {keep}")
    print(f"New buffer pointer: {keep % args.new_capacity}")

    print(
        f"Critic reset      : {'YES' if args.reset_critic else 'NO'}"
    )

    print("Actor preserved   : YES")

    print("=========================================\n")


if __name__ == "__main__":
    main()

