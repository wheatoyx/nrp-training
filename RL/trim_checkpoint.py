
#!/usr/bin/env python3

"""
Prepare a TD3 checkpoint for the next curriculum level.

Options:
    --keep 0       Clear replay buffer
    --keep 500     Keep newest 500 transitions
    --keep 1000    Keep newest 1000 transitions
    --keep all     Keep all existing transitions

    --new-capacity 50000
    --reset-critic
    --reset-actor-optimizer
    --reset-critic-optimizer

Uses the exact network names from train.py.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import model_structure
import rl_utils as cfg


NET_KEYS = (
    'actor',
    'critic1',
    'critic2',
    'target_actor',
    'target_critic1',
    'target_critic2'
)

CRITIC_KEYS = (
    'critic1',
    'critic2',
    'target_critic1',
    'target_critic2'
)


def scalar(value):
    if isinstance(value, torch.Tensor):
        return int(value.item())
    return int(value)


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()

    if isinstance(value, np.ndarray):
        return value

    return None


def replace_metadata(original, value):
    if isinstance(original, torch.Tensor):
        return torch.tensor(value, dtype=original.dtype)
    return value


def prepare_buffer(rb, keep, new_capacity):

    if not isinstance(rb, dict):
        raise TypeError("Invalid replay buffer state.")

    size_key = next(
        (k for k in ('size', '_size', 'current_size') if k in rb),
        None
    )

    ptr_key = next(
        (k for k in ('ptr', '_ptr', 'position', 'write_index') if k in rb),
        None
    )

    capacity_key = next(
        (k for k in ('max_size', 'capacity', '_max_size') if k in rb),
        None
    )

    if size_key is None or ptr_key is None:
        raise KeyError(
            f"Cannot identify buffer metadata. Keys: {list(rb.keys())}"
        )

    if capacity_key is None:
        raise KeyError(
            "Cannot identify replay-buffer capacity metadata."
        )

    size = scalar(rb[size_key])
    ptr = scalar(rb[ptr_key])
    old_capacity = scalar(rb[capacity_key])

    if not (0 <= size <= old_capacity):
        raise ValueError("Invalid replay-buffer size.")

    if not (0 <= ptr < old_capacity):
        raise ValueError("Invalid replay-buffer pointer.")

    if size < old_capacity and ptr != size:
        raise ValueError(
            "Unexpected pointer for partially filled buffer. "
            "Check ReplayBuffer implementation."
        )

    keep_count = size if keep == 'all' else min(int(keep), size)

    if keep_count < 0:
        raise ValueError("Keep count cannot be negative.")

    if keep_count > new_capacity:
        raise ValueError("Cannot keep more transitions than capacity.")

    arrays = {}

    for key, value in rb.items():
        arr = to_numpy(value)

        if arr is not None and arr.ndim >= 1:
            if arr.shape[0] == old_capacity:
                arrays[key] = (value, arr)

    if not arrays:
        raise ValueError("No replay-buffer transition arrays found.")

    if size == old_capacity:
        indices = (
            np.arange(ptr - keep_count, ptr) % old_capacity
        ).astype(np.int64)
    else:
        indices = np.arange(
            size - keep_count,
            size,
            dtype=np.int64
        )

    for key, (original, arr) in arrays.items():

        expanded = np.zeros(
            (new_capacity,) + arr.shape[1:],
            dtype=arr.dtype
        )

        expanded[:keep_count] = arr[indices].copy()

        if isinstance(original, torch.Tensor):
            rb[key] = torch.as_tensor(
                expanded,
                dtype=original.dtype
            )
        else:
            rb[key] = expanded

    rb[size_key] = replace_metadata(rb[size_key], keep_count)
    rb[ptr_key] = replace_metadata(
        rb[ptr_key], keep_count % new_capacity
    )
    rb[capacity_key] = replace_metadata(
        rb[capacity_key], new_capacity
    )

    return size, keep_count, old_capacity


def reset_critics(checkpoint):

    print("\nInitialising fresh critic networks...")

    fresh_agent = model_structure.TD3(
        cfg.STATE_DIM,
        128,
        device='cpu'
    )

    for key in CRITIC_KEYS:
        checkpoint[key] = getattr(fresh_agent, key).state_dict()

    # Reset critic optimizer as well
    checkpoint['critic_optimizer'] = (
        fresh_agent.critic_optimizer.state_dict()
    )

    checkpoint['total_it'] = 0

    print("Critics reset.")
    print("Critic optimizer reset.")
    print("total_it reset.")
    print("Actor and actor optimizer preserved.")


def reset_actor_optimizer(checkpoint):

    fresh_agent = model_structure.TD3(
        cfg.STATE_DIM,
        128,
        device='cpu'
    )

    checkpoint['actor_optimizer'] = (
        fresh_agent.actor_optimizer.state_dict()
    )

    print("Actor optimizer reset. Actor weights preserved.")


def reset_critic_optimizer(checkpoint):

    fresh_agent = model_structure.TD3(
        cfg.STATE_DIM,
        128,
        device='cpu'
    )

    checkpoint['critic_optimizer'] = (
        fresh_agent.critic_optimizer.state_dict()
    )

    print("Critic optimizer reset. Critic weights preserved.")


def main():

    parser = argparse.ArgumentParser(
        description="Prepare TD3 checkpoint for a new training level."
    )

    parser.add_argument('checkpoint', type=Path)

    parser.add_argument('--output', type=Path, default=None)

    parser.add_argument(
        '--keep',
        type=str,
        default='0',
        help="Newest replay transitions to keep, or 'all'."
    )

    parser.add_argument(
        '--new-capacity',
        type=int,
        default=50000
    )

    parser.add_argument(
        '--reset-critic',
        action='store_true'
    )

    parser.add_argument(
        '--reset-actor-optimizer',
        action='store_true'
    )

    parser.add_argument(
        '--reset-critic-optimizer',
        action='store_true'
    )

    args = parser.parse_args()

    source = args.checkpoint

    output = args.output or source.with_name(
        source.stem + '_level1' + source.suffix
    )

    if not source.is_file():
        raise FileNotFoundError(source)

    if output.resolve() == source.resolve():
        raise ValueError("Output must differ from input checkpoint.")

    if args.new_capacity <= 0:
        raise ValueError("Capacity must be positive.")

    if args.keep.lower() != 'all':
        try:
            if int(args.keep) < 0:
                raise ValueError
        except ValueError:
            raise ValueError(
                "--keep must be a non-negative integer or 'all'."
            )

    checkpoint = torch.load(
        source,
        map_location='cpu',
        weights_only=False
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("Expected checkpoint dictionary.")

    for key in NET_KEYS:
        if key not in checkpoint:
            raise KeyError(f"Missing checkpoint network: {key}")

    if 'replay_buffer' not in checkpoint:
        raise KeyError("Missing replay_buffer.")

    old_size, kept, old_capacity = prepare_buffer(
        checkpoint['replay_buffer'],
        args.keep.lower() if args.keep.lower() == 'all'
        else int(args.keep),
        args.new_capacity
    )

    # Reset networks only if explicitly requested
    if args.reset_critic:
        reset_critics(checkpoint)

    # Reset optimizers independently
    if args.reset_actor_optimizer:
        reset_actor_optimizer(checkpoint)

    if args.reset_critic_optimizer and not args.reset_critic:
        reset_critic_optimizer(checkpoint)

    checkpoint.setdefault('total_steps', 0)

    output.parent.mkdir(parents=True, exist_ok=True)

    torch.save(checkpoint, output)

    print("\n========== CHECKPOINT PREPARED ==========")
    print(f"Input checkpoint : {source}")
    print(f"Output checkpoint: {output}")
    print(f"Old capacity     : {old_capacity}")
    print(f"New capacity     : {args.new_capacity}")
    print(f"Old buffer size  : {old_size}")
    print(f"Transitions kept : {kept}")
    print(f"New buffer size  : {kept}")
    print(f"Critic reset     : {args.reset_critic}")
    print(f"Actor opt reset  : {args.reset_actor_optimizer}")
    print(f"Critic opt reset : {args.reset_critic_optimizer or args.reset_critic}")
    print(f"Total steps      : {checkpoint['total_steps']}")
    print(f"Total_it         : {checkpoint.get('total_it')}")
    print("=========================================\n")


if __name__ == '__main__':
    main()

