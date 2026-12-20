from pathlib import Path
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

checkpoint_path = ROOT / "td3_checkpoint.pt"
output_path = ROOT / "actor_weights.h"

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

actor = checkpoint["actor"]

with open(output_path, "w") as f:
    f.write("#pragma once\n\n")

    for name, tensor in actor.items():
        array = tensor.detach().cpu().numpy().astype(np.float32)

        variable = name.replace(".", "_")

        f.write(
            f"const float {variable}[{array.size}] = {{\n"
        )

        values = array.flatten()

        for i, value in enumerate(values):
            f.write(f"{float(value):.9g}f")
            if i < len(values) - 1:
                f.write(", ")
            if (i + 1) % 6 == 0:
                f.write("\n")

        f.write("\n};\n\n")

print(f"Exported weights to {output_path}")

