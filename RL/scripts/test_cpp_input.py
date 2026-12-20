
import torch
import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model_structure import Actor

# Load trained actor
checkpoint = torch.load(
    ROOT / "td3_checkpoint.pt",
    map_location="cpu",
    weights_only=False
)

actor = Actor(21, 2, 128)
actor.load_state_dict(checkpoint["actor"])
actor.eval()

# Generate 100 observations
rng = np.random.default_rng(42)

states = rng.uniform(
    -1.0, 1.0, (100, 21)
).astype(np.float32)

# Run inference
with torch.no_grad():
    outputs = actor(torch.from_numpy(states)).numpy()

# Save test data
np.savetxt(ROOT / "test_states.txt", states)
np.savetxt(ROOT / "expected_actions.txt", outputs)

print("Saved 100 test observations.")
print("Expected output shape:", outputs.shape)
print("First expected action:", outputs[0])

