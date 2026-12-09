# SeaTCFNet Model Code

This directory contains the SeaTCFNet inference architecture and the MNHU backbone implementation it inherits from. It does not contain training scripts, datasets, pretrained checkpoints, or experiment outputs.

## Requirements

- Python 3.10 or later
- PyTorch 2.x

## Quick Check

Run from this directory:

```python
import torch
from model import SeaTCFNet

model = SeaTCFNet().eval()
with torch.inference_mode():
    output = model(torch.randn(1, 1, 256, 256))
print(output.shape)
```

Expected output: `torch.Size([1, 1, 256, 256])`.
