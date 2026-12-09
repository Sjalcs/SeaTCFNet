# SeaTCFNet

This repository contains only model and inference application code:

- `SeaTCFNet_Model/`: SeaTCFNet and its inherited MNHU backbone implementation.
- `Studio/`: the local inference website and Windows launcher.

No training scripts, datasets, pretrained weights, logs, paper files, or private runtime are included. The Studio starts with no configured checkpoints; each user supplies their own compatible model code and trained weights through its Environment page.

See the README files in each directory for usage. The Studio's first launch needs internet access only if a compatible Python environment is not already installed.
