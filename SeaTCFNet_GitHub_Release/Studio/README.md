# SeaTCFNet Studio

Local web interface for infrared small-target inference. No pretrained weights, datasets, training code, or personal experiment files are included.

## Start

On Windows, run `Start_SeaTCFNet_Studio.cmd`. The launcher checks for a compatible Python environment first. If none is available, it installs a private Python runtime and CPU inference dependencies beside the application, then opens the local website in a browser. The first installation requires an internet connection.

After the page opens, use **Environment** to register a training-framework folder containing `model/__init__.py`, select a model checkpoint trained in that framework, and set its normalization mean and standard deviation. Built-in architectures are also available. The package intentionally starts with all checkpoint paths empty.

Uploaded checkpoints are stored under `models/` locally; this directory is excluded from Git. Inference is served on loopback only (`127.0.0.1`).
