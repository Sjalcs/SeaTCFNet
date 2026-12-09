"""Install into a private embeddable Python; never use the system environment."""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
runtime = root / ".runtime"
python = runtime / "python.exe"

def run(*arguments):
    subprocess.run([str(python), *arguments], check=True, cwd=root)

print("PROGRESS:30:Preparing private package installer", flush=True)
if not (runtime / "Scripts" / "pip.exe").exists():
    run(str(runtime / "get-pip.py"), "--disable-pip-version-check")
print("PROGRESS:40:Installing CPU inference packages", flush=True)
run("-m", "pip", "install", "--disable-pip-version-check", "torch==2.7.1", "torchvision==0.22.1",
    "--index-url", "https://download.pytorch.org/whl/cpu")
print("PROGRESS:80:Installing image processing packages", flush=True)
run("-m", "pip", "install", "--disable-pip-version-check", "-r", str(root / "requirements.txt"))
print("PROGRESS:95:Checking application dependencies", flush=True)
run("-c", "import torch,torchvision,numpy,PIL,skimage; assert torch.ones(1).item()==1")
(runtime / "ready.flag").write_text("1", encoding="ascii")
print("PROGRESS:100:Installation complete", flush=True)
