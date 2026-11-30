## Setup

Requires Python 3 (developed on 3.15). Run all commands from the repo root.

PyTorch is installed separately because the right build depends on your machine. Everything else is shared in `requirements.txt`.

### Windows

```powershell
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\Activate.ps1

# 2. Install PyTorch
#    With an NVIDIA GPU (CUDA build):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
#    Without an NVIDIA GPU (CPU only):
pip install torch torchvision

# 3. Install the shared requirements
pip install -r requirements.txt
```

The CUDA build needs an up-to-date NVIDIA driver. If `cu132` doesn't work for your GPU, get the right command from the selector at https://pytorch.org/get-started/locally/.

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `venv\Scripts\activate.bat` from Command Prompt.

### Mac

```bash
# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install PyTorch (includes Apple GPU / MPS support on Apple Silicon)
pip install torch torchvision

# 3. Install the shared requirements
pip install -r requirements.txt
```

### Check it worked

```
python scripts/check_device.py
```

On Windows with an NVIDIA GPU this should print `cuda available: True`.
