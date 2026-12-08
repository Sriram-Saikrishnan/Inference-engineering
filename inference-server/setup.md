# setup.md - verified 2026-12-08
box:        gpubox (Jarvis Labs L4, region IN2) - IP changes on every resume
gpu:        NVIDIA L4 - capability 8.9 - 23034MiB
driver:     580.126.20
torch:      2.14.1 - torch.version.cuda 13.0
laptop env: .venv, requirements.txt pinned (torch 2.15.0+cpu)
forwarding: ssh -L 8000:localhost:8000 gpubox - verified
