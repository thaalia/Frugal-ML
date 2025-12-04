# Frugal ML Thesis – Experiments

This repository contains early experiments for my master thesis on frugal machine learning.

## Setup

Create and activate virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```

Install the base requirements:
```bash
pip install -r requirements.txt
```

Install CPU-only PyTorch (recommended unless using CUDA):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```