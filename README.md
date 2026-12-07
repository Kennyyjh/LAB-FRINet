# LAB-FRINet

Official PyTorch implementation of **LAB-FRINet**.

## Install

```bash
pip install -r requirements.txt
```

Python 3.7+ and a CUDA GPU are required.

## Dataset

```text
datasets/LOLv1/our485/{low,high}
datasets/LOLv2/Real_captured/Train/{Low,Normal}
datasets/LOLv2/Synthetic/Train/{Low,Normal}
```

Paths are set in `data/options.py`.

## Train

```bash
python train.py
```

LOL-v2-Real:

```bash
python train.py --lol_v1 False --lolv2_real True
```

Your own paired folder holding `train/{low,high}`:

```bash
python train.py --lol True --data_lol_root ./datasets/LOL
```

Paper setting: `--nEpochs 400 --batchSize 4 --cropSize 256 --lr 2e-4`. Keep `--nEpochs` larger than `--warmup_epochs` (default 3).

Checkpoints are saved to `./weights/train/epoch_<n>.pth`, logs to `./results/training/`.