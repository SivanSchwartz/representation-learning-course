# Midterm: self-supervised encoders on Tiny-ImageNet

Part A: a denoising autoencoder (DAE), tuned by k-NN accuracy and compared with three baselines.
The code starts as a copy of `lec4` and keeps its layout: `config.py`, `train.py`, `model.py`,
`datamodule.py`, `callbacks.py`.

## Setup

```bash
cd midterm
pip install -r requirements.txt
```

The first run downloads Tiny-ImageNet (Hugging Face, about 160 MB) and CIFAR-100 (torchvision),
and saves both as tensors in `dataset/`. That takes a few minutes, once.
The images are kept in RAM (about 1.5 GB). A GPU is used if there is one.

## One run

Every run is started by `train.py` with a config file from `configs/`. The file holds only the
values that this run changes; everything else comes from `config.py`. The file name is the run name.

```bash
python train.py --config configs/a3_dae.py --mode pretrain knn
python train.py --config configs/a3_dae.py --mode linear_probe
python train.py --config configs/a3_dae.py --mode finetune --label-fraction 0.1
python train.py --config configs/a3_dae.py --mode knn linear_probe --dataset cifar100
```

| `--mode` | what it does |
|---|---|
| `pretrain` | trains the autoencoder without labels, saves the encoder. `NOISE_STD = 0` is the plain autoencoder. |
| `pretrain_supervise_encoder` | trains the same encoder with labels, from scratch, saves the encoder |
| `random_init` | saves an untrained encoder |
| `knn` | k-NN accuracy of the saved encoder (k = 20, cosine similarity, weighted vote). No training. |
| `linear_probe` | frozen encoder + a new linear layer |
| `finetune` | encoder + a new linear layer, all weights |
| `robustness` | k-NN accuracy on corrupted test images (gaussian noise, hidden square). No training. |

`--dataset tiny` (default) is Tiny-ImageNet. `--dataset cifar100` is the transfer dataset, resized to 64x64.
`--label-fraction 1`, `0.1` or `0.01` is the share of labeled training images a classifier may use.
The subsets are class-balanced and the same for every model.

Splits: 50 training images per class are held out as validation, and all tuning uses them.
The official labeled split (Tiny-ImageNet `valid`, CIFAR-100 `test`) is the test set.
Every run uses seed 42.

## Reproduce Part A

```bash
python run_tuning.py   # A2: grid search, 30 trials, selects by validation k-NN accuracy
python run_final.py    # A3 + A4: full runs of the four models, whole protocol, robustness test
python make_figures.py # figures/*.png and results/part_a_results_summary.json
```

`run_tuning.py` and `run_final.py` only write config files and call `train.py`. They skip
experiments that already have results, so they can be stopped and started again.

## Where things are saved

| path | content |
|---|---|
| `configs/<run>.py` | the config file of each run |
| `results/<run>.json` | every number the run produced, with its hyperparameters |
| `results/part_a_results_summary.json` | all results in one file |
| `figures/` | the figures of the report |
| `tb_logs/<run>/` | TensorBoard curves (not committed, see the link below) |
| `encoders/<run>.pt` | the trained encoders (not committed) |
| `dataset/` | the data (not committed) |

## TensorBoard logs

The logs of all runs are too big for the repository (about 500 MB), so they are shared as one file:
[tb_logs on Google Drive](https://drive.google.com/file/d/1fje3I7Dys6z2OmxAWEHoMbfApOBTfGKA/view?usp=drive_link)

Download it, unpack it inside `midterm/` so the folder is `midterm/tb_logs/`, and run:

```bash
tensorboard --logdir tb_logs
```
