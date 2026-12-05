"""A2: tune the denoising autoencoder with a grid search.

We try every combination of three hyperparameters. For each one this script
writes a config file to configs/ and starts train.py with it: pretrain, then knn.
The winner is the trial with the best k-NN accuracy on the validation split.

This is the proxy setting: every trial trains for PROXY_EPOCHS only, so the whole
grid fits in a few hours. The winner is trained again for longer (configs/a3_dae.py).

Run it from the midterm folder:  python run_tuning.py
A trial that already has its results is skipped, so the script can be stopped and started again.
"""
import itertools
import json
import os
import subprocess
import sys

# Each grid is (noise stds, latent dims, learning rates). Noise 0.0 is the plain autoencoder.
GRIDS = [
    # round 1: the first search
    ([0.0, 0.15, 0.3, 0.5, 0.7], [128, 256, 512], [0.001, 0.0003]),
    # round 2: the best of round 1 was the smallest latent dim and the largest
    # learning rate, the edge of the grid. So we go further in both directions.
    ([0.0, 0.3], [32, 64, 128], [0.001, 0.003]),
]
PROXY_EPOCHS = 30


def is_done(name):
    path = f"results/{name}.json"
    if not os.path.exists(path):
        return False
    with open(path) as f:
        return "knn tiny 1.0" in json.load(f)


if __name__ == "__main__":
    os.makedirs("configs", exist_ok=True)
    trials = []
    for grid in GRIDS:
        trials += itertools.product(*grid)
    for noise_std, latent_dim, learning_rate in trials:
        name = f"a2_noise{noise_std}_latent{latent_dim}_lr{learning_rate}"
        path = f"configs/{name}.py"
        with open(path, "w") as f:
            f.write("# A2 tuning trial, written by run_tuning.py\n")
            f.write(f"NOISE_STD = {noise_std}\n")
            f.write(f"LATENT_DIM = {latent_dim}\n")
            f.write(f"LEARNING_RATE = {learning_rate}\n")
            f.write(f"NUM_EPOCHS = {PROXY_EPOCHS}\n")

        if is_done(name):
            print(f"skip {name}, it has results already")
            continue
        subprocess.run([sys.executable, "train.py", "--config", path, "--mode", "pretrain", "knn"], check=True)
