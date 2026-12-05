"""A3 and A4: the full runs of the four models, each through the whole evaluation protocol.

    a3_dae          the tuning winner (best validation k-NN among the trials with noise), trained for longer
    a3_plain_ae     the same model with NOISE_STD = 0: shows what the noise adds
    a3_random_init  the encoder with its random starting weights, frozen: what the architecture gives for free
    a3_supervised   the same encoder trained with labels from scratch: the reference for label efficiency

This script writes the four config files to configs/ and starts train.py for every
experiment. An experiment that already has its numbers in results/ is skipped.

Run it from the midterm folder, after run_tuning.py:  python run_final.py
"""
import glob
import json
import os
import subprocess
import sys

FULL_EPOCHS = 100
FRACTIONS = [0.01, 0.1, 1.0]


def best_trial():
    """The tuning trial with the best validation k-NN accuracy. Trials without noise are the baseline, not candidates."""
    trials = [json.load(open(path)) for path in glob.glob("results/a2_*.json")]
    trials = [trial for trial in trials if trial["config"]["NOISE_STD"] > 0]
    return max(trials, key=lambda trial: trial["knn tiny 1.0"]["knn_val_accuracy"])["config"]


def write_config(name, comment, values):
    with open(f"configs/{name}.py", "w") as f:
        f.write(f"# {comment}\n")
        for key, value in values.items():
            f.write(f"{key} = {value}\n")


def run(name, mode, dataset="tiny", fraction=1.0):
    path = f"results/{name}.json"
    if os.path.exists(path):
        with open(path) as f:
            if f"{mode} {dataset} {fraction}" in json.load(f):
                print(f"skip {name} {mode} {dataset} {fraction}, it has results already")
                return
    subprocess.run(
        [sys.executable, "train.py", "--config", f"configs/{name}.py", "--mode", mode,
         "--dataset", dataset, "--label-fraction", str(fraction)],
        check=True,
    )


if __name__ == "__main__":
    best = best_trial()
    model = {"LATENT_DIM": best["LATENT_DIM"], "LEARNING_RATE": best["LEARNING_RATE"], "NUM_EPOCHS": FULL_EPOCHS}
    write_config("a3_dae", "A3: the tuning winner, full training", {"NOISE_STD": best["NOISE_STD"], **model})
    write_config("a3_plain_ae", "A3 baseline: the same autoencoder without noise", {"NOISE_STD": 0.0, **model})
    # The two baselines below only need the encoder to be the same size.
    write_config("a3_random_init", "A3 baseline: untrained encoder, frozen", {"LATENT_DIM": best["LATENT_DIM"]})
    write_config("a3_supervised", "A3 baseline: encoder trained with labels", {"LATENT_DIM": best["LATENT_DIM"]})

    # The two autoencoders: pretrain without labels, then the whole protocol.
    for name in ("a3_dae", "a3_plain_ae"):
        run(name, "pretrain")
        for mode in ("knn", "robustness", "linear_probe"):
            run(name, mode)
        for fraction in FRACTIONS:
            run(name, "finetune", fraction=fraction)
        for mode in ("knn", "linear_probe", "finetune"):
            run(name, mode, dataset="cifar100")

    # Random init: frozen, so k-NN and the linear probe only.
    # Fine-tuning it would be the same as the supervised baseline.
    if not os.path.exists("encoders/a3_random_init.pt"):
        run("a3_random_init", "random_init")
    for dataset in ("tiny", "cifar100"):
        for mode in ("knn", "linear_probe"):
            run("a3_random_init", mode, dataset=dataset)
    run("a3_random_init", "robustness")

    # Supervised from scratch, on the same label subsets as the fine-tuning runs.
    # The run with all the labels is the one that saves its encoder.
    for fraction in FRACTIONS:
        run("a3_supervised", "pretrain_supervise_encoder", fraction=fraction)
    for mode in ("knn", "robustness", "linear_probe"):
        run("a3_supervised", mode)
    for mode in ("knn", "linear_probe", "finetune"):
        run("a3_supervised", mode, dataset="cifar100")
