# These are the defaults. A run can replace some of them with its own file from configs/:
#   python train.py --config configs/a3_dae.py --mode pretrain knn
# Every NAME = value in that file wins over the value here (see utils.load_config).

# Training hyperparameters
LEARNING_RATE = 0.001
BATCH_SIZE = 256
NUM_EPOCHS = 100  # pretraining. "pretrain" and "pretrain_simclr" always train this many epochs.
LATENT_DIM = 128  # length of h. Every encoder-based model must use the same value.

# Dataset. Set by --dataset, not here:
#   "tiny"     : Tiny-ImageNet, 200 classes, 64x64 RGB. Pretraining and the main evaluation.
#   "cifar100" : CIFAR-100, 100 classes, resized to 64x64. The transfer dataset, for evaluation only.
# Both give train / val (50 per class held out of train) / test. See datamodule.py.
DATASET = "tiny"
NUM_CLASSES = 200
# Share of the labeled training images that a classifier may use. Set by --label-fraction (1, 0.1 or 0.01).
LABEL_FRACTION = 1.0
DATA_DIR = "dataset/"
# The images sit in RAM as one tensor, so loading is fast without workers.
# (On Windows every worker would get its own copy of that tensor.)
NUM_WORKERS = 0

# Compute related
ACCELERATOR = "auto"  # GPU if there is one
DEVICES = 1
PRECISION = "16-mixed"  # same as 16 (the old name); falls back to bf16 on CPU

# Models (see model.py), picked per experiment in train.py:
#   "pretrain"                    : AutoEncoder - denoising reconstruction, saves the encoder
#   "pretrain_supervise_encoder"  : SupervisedEncoder - small encoder + head from scratch, saves the encoder
#   "pretrain_simclr"             : SimCLR - contrastive loss on two views, saves the encoder (not the projector)
#   "random_init"                 : no training - saves an encoder with its random starting weights
#   "knn"                         : no training - k-NN accuracy of the saved encoder
#   "robustness"                  : no training - k-NN accuracy of the saved encoder on corrupted test images
#   "linear_probe"                : EncoderClassifier - that encoder FROZEN + a new head
#   "finetune"                    : EncoderClassifier - that encoder + a new head, all weights
#   "end_to_end"                  : NN - ResNet-18 from scratch
# The two self-supervised modes train for exactly NUM_EPOCHS, so tuning trials are comparable.
# The modes that train with labels stop early when val_loss stops improving.
SELF_SUPERVISED_MODES = ("pretrain", "pretrain_simclr")
# These write the encoder file that knn, robustness, linear_probe and finetune load.
# SimCLR writes the encoder only. The projection head stays out of that file.
SAVE_ENCODER_MODES = ("pretrain", "pretrain_supervise_encoder", "pretrain_simclr", "random_init")
# Default when train.py is started with no --mode.
MODES = ["pretrain", "knn", "linear_probe"]

# Every run has a name: the name of its config file. It decides where things are saved:
#   encoders/<RUN_NAME>.pt   the encoder
#   results/<RUN_NAME>.json  every number the run produced
#   tb_logs/<RUN_NAME>/      TensorBoard curves
RUN_NAME = "default"
ENCODER_PATH = "encoders/default.pt"

# Denoising autoencoder (model.AutoEncoder).
# Std of the gaussian noise added to the input in training. The images are normalized,
# so 0.5 is half of one pixel std. 0 = no noise = a plain autoencoder (our baseline).
NOISE_STD = 0.5

# k-NN evaluation (knn.py): the K most similar training images vote on the label.
KNN_K = 20

# Robustness test: k-NN accuracy when the test images are corrupted. Level 0 is the clean image.
ROBUSTNESS_NOISE_STDS = (0, 0.25, 0.5, 1.0)  # gaussian noise, the corruption the DAE trained on
ROBUSTNESS_MASK_SIZES = (0, 16, 32, 48)  # side of a hidden square, a corruption no model trained on

# SimCLR (model.SimCLR, losses in losses.py). The encoder is still LATENT_DIM wide.
# The projector is thrown away after pretraining. The other batch rows are negatives.
# CONTRASTIVE_LOSS: "nt_xent" or "triplet".
TEMPERATURE = 0.07  # NT-Xent
TRIPLET_MARGIN = 0.2  # triplet loss
PROJECTOR_DIM = 128  # g(h) width; its hidden layer is 4 times this, as in the tutorial
SIMCLR_BATCH_SIZE = 256
CONTRASTIVE_LOSS = "nt_xent"

# Modes that train with labels: pretrain_supervise_encoder, linear_probe, finetune, end_to_end
CLASSIFIER_NUM_EPOCHS = 100  # an upper limit. EarlyStopping usually stops before it.
EARLY_STOPPING_PATIENCE = 5  # epochs without a better val_loss before we stop
FINETUNE_LEARNING_RATE = 0.0001  # smaller lr, so we don't destroy the pretrained features
