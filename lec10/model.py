import copy
import math

import torch
import torch.nn.functional as F
from torch import nn, optim
import pytorch_lightning as pl
import torchmetrics
import torchvision

from losses import byol_loss, dino_loss, nt_xent_loss, triplet_loss


class NN(pl.LightningModule):
    """Supervised ResNet-18. Encoder and classification head are trained together.

    This is the previous model: pretrain on MNIST, or train from scratch on
    Fashion-MNIST. Cross-entropy on the labels. Nothing is loaded or frozen.
    """

    def __init__(self, learning_rate, num_classes):
        super().__init__()
        self.save_hyperparameters()  # shows lr in TensorBoard's HPARAMS tab
        self.lr = learning_rate

        # Encoder f_theta: a standard ResNet-18, random init (no downloaded weights).
        self.encoder = torchvision.models.resnet18(weights=None)
        # The stock layer expects 3 RGB channels.
        self.encoder.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)  # [B, 1, 28, 28] -> [B, 64, 14, 14]
        num_features = self.encoder.fc.in_features  # 512
        # Remaining ResNet-18 blocks: [B, 64, 14, 14] -> [B, 512].
        # Identity drops ResNet's own 1000-way layer, so the encoder output is z.
        self.encoder.fc = nn.Identity()

        self.head = nn.Linear(num_features, num_classes)  # h_phi: [B, 512] -> [B, num_classes]

        self.loss_fn = nn.CrossEntropyLoss()
        self.accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.f1_score = torchmetrics.F1Score(task="multiclass", num_classes=num_classes)

    def forward(self, x):
        z = self.encoder(x)  # [B, 1, 28, 28] -> [B, 512]
        return self.head(z)  # [B, 512] -> [B, num_classes]

    def training_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        accuracy = self.accuracy(scores, y)
        f1_score = self.f1_score(scores, y)
        self.log_dict(
            {
                "train_loss": loss,
                "train_accuracy": accuracy,
                "train_f1_score": f1_score,
            },
            on_step=True,   # curve that updates during training (x-axis = step)
            on_epoch=True,  # one value per epoch
            prog_bar=True,
        )
        x, y = batch
        if batch_idx % 100 == 0:
            x = x[:8]
            grid = torchvision.utils.make_grid(x.view(-1, 1, 28, 28))
            self.logger.experiment.add_image("train_images", grid, self.global_step)

        return {"loss": loss, "scores": scores, "y": y}

    def validation_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        accuracy = self.accuracy(scores, y)
        self.log_dict(
            {"val_loss": loss, "val_accuracy": accuracy},
            on_step=False, on_epoch=True, prog_bar=True,
        )
        return loss

    def test_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        accuracy = self.accuracy(scores, y)
        self.log_dict(
            {"test_loss": loss, "test_accuracy": accuracy},
            on_step=False, on_epoch=True,
        )
        return loss

    def _common_step(self, batch, batch_idx):
        x, y = batch  # x: [B, 1, 28, 28] - a CNN keeps the image shape (no flattening)
        outputs = self.forward(x)
        loss = self.loss_fn(outputs, y)
        return loss, outputs, y

    def predict_step(self, batch, batch_idx):
        x, y = batch
        scores = self.forward(x)
        preds = torch.argmax(scores, dim=1)
        return preds

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)


class AutoEncoder(pl.LightningModule):
    """Convolutional autoencoder. Encoder and decoder are defined in this class.

    Two stride-2 convolutions halve a 28x28 image twice (28 -> 14 -> 7). A 3x3
    kernel with padding 1 does that exactly, so no separate pooling layer is needed.
    Channels go 1 -> 32 -> 64: each time the map shrinks, it gets wider, which is
    the usual way to keep some capacity. A linear layer then compresses 64*7*7
    numbers into a short vector z. That vector is the bottleneck, and it is also
    what a later linear classifier can read.

    The decoder is the mirror image. A linear layer expands z back to 64x7x7, and
    two transposed convolutions invert the two stride-2 convolutions (7 -> 14 -> 28).
    output_padding=1 is what makes those sizes land on 14 and 28 rather than 13 and 27.
    The last layer has no activation. The input is normalized (mean 0.1307, std 0.3081),
    so its pixels run from about -0.42 to 2.82. A Sigmoid, (0, 1), could never match them.
    The loss is mean squared error between the input and that reconstruction.
    """

    def __init__(self, learning_rate, latent_dim):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # [B, 1, 28, 28] -> [B, 32, 14, 14]
            nn.ReLU(),  # [B, 32, 14, 14] -> [B, 32, 14, 14]
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # [B, 32, 14, 14] -> [B, 64, 7, 7]
            nn.ReLU(),  # [B, 64, 7, 7] -> [B, 64, 7, 7]
            nn.Flatten(),  # [B, 64, 7, 7] -> [B, 3136]
            nn.Linear(64 * 7 * 7, latent_dim),  # [B, 3136] -> [B, latent_dim]
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * 7 * 7),  # [B, latent_dim] -> [B, 3136]
            nn.ReLU(),  # [B, 3136] -> [B, 3136]
            nn.Unflatten(1, (64, 7, 7)),  # [B, 3136] -> [B, 64, 7, 7]
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # [B, 64, 7, 7] -> [B, 32, 14, 14]
            nn.ReLU(),  # [B, 32, 14, 14] -> [B, 32, 14, 14]
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),  # [B, 32, 14, 14] -> [B, 1, 28, 28], same scale as the normalized input
        )
        self.loss_fn = nn.MSELoss()

    def forward(self, x):
        z = self.encoder(x)     # [B, 1, 28, 28] -> [B, latent_dim]
        return self.decoder(z)  # [B, latent_dim] -> [B, 1, 28, 28]

    def training_step(self, batch, batch_idx):
        loss, recon, x = self._common_step(batch)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        if batch_idx == 0:
            self._log_reconstructions(x, recon, "train_reconstructions")
        return loss

    def validation_step(self, batch, batch_idx):
        loss, recon, x = self._common_step(batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        if batch_idx == 0 and not self.trainer.sanity_checking:
            self._log_reconstructions(x, recon, "val_reconstructions")
        return loss

    def test_step(self, batch, batch_idx):
        loss, recon, x = self._common_step(batch)
        self.log("test_loss", loss, on_step=False, on_epoch=True)
        if batch_idx == 0:
            self._log_reconstructions(x, recon, "test_reconstructions")
        return loss

    def _common_step(self, batch):
        x, _ = batch  # x: [B, 1, 28, 28]; the label is unused
        recon = self.forward(x)
        loss = self.loss_fn(recon, x)
        return loss, recon, x

    def _log_reconstructions(self, x, recon, tag):
        """Top row: inputs. Bottom row: reconstructions."""
        if self.logger is None:
            return
        n = min(8, x.size(0))
        images = torch.cat([x[:n], recon[:n]]).detach().float().cpu()
        grid = torchvision.utils.make_grid(images, nrow=n)
        self.logger.experiment.add_image(tag, grid, self.global_step)

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)


class EncoderClassifier(pl.LightningModule):
    """Pretrained encoder plus a new linear head. Used for linear probe and finetune.

    The encoder layers match AutoEncoder.encoder. encoder_path is loaded here,
    so the head is the only part that starts from random weights.
    freeze_encoder=True trains only the head. False trains the encoder and the head.
    """

    def __init__(self, learning_rate, num_classes, latent_dim, encoder_path, freeze_encoder=False):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate
        self.freeze_encoder = freeze_encoder

        # Same layers, same order as AutoEncoder.encoder.
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # [B, 1, 28, 28] -> [B, 32, 14, 14]
            nn.ReLU(),  # [B, 32, 14, 14] -> [B, 32, 14, 14]
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # [B, 32, 14, 14] -> [B, 64, 7, 7]
            nn.ReLU(),  # [B, 64, 7, 7] -> [B, 64, 7, 7]
            nn.Flatten(),  # [B, 64, 7, 7] -> [B, 3136]
            nn.Linear(64 * 7 * 7, latent_dim),  # [B, 3136] -> [B, latent_dim]
        )
        # Weights from AutoEncoder pretraining. The head below is not in this file.
        state_dict = torch.load(encoder_path, map_location="cpu", weights_only=True)
        self.encoder.load_state_dict(state_dict)

        self.head = nn.Linear(latent_dim, num_classes)  # [B, latent_dim] -> [B, num_classes]

        # eval() before freezing: a frozen encoder must not update BatchNorm stats
        # or dropout. train() below keeps that, because Lightning calls train()
        # at the start of every epoch and would otherwise undo it.
        if self.freeze_encoder:
            self.encoder.eval()
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.loss_fn = nn.CrossEntropyLoss()
        self.accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.f1_score = torchmetrics.F1Score(task="multiclass", num_classes=num_classes)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, x):
        z = self.encoder(x)  # [B, 1, 28, 28] -> [B, latent_dim]
        return self.head(z)  # [B, latent_dim] -> [B, num_classes]

    def training_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        accuracy = self.accuracy(scores, y)
        f1_score = self.f1_score(scores, y)
        self.log_dict(
            {
                "train_loss": loss,
                "train_accuracy": accuracy,
                "train_f1_score": f1_score,
            },
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        x, y = batch
        if batch_idx % 100 == 0:
            x = x[:8]
            grid = torchvision.utils.make_grid(x.view(-1, 1, 28, 28))
            self.logger.experiment.add_image("train_images", grid, self.global_step)
        return {"loss": loss, "scores": scores, "y": y}

    def validation_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        accuracy = self.accuracy(scores, y)
        self.log_dict(
            {"val_loss": loss, "val_accuracy": accuracy},
            on_step=False, on_epoch=True, prog_bar=True,
        )
        return loss

    def test_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        accuracy = self.accuracy(scores, y)
        self.log_dict(
            {"test_loss": loss, "test_accuracy": accuracy},
            on_step=False, on_epoch=True,
        )
        return loss

    def _common_step(self, batch, batch_idx):
        x, y = batch  # x: [B, 1, 28, 28]
        outputs = self.forward(x)
        loss = self.loss_fn(outputs, y)
        return loss, outputs, y

    def predict_step(self, batch, batch_idx):
        x, y = batch
        scores = self.forward(x)
        preds = torch.argmax(scores, dim=1)
        return preds

    def configure_optimizers(self):
        # Linear probing: only the head is trainable, so only the head is optimized.
        params = [p for p in self.parameters() if p.requires_grad]
        return optim.Adam(params, lr=self.lr)


class SupervisedEncoder(pl.LightningModule):
    """Convolutional encoder plus a linear head, both trained from scratch.

    Same encoder layers as AutoEncoder, with cross-entropy instead of a decoder.
    This sits beside NN: NN is ResNet-18, this is the small encoder.
    """

    def __init__(self, learning_rate, num_classes, latent_dim):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate

        # Same layers, same order as AutoEncoder.encoder.
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # [B, 1, 28, 28] -> [B, 32, 14, 14]
            nn.ReLU(),  # [B, 32, 14, 14] -> [B, 32, 14, 14]
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # [B, 32, 14, 14] -> [B, 64, 7, 7]
            nn.ReLU(),  # [B, 64, 7, 7] -> [B, 64, 7, 7]
            nn.Flatten(),  # [B, 64, 7, 7] -> [B, 3136]
            nn.Linear(64 * 7 * 7, latent_dim),  # [B, 3136] -> [B, latent_dim]
        )
        self.head = nn.Linear(latent_dim, num_classes)  # [B, latent_dim] -> [B, num_classes]

        self.loss_fn = nn.CrossEntropyLoss()
        self.accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.f1_score = torchmetrics.F1Score(task="multiclass", num_classes=num_classes)

    def forward(self, x):
        z = self.encoder(x)  # [B, 1, 28, 28] -> [B, latent_dim]
        return self.head(z)  # [B, latent_dim] -> [B, num_classes]

    def training_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        accuracy = self.accuracy(scores, y)
        f1_score = self.f1_score(scores, y)
        self.log_dict(
            {
                "train_loss": loss,
                "train_accuracy": accuracy,
                "train_f1_score": f1_score,
            },
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        x, y = batch
        if batch_idx % 100 == 0:
            x = x[:8]
            grid = torchvision.utils.make_grid(x.view(-1, 1, 28, 28))
            self.logger.experiment.add_image("train_images", grid, self.global_step)
        return {"loss": loss, "scores": scores, "y": y}

    def validation_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        accuracy = self.accuracy(scores, y)
        self.log_dict(
            {"val_loss": loss, "val_accuracy": accuracy},
            on_step=False, on_epoch=True, prog_bar=True,
        )
        return loss

    def test_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        accuracy = self.accuracy(scores, y)
        self.log_dict(
            {"test_loss": loss, "test_accuracy": accuracy},
            on_step=False, on_epoch=True,
        )
        return loss

    def _common_step(self, batch, batch_idx):
        x, y = batch  # x: [B, 1, 28, 28]
        outputs = self.forward(x)
        loss = self.loss_fn(outputs, y)
        return loss, outputs, y

    def predict_step(self, batch, batch_idx):
        x, y = batch
        scores = self.forward(x)
        preds = torch.argmax(scores, dim=1)
        return preds

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)


class SimCLR(pl.LightningModule):
    def __init__(self, learning_rate, latent_dim, projector_dim, temperature, margin, loss_name, encoder=None):
        super().__init__()
        self.save_hyperparameters(ignore=["encoder"])
        self.lr = learning_rate
        self.temperature = temperature
        self.margin = margin
        self.loss_name = loss_name

        # Same layers, same order as AutoEncoder.encoder. A TinyViT can replace it
        # so SimCLR and DINO can be compared on the same Vision Transformer.
        self.encoder = cnn_encoder(latent_dim) if encoder is None else encoder
        # g(h): Linear -> ReLU -> Linear, with a 4x wider hidden layer.
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, 4 * projector_dim),  # [B, latent_dim] -> [B, 4 * projector_dim]
            nn.ReLU(inplace=True),  # [B, 4 * projector_dim] -> [B, 4 * projector_dim]
            nn.Linear(4 * projector_dim, projector_dim),  # [B, 4 * projector_dim] -> [B, projector_dim]
        )

    def training_step(self, batch, batch_idx):
        loss = self._common_step(batch, "train")
        if batch_idx % 100 == 0:
            (xi, xj), _ = batch
            self._log_views(xi, xj)
        return loss

    def validation_step(self, batch, batch_idx):
        return self._common_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._common_step(batch, "test")

    def _common_step(self, batch, mode):
        (xi, xj), _ = batch  # two augmented views, each [B, 1, 28, 28]; the label is unused

        # representations
        h1 = self.encoder(xi)  # [B, 1, 28, 28] -> [B, latent_dim]
        h2 = self.encoder(xj)  # [B, 1, 28, 28] -> [B, latent_dim]

        z1 = self.projector(h1)  # [B, latent_dim] -> [B, projector_dim]
        z2 = self.projector(h2)  # [B, latent_dim] -> [B, projector_dim]

        if self.loss_name == "nt_xent":
            loss = nt_xent_loss(z1, z2, self.temperature)
        elif self.loss_name == "triplet":
            loss = triplet_loss(z1, z2, self.margin)
        else:
            raise ValueError(f"Unknown loss {self.loss_name!r}. Use 'nt_xent' or 'triplet'.")

        self.log(
            f"{mode}_loss",
            loss,
            on_step=(mode == "train"),
            on_epoch=True,
            prog_bar=True,
        )
        # How close a positive pair is, compared with the other images in the batch.
        stats = self._pair_stats(z1, z2)
        self.log(
            f"{mode}_pos_sim",
            stats.pop("pos_sim"),
            on_step=(mode == "train"),
            on_epoch=True,
            prog_bar=True,
        )
        self.log_dict(
            {f"{mode}_{name}": value for name, value in stats.items()},
            on_step=(mode == "train"),
            on_epoch=True,
        )
        return loss

    def _pair_stats(self, z1, z2):
        """Scalars for TensorBoard. They are not part of the loss."""
        z1 = F.normalize(z1.detach(), dim=-1)
        z2 = F.normalize(z2.detach(), dim=-1)
        # Cosine similarity of every anchor in z1 with every view in z2.
        pair = torch.mm(z1, z2.t())  # [B, B]
        eye = torch.eye(pair.shape[0], dtype=torch.bool, device=pair.device)
        n_negatives = pair.shape[0] * (pair.shape[0] - 1)
        stats = {
            "pos_sim": pair.diag().mean(),
            "neg_sim": pair.masked_fill(eye, 0).sum() / n_negatives,
        }

        if self.loss_name == "nt_xent":
            # Rank of the matching view among the other 2B - 1 rows. 0 means it is the nearest.
            out = torch.cat([z1, z2], dim=0)
            sim = torch.mm(out, out.t())
            n = sim.shape[0]
            self_mask = torch.eye(n, dtype=torch.bool, device=sim.device)
            index = torch.arange(n, device=sim.device)
            positive = sim[index, (index + n // 2) % n]
            rank = ((sim > positive.unsqueeze(1)) & ~self_mask).sum(dim=1)
            stats["acc_top1"] = (rank == 0).float().mean()
            stats["acc_top5"] = (rank < 5).float().mean()
            stats["acc_mean_pos"] = (rank + 1).float().mean()
        elif self.loss_name == "triplet":
            # Share of negatives that still violate the margin.
            dist = (2 - 2 * pair).clamp(min=0)
            positive = dist.diag().unsqueeze(1)
            violate = (positive - dist + self.margin > 0) & ~eye
            stats["active"] = violate.float().sum() / (~eye).float().sum()
        return stats

    def _log_views(self, xi, xj):
        """Top row: xi. Bottom row: xj."""
        if self.logger is None:
            return
        n = min(8, xi.size(0))
        images = torch.cat([xi[:n], xj[:n]]).detach().float().cpu()
        grid = torchvision.utils.make_grid(images, nrow=n)
        self.logger.experiment.add_image("contrastive_views", grid, self.global_step)

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)


class MoCo(pl.LightningModule):
    def __init__(self, learning_rate, latent_dim, projector_dim, K, m, T):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate
        self.K = K
        self.m = m
        self.T = T

        # Same layers, same order as AutoEncoder.encoder and SimCLR.encoder.
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # [B, 1, 28, 28] -> [B, 32, 14, 14]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # [B, 32, 14, 14] -> [B, 64, 7, 7]
            nn.ReLU(),
            nn.Flatten(),  # [B, 64, 7, 7] -> [B, 3136]
            nn.Linear(64 * 7 * 7, latent_dim),  # [B, 3136] -> [B, latent_dim]
        )
        # MoCo v2 head (the repo's mlp=True). v1 is a single linear layer.
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, 4 * projector_dim),
            nn.ReLU(inplace=True),
            nn.Linear(4 * projector_dim, projector_dim),
        )
        self.key_encoder = copy.deepcopy(self.encoder)
        self.key_projector = copy.deepcopy(self.projector)
        for p in list(self.key_encoder.parameters()) + list(self.key_projector.parameters()):
            p.requires_grad = False

        # Queue of K negatives. Each column is one key, shape [projector_dim, K].
        self.register_buffer("queue", F.normalize(torch.randn(projector_dim, K), dim=0))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        """key = m * key + (1 - m) * query. Same update as the repo."""
        query = list(self.encoder.parameters()) + list(self.projector.parameters())
        key = list(self.key_encoder.parameters()) + list(self.key_projector.parameters())
        for param_q, param_k in zip(query, key):
            param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        """Replace K columns at the pointer with this batch of keys, then advance."""
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        assert self.K % batch_size == 0  # pointer always lands on a slot boundary
        self.queue[:, ptr:ptr + batch_size] = keys.T
        self.queue_ptr[0] = (ptr + batch_size) % self.K
        # Batch size = 2, queue size = 6
        # pnt = 0 - > queue[:, 0:2] = keys.T, pnt = 2
        # pnt = 2 - > queue[:, 2:4] = keys.T, pnt = 4
        # pnt = 4 - > queue[:, 4:6] = keys.T
        # pnt = 6 % 6 = 0 - > queue[:, 0:2] = keys.T, pnt = 2

    def training_step(self, batch, batch_idx):
        return self._common_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._common_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._common_step(batch, "test")

    def _common_step(self, batch, mode):
        """One MoCo step. Logit 0 is the positive key. The other K logits are the queue."""
        (im_q, im_k), _ = batch

        # NOTE: for student: why do we normelize the output of the projector? 
        q = F.normalize(self.projector(self.encoder(im_q)), dim=1)  # [B, C], with gradient

        with torch.no_grad():  # the key is not trained
            if self.training:
                self._momentum_update_key_encoder()
            k = F.normalize(self.key_projector(self.key_encoder(im_k)), dim=1)  # [B, C]

        l_pos = (q * k).sum(dim=1, keepdim=True)  # [B, 1], the matching key
        l_neg = q @ self.queue.clone().detach()  # [B, K], the queue
        logits = torch.cat([l_pos, l_neg], dim=1) / self.T  # [B, 1+K]

        if self.training:  # val and test read the queue, they do not write it
            self._dequeue_and_enqueue(k)

        # Cross-entropy for class 0, the positive key:
        # -log( exp(logit_0) / sum_j exp(logit_j) ) = -logit_0 + logsumexp(logits)
        loss = -(logits[:, 0] - torch.logsumexp(logits, dim=1)).mean()
        self.log(f"{mode}_loss", loss, on_step=(mode == "train"), on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        params = list(self.encoder.parameters()) + list(self.projector.parameters())
        return optim.Adam(params, lr=self.lr)


class BYOL(pl.LightningModule):
    """Bootstrap Your Own Latent. Two views of one image, and no negatives.

    The online network is an encoder, a projector, and a predictor. The target
    network is the encoder and the projector only. It starts as a copy of the
    online network. At the end of each epoch its weights move toward the online
    weights. The loss asks the predictor to match the target projection. The
    target has no predictor, and its weights are not trained.
    """

    def __init__(self, learning_rate, latent_dim, projector_dim, m_base):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate
        self.m_base = m_base

        # Same layers, same order as AutoEncoder.encoder, SimCLR.encoder, and MoCo.encoder.
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # [B, 1, 28, 28] -> [B, 32, 14, 14]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # [B, 32, 14, 14] -> [B, 64, 7, 7]
            nn.ReLU(),
            nn.Flatten(),  # [B, 64, 7, 7] -> [B, 3136]
            nn.Linear(64 * 7 * 7, latent_dim),  # [B, 3136] -> [B, latent_dim]
        )
        hidden_dim = 4 * projector_dim
        self.projector = self._byol_mlp(latent_dim, hidden_dim, projector_dim, bn_on_output=True)
        # The predictor is online only. It reads the projector output.
        self.predictor = self._byol_mlp(projector_dim, hidden_dim, projector_dim, bn_on_output=False)

        self.target_encoder = copy.deepcopy(self.encoder)
        self.target_projector = copy.deepcopy(self.projector)
        for p in list(self.target_encoder.parameters()) + list(self.target_projector.parameters()):
            p.requires_grad = False

    def _byol_mlp(self, in_dim, hidden_dim, out_dim, bn_on_output):
        """Projector or predictor: Linear -> BatchNorm -> ReLU -> Linear.

        The projector also batch-normalizes its output, with no learned scale.
        The predictor does not. That is the head from the BYOL paper.
        """
        layers = [
            nn.Linear(in_dim, hidden_dim),  # [B, in_dim] -> [B, hidden_dim]
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),  # [B, hidden_dim] -> [B, out_dim]
        ]
        if bn_on_output:
            layers.append(nn.BatchNorm1d(out_dim, affine=False))
        return nn.Sequential(*layers)

    def on_train_epoch_end(self):
        """target = m * target + (1 - m) * online, once per epoch.

        m starts at m_base and moves toward 1. Early on the target still takes
        some of the online weights. Later it barely moves.
        """
        progress = self.current_epoch / max(self.trainer.max_epochs, 1)
        m = 1.0 - (1.0 - self.m_base) * (math.cos(math.pi * progress) + 1.0) / 2.0
        online = list(self.encoder.parameters()) + list(self.projector.parameters())
        target = list(self.target_encoder.parameters()) + list(self.target_projector.parameters())
        with torch.no_grad():
            for online_p, target_p in zip(online, target):
                target_p.data.mul_(m).add_(online_p.data, alpha=1.0 - m)
        self.log("train_momentum", m, on_step=False, on_epoch=True)

    def training_step(self, batch, batch_idx):
        loss = self._common_step(batch, "train")
        if batch_idx % 100 == 0 and self.logger is not None:
            (x1, x2), _ = batch
            n = min(8, x1.size(0))
            images = torch.cat([x1[:n], x2[:n]]).detach().float().cpu()
            grid = torchvision.utils.make_grid(images, nrow=n)  # top row x1, bottom row x2
            self.logger.experiment.add_image("byol_views", grid, self.global_step)
        return loss

    def validation_step(self, batch, batch_idx):
        return self._common_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._common_step(batch, "test")

    def _common_step(self, batch, mode):
        """View 1 predicts view 2, and view 2 predicts view 1."""
        (x1, x2), _ = batch  # two augmented views, each [B, 1, 28, 28]; the label is unused

        # Online: encoder, projector, predictor. Gradients flow here.
        p1 = self.predictor(self.projector(self.encoder(x1)))  # [B, projector_dim]
        p2 = self.predictor(self.projector(self.encoder(x2)))  # [B, projector_dim]
        # Target: encoder and projector only. No gradient.
        with torch.no_grad():
            z1 = self.target_projector(self.target_encoder(x1))  # [B, projector_dim]
            z2 = self.target_projector(self.target_encoder(x2))  # [B, projector_dim]

        loss = (byol_loss(p1, z2) + byol_loss(p2, z1)) / 2
        self.log(
            f"{mode}_loss",
            loss,
            on_step=(mode == "train"),
            on_epoch=True,
            prog_bar=True,
        )

        # Cosine of the prediction and the target. 1 would be a perfect match.
        p1 = F.normalize(p1.detach(), dim=-1)
        p2 = F.normalize(p2.detach(), dim=-1)
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        pos_sim = ((p1 * z2).sum(dim=-1).mean() + (p2 * z1).sum(dim=-1).mean()) / 2
        self.log(
            f"{mode}_pos_sim",
            pos_sim,
            on_step=(mode == "train"),
            on_epoch=True,
            prog_bar=True,
        )
        return loss

    def configure_optimizers(self):
        params = (
            list(self.encoder.parameters())
            + list(self.projector.parameters())
            + list(self.predictor.parameters())
        )
        return optim.Adam(params, lr=self.lr)


class SimSiam(pl.LightningModule):
    """Simple SimSiam on top of the lecture encoder style."""

    def __init__(self, learning_rate, latent_dim, projector_dim, predictor_dim):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, latent_dim),
        )
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, 4 * projector_dim),
            nn.BatchNorm1d(4 * projector_dim),
            nn.ReLU(inplace=True),
            nn.Linear(4 * projector_dim, projector_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(projector_dim, predictor_dim),
            nn.BatchNorm1d(predictor_dim),
            nn.ReLU(inplace=True),
            nn.Linear(predictor_dim, projector_dim),
        )

    @staticmethod
    def _d(p, z):
        p = F.normalize(p, dim=1)
        z = F.normalize(z, dim=1)
        return -(p * z).sum(dim=1).mean()

    def _shared_step(self, batch, mode):
        (x1, x2), _ = batch
        z1 = self.projector(self.encoder(x1))
        z2 = self.projector(self.encoder(x2))
        p1 = self.predictor(z1)
        p2 = self.predictor(z2)
        loss = 0.5 * (self._d(p1, z2.detach()) + self._d(p2, z1.detach()))
        self.log(f"{mode}_loss", loss, on_step=(mode == "train"), on_epoch=True, prog_bar=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, "test")

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)


class SwAV(pl.LightningModule):
    """Simple SwAV with online Sinkhorn assignments."""

    def __init__(self, learning_rate, latent_dim, projector_dim, n_prototypes, temperature=0.1, eps=0.05):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate
        self.temperature = temperature
        self.eps = eps

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, latent_dim),
        )
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, 4 * projector_dim),
            nn.BatchNorm1d(4 * projector_dim),
            nn.ReLU(inplace=True),
            nn.Linear(4 * projector_dim, projector_dim),
        )
        self.prototypes = nn.Linear(projector_dim, n_prototypes, bias=False)

    @torch.no_grad()
    def _sinkhorn(self, scores, n_iters=3):
        q = torch.exp(scores / self.eps).t()
        q = q / q.sum()
        k, b = q.shape
        for _ in range(n_iters):
            q = q / q.sum(dim=1, keepdim=True)
            q = q / k
            q = q / q.sum(dim=0, keepdim=True)
            q = q / b
        return (q * b).t()

    def _shared_step(self, batch, mode):
        (x1, x2), _ = batch
        z1 = F.normalize(self.projector(self.encoder(x1)), dim=1)
        z2 = F.normalize(self.projector(self.encoder(x2)), dim=1)
        s1 = self.prototypes(z1)
        s2 = self.prototypes(z2)
        with torch.no_grad():
            q1 = self._sinkhorn(s1)
            q2 = self._sinkhorn(s2)
        p1 = F.log_softmax(s1 / self.temperature, dim=1)
        p2 = F.log_softmax(s2 / self.temperature, dim=1)
        loss = -0.5 * ((q1 * p2).sum(dim=1).mean() + (q2 * p1).sum(dim=1).mean())
        self.log(f"{mode}_loss", loss, on_step=(mode == "train"), on_epoch=True, prog_bar=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, "test")

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)


def cnn_encoder(latent_dim):
    """Same convolutional encoder as AutoEncoder, SimCLR, MoCo, and BYOL."""
    return nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # [B, 1, 28, 28] -> [B, 32, 14, 14]
        nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # [B, 32, 14, 14] -> [B, 64, 7, 7]
        nn.ReLU(),
        nn.Flatten(),  # [B, 64, 7, 7] -> [B, 3136]
        nn.Linear(64 * 7 * 7, latent_dim),  # [B, 3136] -> [B, latent_dim]
    )


class TinyViT(nn.Module):
    """Small Vision Transformer for 28x28 grayscale images.

    Patch size 4 gives a 7x7 grid, so 49 patch tokens plus one [CLS] token.
    The image representation is the [CLS] token after the last block, as in ViT.
    Last-layer attention from [CLS] to the patches is kept for the attention maps.
    """

    def __init__(self, img_size=28, patch_size=4, dim=64, depth=4, heads=4, mlp_ratio=2):
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError("img_size must be divisible by patch_size")
        self.patch_size = patch_size
        self.grid = img_size // patch_size
        n_patches = self.grid * self.grid
        self.patch_embed = nn.Conv2d(1, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, dim))
        self.blocks = nn.ModuleList(
            [ViTBlock(dim, heads, mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.last_attn = None  # [B, heads, N+1, N+1], filled on every forward

    def forward(self, x):
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)  # [B, 49, dim]
        cls = self.cls_token.expand(x.size(0), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed
        attn = None
        for block in self.blocks:
            tokens, attn = block(tokens)
        self.last_attn = attn
        return self.norm(tokens)[:, 0]  # [CLS], [B, dim]


class ViTBlock(nn.Module):
    """One Transformer encoder block: attention, then MLP, both with residuals."""

    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = dim * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, tokens):
        residual = tokens
        tokens = self.norm1(tokens)
        mixed, attn = self.attn(tokens, tokens, tokens, need_weights=True, average_attn_weights=False)
        tokens = residual + mixed
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens, attn


class DINOHead(nn.Module):
    """DINO projection head: 3-layer MLP, L2 normalize, weight-normalized prototypes.

    The K outputs are not class labels. They are a discrete code invented by
    the model. After pretraining this head is thrown away.
    """

    def __init__(self, in_dim, hidden_dim=256, bottleneck_dim=64, n_prototypes=1024):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        # Weight-normalized prototypes, written out so the teacher can be deep-copied.
        # The scale stays at 1, as in the DINO paper.
        self.weight_v = nn.Parameter(torch.empty(n_prototypes, bottleneck_dim))
        nn.init.normal_(self.weight_v, std=0.02)
        self.register_buffer("weight_g", torch.ones(n_prototypes, 1))

    def forward(self, x):
        x = self.mlp(x)
        x = F.normalize(x, dim=-1)
        weight = F.normalize(self.weight_v, dim=1) * self.weight_g
        return F.linear(x, weight)


class DINO(pl.LightningModule):
    """Self-distillation with no labels.

    Student and teacher have the same architecture: encoder plus DINO head.
    The teacher starts as a copy of the student. After every step the teacher
    is an exponential moving average of the student. The student matches the
    teacher's distribution for a different view of the same image. There is
    no predictor and there are no negative pairs. Collapse is avoided by
    centering and sharpening the teacher output.
    """

    def __init__(
        self,
        learning_rate,
        latent_dim,
        hidden_dim,
        bottleneck_dim,
        n_prototypes,
        student_temp,
        teacher_temp,
        teacher_temp_final,
        warmup_epochs,
        momentum,
        center_momentum,
        encoder=None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["encoder"])
        self.lr = learning_rate
        self.student_temp = student_temp
        self.teacher_temp_start = teacher_temp
        self.teacher_temp_final = teacher_temp_final
        self.warmup_epochs = warmup_epochs
        self.momentum = momentum
        self.center_momentum = center_momentum

        self.encoder = cnn_encoder(latent_dim) if encoder is None else encoder
        self.head = DINOHead(latent_dim, hidden_dim, bottleneck_dim, n_prototypes)

        self.teacher_encoder = copy.deepcopy(self.encoder)
        self.teacher_head = copy.deepcopy(self.head)
        for p in list(self.teacher_encoder.parameters()) + list(self.teacher_head.parameters()):
            p.requires_grad = False

        self.register_buffer("center", torch.zeros(1, n_prototypes))
        self.current_teacher_temp = teacher_temp_final

    def on_train_epoch_start(self):
        """Sharpening is weaker at the start, then reaches teacher_temp_final."""
        if self.warmup_epochs <= 0:
            self.current_teacher_temp = self.teacher_temp_final
            return
        progress = min(1.0, float(self.current_epoch) / float(self.warmup_epochs))
        self.current_teacher_temp = (
            self.teacher_temp_start + progress * (self.teacher_temp_final - self.teacher_temp_start)
        )

    @torch.no_grad()
    def update_teacher(self):
        """teacher = m * teacher + (1 - m) * student, after every step."""
        student = list(self.encoder.parameters()) + list(self.head.parameters())
        teacher = list(self.teacher_encoder.parameters()) + list(self.teacher_head.parameters())
        for param_s, param_t in zip(student, teacher):
            param_t.data.mul_(self.momentum).add_(param_s.data, alpha=1.0 - self.momentum)

    @torch.no_grad()
    def update_center(self, teacher_out):
        batch_center = teacher_out.mean(dim=0, keepdim=True)
        self.center.mul_(self.center_momentum).add_(batch_center, alpha=1.0 - self.center_momentum)

    def student_forward(self, x):
        return self.head(self.encoder(x))

    @torch.no_grad()
    def teacher_forward(self, x):
        return self.teacher_head(self.teacher_encoder(x))

    def training_step(self, batch, batch_idx):
        return self._common_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._common_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._common_step(batch, "test")

    def _common_step(self, batch, mode):
        (x1, x2), _ = batch  # two views; the label is unused
        s1 = self.student_forward(x1)
        s2 = self.student_forward(x2)
        t1 = self.teacher_forward(x1)
        t2 = self.teacher_forward(x2)

        temp_t = self.current_teacher_temp
        # The student never matches the teacher on the same view.
        loss = 0.5 * (
            dino_loss(s1, t2, self.center, self.student_temp, temp_t)
            + dino_loss(s2, t1, self.center, self.student_temp, temp_t)
        )

        if mode == "train":
            self.update_teacher()
            self.update_center(torch.cat([t1, t2], dim=0))

        self.log(f"{mode}_loss", loss, on_step=(mode == "train"), on_epoch=True, prog_bar=True)

        # Teacher entropy: log K means uniform collapse, 0 means one prototype wins.
        with torch.no_grad():
            p = F.softmax((torch.cat([t1, t2], dim=0) - self.center) / temp_t, dim=-1)
            entropy = -(p * p.clamp_min(1e-8).log()).sum(dim=-1).mean()
        self.log(f"{mode}_teacher_entropy", entropy, on_step=(mode == "train"), on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        params = list(self.encoder.parameters()) + list(self.head.parameters())
        return optim.Adam(params, lr=self.lr)
