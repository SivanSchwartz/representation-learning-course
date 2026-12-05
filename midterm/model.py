import torch
import torch.nn.functional as F
from torch import nn, optim
import pytorch_lightning as pl
import torchmetrics
import torchvision

from losses import nt_xent_loss, triplet_loss


class NN(pl.LightningModule):
    """Supervised ResNet-18. Encoder and classification head are trained together.

    A bigger architecture trained from scratch on Tiny-ImageNet.
    Cross-entropy on the labels. Nothing is loaded or frozen.
    """

    def __init__(self, learning_rate, num_classes):
        super().__init__()
        self.save_hyperparameters()  # shows lr in TensorBoard's HPARAMS tab
        self.lr = learning_rate

        # Encoder f_theta: a standard ResNet-18, random init (no downloaded weights).
        # Its first layer already expects 3 RGB channels, so it fits our images as is.
        self.encoder = torchvision.models.resnet18(weights=None)
        num_features = self.encoder.fc.in_features  # 512
        # Identity drops ResNet's own 1000-way layer, so the encoder output is z.
        self.encoder.fc = nn.Identity()

        self.head = nn.Linear(num_features, num_classes)  # h_phi: [B, 512] -> [B, num_classes]

        self.loss_fn = nn.CrossEntropyLoss()
        self.accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.f1_score = torchmetrics.F1Score(task="multiclass", num_classes=num_classes)
        # top-5: correct if the true label is among the 5 highest scores
        self.top5_accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes, top_k=5)

    def forward(self, x):
        z = self.encoder(x)  # [B, 3, 64, 64] -> [B, 512]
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
            grid = torchvision.utils.make_grid(x, normalize=True)  # rescale to 0..1 for display
            self.logger.experiment.add_image("train_images", grid, self.global_step)

        return {"loss": loss, "scores": scores, "y": y}

    def validation_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        accuracy = self.accuracy(scores, y)
        top5_accuracy = self.top5_accuracy(scores, y)
        self.log_dict(
            {"val_loss": loss, "val_accuracy": accuracy, "val_top5_accuracy": top5_accuracy},
            on_step=False, on_epoch=True, prog_bar=True,
        )
        return loss

    def test_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        accuracy = self.accuracy(scores, y)
        top5_accuracy = self.top5_accuracy(scores, y)
        self.log_dict(
            {"test_loss": loss, "test_accuracy": accuracy, "test_top5_accuracy": top5_accuracy},
            on_step=False, on_epoch=True,
        )
        return loss

    def _common_step(self, batch, batch_idx):
        x, y = batch  # x: [B, 3, 64, 64] - a CNN keeps the image shape (no flattening)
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


def build_encoder(latent_dim):
    """f_theta: the small conv encoder from lec4, sized for 64x64 RGB images.

    Two stride-2 convolutions halve the image twice (64 -> 32 -> 16). Channels go
    3 -> 32 -> 64. A linear layer then compresses 64*16*16 numbers into h.
    Every encoder-based model calls this, so a saved encoder file loads in all of them.
    """
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # [B, 3, 64, 64] -> [B, 32, 32, 32]
        nn.ReLU(),  # [B, 32, 32, 32] -> [B, 32, 32, 32]
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # [B, 32, 32, 32] -> [B, 64, 16, 16]
        nn.ReLU(),  # [B, 64, 16, 16] -> [B, 64, 16, 16]
        nn.Flatten(),  # [B, 64, 16, 16] -> [B, 16384]
        nn.Linear(64 * 16 * 16, latent_dim),  # [B, 16384] -> [B, latent_dim]
    )


class AutoEncoder(pl.LightningModule):
    """Denoising convolutional autoencoder (DAE).

    The encoder is build_encoder. Its output h is the bottleneck, and it is the
    representation we evaluate later (k-NN, linear probe, finetune).

    The decoder is the mirror image. A linear layer expands h back to 64x16x16, and
    two transposed convolutions invert the two stride-2 convolutions (16 -> 32 -> 64).
    output_padding=1 is what makes those sizes land on 32 and 64 rather than 31 and 63.
    There is no Sigmoid at the end: our images are normalized, so pixels can be negative.

    Denoising: in training the encoder sees the image plus gaussian noise, and the
    loss compares the reconstruction with the CLEAN image. To remove the noise the
    encoder has to learn what images look like, not just copy pixels.
    noise_std=0 turns the noise off. That is a plain autoencoder, our baseline.
    """

    def __init__(self, learning_rate, latent_dim, noise_std):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate
        self.noise_std = noise_std

        self.encoder = build_encoder(latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * 16 * 16),  # [B, latent_dim] -> [B, 16384]
            nn.ReLU(),  # [B, 16384] -> [B, 16384]
            nn.Unflatten(1, (64, 16, 16)),  # [B, 16384] -> [B, 64, 16, 16]
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # [B, 64, 16, 16] -> [B, 32, 32, 32]
            nn.ReLU(),  # [B, 32, 32, 32] -> [B, 32, 32, 32]
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1),  # [B, 32, 32, 32] -> [B, 3, 64, 64]
        )
        self.loss_fn = nn.MSELoss()

    def forward(self, x):
        z = self.encoder(x)     # [B, 3, 64, 64] -> [B, latent_dim]
        return self.decoder(z)  # [B, latent_dim] -> [B, 3, 64, 64]

    def training_step(self, batch, batch_idx):
        x, _ = batch  # x: [B, 3, 64, 64]; the label is unused
        noisy = x + self.noise_std * torch.randn_like(x)  # the corrupted image
        recon = self.forward(noisy)
        loss = self.loss_fn(recon, x)  # compare with the clean image, not the noisy one
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        if batch_idx == 0:
            self._log_reconstructions(noisy, recon, "train_reconstructions")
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
        # Val and test get the clean image, with no noise. That way the reconstruction
        # error means the same thing for every noise_std, and we can compare runs.
        x, _ = batch  # x: [B, 3, 64, 64]; the label is unused
        recon = self.forward(x)
        loss = self.loss_fn(recon, x)
        return loss, recon, x

    def _log_reconstructions(self, x, recon, tag):
        """Top row: inputs. Bottom row: reconstructions."""
        if self.logger is None:
            return
        n = min(8, x.size(0))
        images = torch.cat([x[:n], recon[:n]]).detach().float().cpu()
        # normalize=True rescales the grid to 0..1, because our images are normalized
        grid = torchvision.utils.make_grid(images, nrow=n, normalize=True)
        self.logger.experiment.add_image(tag, grid, self.global_step)

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)


class EncoderClassifier(pl.LightningModule):
    """Pretrained encoder plus a new linear head. Used for linear probe and finetune.

    The encoder is build_encoder, as in AutoEncoder. encoder_path is loaded here,
    so the head is the only part that starts from random weights.
    freeze_encoder=True trains only the head. False trains the encoder and the head.
    """

    def __init__(self, learning_rate, num_classes, latent_dim, encoder_path, freeze_encoder=False):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate
        self.freeze_encoder = freeze_encoder

        self.encoder = build_encoder(latent_dim)  # same encoder as AutoEncoder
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
        # top-5: correct if the true label is among the 5 highest scores
        self.top5_accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes, top_k=5)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, x):
        z = self.encoder(x)  # [B, 3, 64, 64] -> [B, latent_dim]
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
            grid = torchvision.utils.make_grid(x, normalize=True)  # rescale to 0..1 for display
            self.logger.experiment.add_image("train_images", grid, self.global_step)
        return {"loss": loss, "scores": scores, "y": y}

    def validation_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        accuracy = self.accuracy(scores, y)
        top5_accuracy = self.top5_accuracy(scores, y)
        self.log_dict(
            {"val_loss": loss, "val_accuracy": accuracy, "val_top5_accuracy": top5_accuracy},
            on_step=False, on_epoch=True, prog_bar=True,
        )
        return loss

    def test_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        accuracy = self.accuracy(scores, y)
        top5_accuracy = self.top5_accuracy(scores, y)
        self.log_dict(
            {"test_loss": loss, "test_accuracy": accuracy, "test_top5_accuracy": top5_accuracy},
            on_step=False, on_epoch=True,
        )
        return loss

    def _common_step(self, batch, batch_idx):
        x, y = batch  # x: [B, 3, 64, 64]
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

        self.encoder = build_encoder(latent_dim)  # same encoder as AutoEncoder
        self.head = nn.Linear(latent_dim, num_classes)  # [B, latent_dim] -> [B, num_classes]

        self.loss_fn = nn.CrossEntropyLoss()
        self.accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.f1_score = torchmetrics.F1Score(task="multiclass", num_classes=num_classes)
        # top-5: correct if the true label is among the 5 highest scores
        self.top5_accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes, top_k=5)

    def forward(self, x):
        z = self.encoder(x)  # [B, 3, 64, 64] -> [B, latent_dim]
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
            grid = torchvision.utils.make_grid(x, normalize=True)  # rescale to 0..1 for display
            self.logger.experiment.add_image("train_images", grid, self.global_step)
        return {"loss": loss, "scores": scores, "y": y}

    def validation_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        accuracy = self.accuracy(scores, y)
        top5_accuracy = self.top5_accuracy(scores, y)
        self.log_dict(
            {"val_loss": loss, "val_accuracy": accuracy, "val_top5_accuracy": top5_accuracy},
            on_step=False, on_epoch=True, prog_bar=True,
        )
        return loss

    def test_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch, batch_idx)
        accuracy = self.accuracy(scores, y)
        top5_accuracy = self.top5_accuracy(scores, y)
        self.log_dict(
            {"test_loss": loss, "test_accuracy": accuracy, "test_top5_accuracy": top5_accuracy},
            on_step=False, on_epoch=True,
        )
        return loss

    def _common_step(self, batch, batch_idx):
        x, y = batch  # x: [B, 3, 64, 64]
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
    """Contrastive pretraining on two views of each image.

    The encoder is the same small conv encoder as AutoEncoder, so the file
    written by train.py loads in EncoderClassifier. Each view is encoded to h
    and projected to z. The loss is nt_xent_loss or triplet_loss. The projector is not saved.
    """

    def __init__(self, learning_rate, latent_dim, projector_dim, temperature, margin, loss_name):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate
        self.temperature = temperature
        self.margin = margin
        self.loss_name = loss_name

        self.encoder = build_encoder(latent_dim)  # same encoder as AutoEncoder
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
        (xi, xj), _ = batch  # two augmented views, each [B, 3, 64, 64]; the label is unused

        # representations
        h1 = self.encoder(xi)  # [B, 3, 64, 64] -> [B, latent_dim]
        h2 = self.encoder(xj)  # [B, 3, 64, 64] -> [B, latent_dim]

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
        grid = torchvision.utils.make_grid(images, nrow=n, normalize=True)
        self.logger.experiment.add_image("contrastive_views", grid, self.global_step)

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)
