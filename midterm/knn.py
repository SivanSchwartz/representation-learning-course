import torch
import torch.nn.functional as F


@torch.no_grad()
def encode(encoder, loader, transform, device, corrupt=None):
    """Run every image of a loader through the encoder. Returns h and the labels.

    transform: the datamodule's eval_transform. The loader gives raw uint8 images,
    and there is no Trainer here to apply the transform for us.
    corrupt: an optional function that damages a batch of images before the encoder
    sees it. The robustness test uses it.
    """
    encoder.eval()
    all_h, all_y = [], []
    for x, y in loader:
        x = transform(x.to(device))  # uint8 -> normalized float
        if corrupt is not None:
            x = corrupt(x)
        h = encoder(x)  # [B, 3, 64, 64] -> [B, latent_dim]
        # After normalize every h has length 1, so a dot product is the cosine similarity.
        all_h.append(F.normalize(h.float(), dim=1))
        all_y.append(y.to(device))
    return torch.cat(all_h), torch.cat(all_y)


@torch.no_grad()
def knn_predict(train_h, train_y, test_h, k, num_classes):
    """k-NN with a similarity-weighted vote. Nothing is trained.

    For each test image: find its k most similar training images. Each of them
    votes for its own label, and the weight of the vote is its cosine similarity.
    The label with the largest total wins.
    """
    predictions = []
    # 1000 test images at a time, so the similarity matrix fits in memory
    for h in test_h.split(1000):  # h: [n, latent_dim]
        sim = h @ train_h.T  # [n, N_train], cosine similarity
        top_sim, top_idx = sim.topk(k, dim=1)  # the k nearest neighbors: [n, k]
        top_labels = train_y[top_idx]  # their labels: [n, k]

        # votes[i, c] = sum of the similarities of the neighbors of image i with label c
        votes = torch.zeros(len(h), num_classes, device=h.device)
        votes.scatter_add_(1, top_labels, top_sim)
        predictions.append(votes.argmax(dim=1))
    return torch.cat(predictions)


def knn_accuracy(train_h, train_y, test_h, test_y, k, num_classes):
    predictions = knn_predict(train_h, train_y, test_h, k, num_classes)
    return (predictions == test_y).float().mean().item()
