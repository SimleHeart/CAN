"""Cross Attention Network reproduced from Hou et al., NeurIPS 2019."""
import argparse
import math
import random
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T


class ResidualBlock(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        layers = []
        for index in range(3):
            layers.extend([
                nn.Conv2d(inputs if index == 0 else outputs, outputs, 3,
                          padding=1, bias=False),
                nn.BatchNorm2d(outputs),
            ])
            if index < 2:
                layers.append(nn.LeakyReLU(0.1, inplace=True))
        self.body = nn.Sequential(*layers)
        self.shortcut = nn.Sequential(nn.Conv2d(inputs, outputs, 1, bias=False),
                                      nn.BatchNorm2d(outputs))

    def forward(self, images):
        return F.max_pool2d(F.leaky_relu(self.body(images) + self.shortcut(images), 0.1), 2)


class CAN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        widths = (3, 64, 128, 256, 512)
        self.backbone = nn.Sequential(*(ResidualBlock(a, b) for a, b in zip(widths, widths[1:])))
        self.fusion = nn.Sequential(nn.Linear(25, 4, bias=False), nn.ReLU(),
                                    nn.Linear(4, 25, bias=False))
        self.global_classifier = nn.Linear(512, classes, bias=False)

    def encode(self, support, query):
        batch, ways, shots = support.shape[:3]
        support_count = ways * shots
        images = torch.cat((support.flatten(1, 2), query), dim=1)
        features = self.backbone(images.flatten(0, 1)).flatten(2).unflatten(0, (batch, -1))
        return features[:, :support_count].unflatten(1, (ways, shots)), features[:, support_count:]

    def attention(self, correlations):
        kernel = self.fusion(correlations.mean(dim=-2))
        scores = (correlations * kernel.unsqueeze(-2)).sum(dim=-1)
        return 1 + (scores / 0.025).softmax(dim=-1)

    def pair(self, prototypes, queries):
        corr = torch.einsum("bkci,bqcj->bqkij", F.normalize(prototypes, dim=-2),
                            F.normalize(queries, dim=-2))
        support_weights = self.attention(corr)
        query_weights = self.attention(corr.transpose(-1, -2))
        support = (prototypes[:, None] * support_weights.unsqueeze(-2)).mean(dim=-1)
        query = queries[:, :, None] * query_weights.unsqueeze(-2)
        return F.normalize(support, dim=-1), query

    def training_loss(self, support, queries, labels, global_labels, logit_scale=1.0):
        prototypes, query = self.pair(support.mean(dim=2), queries)
        local = (F.normalize(query, dim=-2) * prototypes.unsqueeze(-1)).sum(dim=-2)
        positions = local.shape[-1]
        episodic = F.cross_entropy(logit_scale * local.flatten(0, 1),
                                   labels.reshape(-1, 1).expand(-1, positions))
        batch_ids = torch.arange(labels.shape[0], device=labels.device)[:, None]
        query_ids = torch.arange(labels.shape[1], device=labels.device)[None, :]
        matching = query[batch_ids, query_ids, labels].transpose(-1, -2)
        logits = self.global_classifier(matching).flatten(0, 1).transpose(1, 2)
        global_loss = F.cross_entropy(logits, global_labels.reshape(-1, 1).expand(-1, positions))
        return 0.5 * episodic + global_loss

    def scores(self, prototypes, queries):
        support, query = self.pair(prototypes, queries)
        return (support * F.normalize(query.mean(dim=-1), dim=-1)).sum(dim=-1)

    def predict(self, support, queries):
        shots = support.shape[2]
        support_sum = support.sum(dim=2)
        scores = self.scores(support_sum / shots, queries)
        inductive = scores.argmax(dim=-1)
        ways = support.shape[1]
        for count in (35, 70):
            confidence, labels = scores.max(dim=-1)
            chosen = confidence.topk(min(count, scores.shape[1]), dim=-1).indices
            assignments = F.one_hot(labels, ways).to(queries.dtype)
            mask = torch.zeros_like(confidence).scatter_(1, chosen, 1)
            assignments = assignments * mask.unsqueeze(-1)
            additions = torch.einsum("bqk,bqci->bkci", assignments, queries)
            counts = shots + assignments.sum(dim=1)
            scores = self.scores((support_sum + additions) / counts[..., None, None], queries)
        return inductive, scores.argmax(dim=-1)


class Episodes(Dataset):
    def __init__(self, split, count, shots, queries, seed, training=False):
        groups = defaultdict(list)
        for path in sorted(split.rglob("*")):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                groups[path.parent.name].append(path)
        self.groups = list(groups.values())
        self.count, self.shots, self.queries, self.seed = count, shots, queries, seed
        if len(self.groups) < 5 or min(map(len, self.groups)) < shots + queries:
            raise ValueError(f"Incomplete episode dataset at {split}: {len(self.groups)} classes")
        ops = [T.Resize((84, 84))]
        if training:
            ops += [T.RandomCrop(84, padding=8), T.RandomHorizontalFlip()]
        ops += [T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
        if training:
            ops += [T.RandomErasing()]
        self.transform = T.Compose(ops)

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        rng = random.Random(self.seed + index)
        support, query, labels, global_labels = [], [], [], []
        for local, global_id in enumerate(rng.sample(range(len(self.groups)), 5)):
            images = []
            for path in rng.sample(self.groups[global_id], self.shots + self.queries):
                with Image.open(path) as image:
                    images.append(self.transform(image.convert("RGB")))
            support.append(torch.stack(images[:self.shots]))
            query.extend(images[self.shots:])
            labels.extend([local] * self.queries)
            global_labels.extend([global_id] * self.queries)
        return torch.stack(support), torch.stack(query), torch.tensor(labels), torch.tensor(global_labels)


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    accuracy = []
    for support, query, labels, _ in loader:
        features = model.encode(support.to(device), query.to(device))
        predictions = torch.stack(model.predict(*features))
        accuracy.append((predictions == labels.to(device)).float().mean(dim=-1).cpu())
    scores = torch.cat(accuracy, dim=1) * 100
    means = scores.mean(dim=1)
    interval = 1.96 * scores.std(dim=1, unbiased=scores.shape[1] > 1) / math.sqrt(scores.shape[1])
    for name, mean, ci in zip(("CAN", "CAN+T"), means, interval):
        print(f"{name}: {mean:.2f} ± {ci:.2f}%")
    return means[0].item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "eval", "smoke"))
    parser.add_argument("--dataset", choices=("mini", "tiered"), default="mini")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("can.pt"))
    parser.add_argument("--shots", type=int, choices=(1, 5), default=1)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--train-episodes", type=int, default=1200)
    parser.add_argument("--eval-episodes", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--logit-scale", type=float, default=1.0,
                        help="Multiplier for episodic training logits")
    parser.add_argument("--cosine-lr", action="store_true",
                        help="Warm up to 0.1, then decay to 0.0012")
    parser.add_argument("--ema-decay", type=float, default=0.0,
                        help="EMA decay per optimizer step. Zero disables EMA.")
    args = parser.parse_args()
    if not math.isfinite(args.logit_scale) or args.logit_scale <= 0:
        parser.error("--logit-scale must be finite and positive")
    if not 0 <= args.ema_decay < 1:
        parser.error("--ema-decay must be in [0, 1)")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    class_counts = (64, 16, 20) if args.dataset == "mini" else (351, 97, 160)
    model = CAN(class_counts[0]).to(device)
    if args.mode == "smoke":
        support = torch.randn(1, 5, args.shots, 3, 84, 84, device=device)
        train_query = torch.randn(1, 30, 3, 84, 84, device=device)
        train_labels = torch.arange(5, device=device).repeat_interleave(6)[None]
        loss = model.training_loss(*model.encode(support, train_query),
                                   train_labels, train_labels, args.logit_scale)
        loss.backward()
        if not torch.isfinite(loss) or not torch.isfinite(model.fusion[0].weight.grad).all():
            raise RuntimeError("Nonfinite training loss or CAM gradients")
        with torch.inference_mode():
            model.eval()
            eval_query = torch.randn(1, 75, 3, 84, 84, device=device)
            predictions = model.predict(*model.encode(support, eval_query))
            if any(pred.shape != (1, 75) or not ((pred >= 0) & (pred < 5)).all()
                   for pred in predictions):
                raise RuntimeError("Unexpected CAN/CAN+T predictions")
        print(f"Smoke passed on {device}, loss={loss.item():.4f}")
        return
    if args.root is None:
        parser.error("--root must contain train, val and test class directories")

    def loader(split, epoch=0):
        training = split == "train"
        count = args.train_episodes if training else args.eval_episodes
        seed = args.seed + (epoch * count if training else 10_000_000 + 2_000_000 * (split == "test"))
        episodes = Episodes(args.root / split, count, args.shots, 6 if training else 15, seed, training)
        expected = class_counts[("train", "val", "test").index(split)]
        if len(episodes.groups) != expected:
            raise ValueError(f"{split}: expected {expected} classes, got {len(episodes.groups)}")
        return DataLoader(episodes, batch_size=args.batch_size, num_workers=args.workers,
                          pin_memory=device.type == "cuda")

    if args.mode == "eval":
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
        evaluate(model, loader("test"), device)
        return
    validation = loader("val")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    ema = None
    if args.ema_decay:
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay))
        ema.requires_grad_(False)
    warmup = min(5, max(0, args.epochs - 2))
    print(f"Training options: logit_scale={args.logit_scale:g}, "
          f"cosine_lr={args.cosine_lr}, ema_decay={args.ema_decay:g}", flush=True)
    best = -1.0
    for epoch in range(args.epochs):
        lr = (0.1 if epoch < 60 else 0.006 if epoch < 70 else 0.0012)
        if args.dataset == "tiered":
            lr = 0.1 * 0.1 ** (epoch // 20)
        if args.cosine_lr:
            if epoch < warmup:
                lr = 0.1 * (epoch + 1) / warmup
            else:
                progress = (epoch - warmup) / max(1, args.epochs - warmup - 1)
                lr = 0.0012 + (0.1 - 0.0012) * (1 + math.cos(math.pi * progress)) / 2
        optimizer.param_groups[0]["lr"] = lr
        model.train()
        running_loss = 0
        training = loader("train", epoch)
        for support, query, labels, global_labels in training:
            optimizer.zero_grad(set_to_none=True)
            features = model.encode(support.to(device), query.to(device))
            loss = model.training_loss(*features, labels.to(device), global_labels.to(device),
                                       args.logit_scale)
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update_parameters(model)
            running_loss += loss.item()
        print(f"Epoch {epoch + 1}/{args.epochs}, lr={lr:g}, loss={running_loss / len(training):.4f}",
              flush=True)
        evaluation_model = ema.module if ema is not None else model
        score = evaluate(evaluation_model, validation, device)
        if score > best:
            best = score
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(evaluation_model.state_dict(), args.checkpoint)


if __name__ == "__main__":
    main()
