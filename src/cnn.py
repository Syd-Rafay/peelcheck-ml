"""Train only the MobileNetV2 head. Cache frozen features to avoid repeated CPU work."""
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms as T
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from preprocess import ROOT, prepare

NORMALIZE = T.Compose([T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])])
AUGMENT = T.Compose([T.RandomRotation(8, fill=(255, 255, 255)), T.RandomHorizontalFlip(),
                     T.ColorJitter(brightness=.1, contrast=.1, saturation=.1, hue=.008)])


def network(pretrained=False):
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.features.requires_grad_(False)
    model.classifier[1] = nn.Linear(model.last_channel, 3)
    return model.eval()


@torch.no_grad()
def encode(model, rows, wb, augment=False):
    batches = []
    for start in range(0, len(rows), 16):
        batch = []
        for path in rows.filepath.iloc[start:start+16]:
            image, _ = prepare(ROOT / path, wb)
            batch.append(NORMALIZE(AUGMENT(image) if augment else image))
        batches.append(model.features(torch.stack(batch)).mean((2, 3)))
    return torch.cat(batches)


def train(data, wb, smoke=False):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    model = network(pretrained=True)
    train_rows = data.query("source == 'public' and split == 'train'")
    val = data.query("source == 'public' and split == 'validation'")
    if smoke:
        train_rows = train_rows.groupby('label').head(2)
        val = val.groupby('label').head(1)
    # One original and one seeded augmented view per training image. Never augment validation.
    x = torch.cat([encode(model, train_rows, wb), encode(model, train_rows, wb, True)])
    y = torch.LongTensor(train_rows.label.tolist()).repeat(2)
    vx, vy = encode(model, val, wb), torch.LongTensor(val.label.tolist())
    loader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True)
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=.001)
    loss_fn = nn.CrossEntropyLoss()
    suffix = '_wb' if wb else ''
    history = []
    best, stale = -1, 0
    for epoch in range(1, 2 if smoke else 31):
        model.classifier.train()
        for batch, labels in loader:
            optimizer.zero_grad()
            loss_fn(model.classifier(batch), labels).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            a, b = model.classifier(x), model.classifier(vx)
            score = (b.argmax(1) == vy).float().mean().item()
            history.append([epoch, loss_fn(a, y).item(), loss_fn(b, vy).item(),
                            (a.argmax(1) == y).float().mean().item(), score])
        if score > best:
            best, stale = score, 0
            if not smoke:
                torch.save(model.state_dict(), ROOT / f'outputs/models/cnn{suffix}.pt')
        else:
            stale += 1
        if stale == 5:
            break
    print('smoke' if smoke else 'full', 'WB:', wb, 'epochs:', epoch, 'best validation:', best)
    if not smoke:
        import matplotlib.pyplot as plt
        log = pd.DataFrame(history, columns=['epoch','train_loss','val_loss','train_acc','val_acc']).set_index('epoch')
        log.to_csv(ROOT / f'outputs/curve{suffix}.csv')
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        log[['train_loss','val_loss']].plot(ax=axes[0])
        log[['train_acc','val_acc']].plot(ax=axes[1])
        fig.tight_layout()
        fig.savefig(ROOT / f'outputs/figures/curve{suffix}.png')
        plt.close(fig)


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.hub.set_dir(str(ROOT / 'data/processed/torch'))
    data = pd.read_csv(ROOT / 'data/dataset.csv')
    train(data, False, smoke=True)
    for wb in [False, True]:
        train(data, wb)