"""Optional supervised temporal CNN. Requires real synchronized ground truth."""
import csv
import json
from pathlib import Path
import numpy as np
from .dataset import load_pair, load_imu


def make_model():
    import torch.nn as nn
    class TrajectoryCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.network = nn.Sequential(nn.Conv1d(6, 32, 7, padding=3), nn.ReLU(),
                                         nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(),
                                         nn.Conv1d(64, 3, 1))
        def forward(self, x):
            return self.network(x)
    return TrajectoryCNN()


def split_sessions(dataset, validation_sessions):
    train, validation = [], []
    for folder in sorted(Path(dataset).iterdir()):
        if not folder.is_dir() or not (folder / 'trajectory.csv').exists():
            continue
        meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
        session = meta.get('session_id')
        if not session:
            raise ValueError(f'{folder}: metadata needs a nonempty session_id')
        (validation if session in validation_sessions else train).append(folder)
    if not train or not validation:
        raise ValueError('Need training samples and separate held-out validation sessions')
    return train, validation


def train(dataset, output, validation_sessions, epochs=50, hz=100., seed=7):
    import torch
    if epochs < 1:
        raise ValueError('Epochs must be positive')
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Model already exists: {output}')
    torch.manual_seed(seed)
    train_paths, val_paths = split_sessions(dataset, set(validation_sessions))
    training = [load_pair(p, hz) for p in train_paths]
    validation = [load_pair(p, hz) for p in val_paths]
    all_x = np.concatenate([sample[0] for sample in training])
    mean, scale = all_x.mean(axis=0), np.maximum(all_x.std(axis=0), 1e-6)
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)

    def tensors(sample):
        x, delta, pen, _ = sample
        return (torch.tensor(((x - mean) / scale).T[None], dtype=torch.float32),
                torch.tensor(delta.T[None], dtype=torch.float32),
                torch.tensor(pen[None], dtype=torch.float32))

    def loss_for(sample):
        x, delta, pen = tensors(sample)
        result = model(x)
        # First delta has no prior sample and is not a supervised displacement.
        return (torch.nn.functional.smooth_l1_loss(result[:, :2, 1:], delta[:, :, 1:]) +
                .1 * torch.nn.functional.binary_cross_entropy_with_logits(result[:, 2], pen))

    best, history = float('inf'), []
    output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        losses = []
        for sample in training:
            optimizer.zero_grad()
            loss = loss_for(sample)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            val = float(np.mean([float(loss_for(sample)) for sample in validation]))
        row = dict(epoch=epoch + 1, training_loss=float(np.mean(losses)), validation_loss=val)
        history.append(row)
        print(json.dumps(row), flush=True)
        if not np.isfinite(val):
            raise ValueError('Training diverged; check units and sensor values')
        if val < best:
            best = val
            torch.save(dict(state_dict=model.state_dict(), mean=mean.tolist(), scale=scale.tolist(),
                            hz=hz, units='mm_per_sample', seed=seed,
                            training_samples=[str(p) for p in train_paths],
                            validation_samples=[str(p) for p in val_paths]), output)
    output.with_suffix('.history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    return output


def predict(model_path, imu_path, output):
    import torch
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Prediction already exists: {output}')
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    model = make_model()
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    t, x = load_imu(imu_path)
    grid = np.arange(t[0], t[-1] + 1e-10, 1 / checkpoint['hz'])
    if len(grid) < 2:
        raise ValueError('Recording is too short at the model sampling rate')
    x = np.column_stack([np.interp(grid, t, x[:, i]) for i in range(6)])
    normalized = (x - checkpoint['mean']) / checkpoint['scale']
    with torch.no_grad():
        result = model(torch.tensor(normalized.T[None], dtype=torch.float32))[0].T.numpy()
    result[0, :2] = 0
    xy = np.cumsum(result[:, :2], axis=0)
    pen = 1 / (1 + np.exp(-np.clip(result[:, 2], -60, 60)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['timestamp_ns', 'x_mm', 'y_mm', 'pen_probability'])
        writer.writerows(zip(np.rint(grid * 1e9).astype(np.int64), xy[:, 0], xy[:, 1], pen))
    return output
