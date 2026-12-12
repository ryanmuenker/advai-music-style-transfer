import numpy as np
import pretty_midi
import torch
import torch.nn as nn
import torch.nn.functional as F

from mst.rolls import BAR, CHANNELS, WINDOW, length_steps, song_notes, window


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.GELU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.GELU(),
        nn.MaxPool2d(2),
    )


class StyleEncoder(nn.Module):
    def __init__(self, width=32, style_dim=256, proj_dim=128):
        super().__init__()
        self.config = dict(width=width, style_dim=style_dim, proj_dim=proj_dim)
        self.features = nn.Sequential(
            nn.Conv2d(len(CHANNELS), width, 4, stride=2, padding=1), nn.BatchNorm2d(width), nn.GELU(),
            block(width, width), block(width, 2 * width), block(2 * width, 4 * width), block(4 * width, 8 * width),
        )
        self.style = nn.Linear(8 * width, style_dim)
        self.head = nn.Sequential(nn.Linear(style_dim, style_dim), nn.GELU(), nn.Linear(style_dim, proj_dim))

    def forward(self, x):
        h = self.features(x).mean(dim=(2, 3))
        return self.style(h)

    def project(self, style):
        return F.normalize(self.head(style), dim=-1)


def contrastive_loss(z, labels, tau=0.1):
    sim = z @ z.T / tau
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    positives = (labels[:, None] == labels[None, :]) & ~eye
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -(log_prob * positives).sum(1).div(positives.sum(1).clamp(min=1)).mean()


def save(model, path, **meta):
    torch.save({"config": model.config, "state": model.state_dict(), **meta}, path)


def load(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = StyleEncoder(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state"])
    return model.eval(), ckpt


@torch.no_grad()
def reference_style(midi_path, model, device):
    notes = song_notes(pretty_midi.PrettyMIDI(str(midi_path)), pad_short=True)
    if notes is None:
        raise ValueError(f"{midi_path}: no beat grid or notes")
    starts = np.arange(0, max(1, length_steps(notes) - WINDOW + 1), 2 * BAR)
    best = max(starts, key=lambda s: int(((notes[:, 0] >= s) & (notes[:, 0] < s + WINDOW)).sum()))
    return model(torch.from_numpy(window(notes, int(best)))[None].to(device))[0]
