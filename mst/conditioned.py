import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM

CONTEXT = 1024


class StyleConditionedAMT(nn.Module):
    def __init__(self, base="stanford-crfm/music-small-800k", style_dim=256, prefix_len=4,
                 lora_r=16, lora_alpha=32, lora_dropout=0.05, adapter_dir=None):
        super().__init__()
        self.config = dict(base=base, style_dim=style_dim, prefix_len=prefix_len,
                           lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
        lm = AutoModelForCausalLM.from_pretrained(base)
        if adapter_dir:
            self.lm = PeftModel.from_pretrained(lm, adapter_dir, is_trainable=True)
        else:
            self.lm = get_peft_model(lm, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                                    target_modules=["c_attn", "c_proj", "c_fc"],
                                                    fan_in_fan_out=True, task_type="CAUSAL_LM"))
        width = lm.config.n_embd
        self.prefix_len, self.width = prefix_len, width
        self.prefix = nn.Sequential(nn.Linear(style_dim, width), nn.GELU(), nn.Linear(width, prefix_len * width))
        self.null_style = nn.Parameter(torch.zeros(style_dim))

    @property
    def device(self):
        return self.null_style.device

    def embed(self, input_ids, style):
        tokens = self.lm.get_input_embeddings()(input_ids)
        prefix = self.prefix(style.to(tokens.dtype)).view(len(input_ids), self.prefix_len, self.width)
        return torch.cat([prefix, tokens], dim=1)

    def logits(self, input_ids, style):
        return self.lm(inputs_embeds=self.embed(input_ids, style)).logits[:, self.prefix_len:]

    def loss(self, input_ids, labels, style, style_dropout=0.0):
        if style_dropout > 0:
            drop = torch.rand(len(style), device=style.device) < style_dropout
            style = torch.where(drop[:, None], self.null_style.expand_as(style), style)
        logits = self.logits(input_ids, style)
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1),
                               ignore_index=-100)

    def save(self, out):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        self.lm.save_pretrained(out / "adapter")
        torch.save({"prefix": self.prefix.state_dict(), "null_style": self.null_style.detach().cpu()}, out / "prefix.pt")
        (out / "config.json").write_text(json.dumps(self.config, indent=2))

    @classmethod
    def load(cls, path, device="cpu"):
        path = Path(path)
        model = cls(**json.loads((path / "config.json").read_text()), adapter_dir=path / "adapter")
        state = torch.load(path / "prefix.pt", map_location="cpu")
        model.prefix.load_state_dict(state["prefix"])
        model.null_style.data.copy_(state["null_style"])
        return model.to(device).eval()


def is_conditioned(path):
    return (Path(path) / "prefix.pt").exists()


class PrefixedLM(nn.Module):
    def __init__(self, model, style):
        super().__init__()
        self.model = model
        self.style = model.null_style.detach()[None] if style is None else style.to(model.device)[None]

    @property
    def device(self):
        return self.model.device

    def forward(self, input_ids):
        budget = CONTEXT - self.model.prefix_len
        if input_ids.shape[1] > budget:
            drop = 3 * math.ceil((input_ids.shape[1] - budget) / 3)
            input_ids = torch.cat([input_ids[:, :1], input_ids[:, 1 + drop:]], dim=1)
        return SimpleNamespace(logits=self.model.logits(input_ids, self.style))
