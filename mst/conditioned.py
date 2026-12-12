import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM

CONTEXT = 1024


class StyleConditionedAMT(nn.Module):
    def __init__(self, base="stanford-crfm/music-small-800k", style_dim=256,
                 lora_r=16, lora_alpha=32, lora_dropout=0.05, adapter_dir=None):
        super().__init__()
        self.config = dict(base=base, style_dim=style_dim, lora_r=lora_r, lora_alpha=lora_alpha,
                           lora_dropout=lora_dropout)
        lm = AutoModelForCausalLM.from_pretrained(base)
        if adapter_dir:
            self.lm = PeftModel.from_pretrained(lm, adapter_dir, is_trainable=True)
        else:
            self.lm = get_peft_model(lm, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                                    target_modules=["c_attn", "c_proj", "c_fc"],
                                                    fan_in_fan_out=True, task_type="CAUSAL_LM"))
        width = lm.config.n_embd
        self.style_proj = nn.Sequential(nn.LayerNorm(style_dim), nn.Linear(style_dim, width), nn.GELU(),
                                        nn.Linear(width, width))
        nn.init.zeros_(self.style_proj[-1].weight)
        nn.init.zeros_(self.style_proj[-1].bias)
        self.null_style = nn.Parameter(torch.zeros(style_dim))

    @property
    def device(self):
        return self.null_style.device

    def logits(self, input_ids, style):
        tokens = self.lm.get_input_embeddings()(input_ids)
        shift = self.style_proj(style.to(tokens.dtype))[:, None, :]
        return self.lm(inputs_embeds=tokens + shift).logits

    def loss(self, input_ids, labels, style, style_dropout=0.0):
        if style_dropout > 0:
            drop = torch.rand(len(style), device=style.device) < style_dropout
            style = torch.where(drop[:, None], self.null_style.expand_as(style), style)
        logits = self.logits(input_ids, style)
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1),
                               ignore_index=-100)

    def save(self, out, step=None):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        self.lm.save_pretrained(out / "adapter")
        torch.save({"style_proj": self.style_proj.state_dict(), "null_style": self.null_style.detach().cpu(),
                    "step": step}, out / "style.pt")
        (out / "config.json").write_text(json.dumps(self.config, indent=2))

    @classmethod
    def load(cls, path, device="cpu"):
        path = Path(path)
        model = cls(**json.loads((path / "config.json").read_text()), adapter_dir=path / "adapter")
        state = torch.load(path / "style.pt", map_location="cpu", weights_only=True)
        model.style_proj.load_state_dict(state["style_proj"])
        model.null_style.data.copy_(state["null_style"])
        return model.to(device).eval()


def is_conditioned(path):
    return (Path(path) / "style.pt").exists()


class StyledLM(nn.Module):
    def __init__(self, model, style=None):
        super().__init__()
        self.model = model
        self.style = model.null_style.detach() if style is None else style.to(model.device)

    @property
    def device(self):
        return self.model.device

    def forward(self, input_ids, **kwargs):
        tokens = self.model.lm.get_input_embeddings()(input_ids)
        shift = self.model.style_proj(self.style[None].to(tokens.dtype))
        return self.model.lm(inputs_embeds=tokens + shift, **kwargs)


def morph(style_a, style_b, start_ticks, end_ticks):
    def schedule(ticks):
        w = min(1.0, max(0.0, (ticks - start_ticks) / max(1, end_ticks - start_ticks)))
        return torch.lerp(style_a, style_b, w)
    return schedule
