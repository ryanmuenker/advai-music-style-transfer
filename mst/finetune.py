import argparse

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

from mst.transfer import BASE_MODEL


class TokenFile(Dataset):
    def __init__(self, path, limit=None):
        rows = []
        with open(path) as f:
            for line in f:
                if line.strip():
                    rows.append(np.array(line.split(), dtype=np.int32))
                if limit and len(rows) >= limit:
                    break
        if not rows:
            raise SystemExit(f"{path} has no sequences")
        self.rows = np.stack(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        ids = torch.from_numpy(self.rows[i].astype(np.int64))
        return {"input_ids": ids, "labels": ids}


def main():
    ap = argparse.ArgumentParser(description="Fine-tune the Anticipatory Music Transformer on one genre")
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--limit", type=int, help="cap number of sequences (smoke tests)")
    args = ap.parse_args()

    train = TokenFile(args.train, args.limit)
    valid = TokenFile(args.valid, args.limit and max(1, args.limit // 10))
    print(f"train {len(train)} seqs, valid {len(valid)} seqs")

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(args.base)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.out,
            max_steps=args.max_steps,
            per_device_train_batch_size=args.batch,
            per_device_eval_batch_size=args.batch,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            warmup_steps=min(100, args.max_steps // 10),
            lr_scheduler_type="cosine",
            weight_decay=0.1,
            bf16=bf16,
            fp16=cuda and not bf16,
            eval_strategy="steps",
            eval_steps=args.eval_every,
            save_strategy="steps",
            save_steps=args.eval_every,
            save_total_limit=1,
            load_best_model_at_end=True,
            logging_steps=max(1, min(50, args.eval_every)),
            report_to="none",
        ),
        train_dataset=train,
        eval_dataset=valid,
    )
    print("base model valid loss:", trainer.evaluate()["eval_loss"])
    trainer.train()
    print("fine-tuned valid loss:", trainer.evaluate()["eval_loss"])
    trainer.save_model(args.out)


if __name__ == "__main__":
    main()
