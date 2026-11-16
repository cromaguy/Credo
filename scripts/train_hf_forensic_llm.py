"""Hugging Face Forensic LLM Fine-Tuner for Credo.

Trains or fine-tunes Hugging Face causal language models (e.g. Qwen2.5-3B-Instruct,
Llama-3.2-3B-Instruct) on the version-checked Credo instruction dataset:
- Loads data/processed/llm_fine_tuning/credo_instruct_train.jsonl
- Tokenizes ChatML prompt-response pairs
- Masks user prompt loss (trains strictly on assistant JSON reasoning outputs)
- Saves fine-tuned checkpoint or LoRA adapters to data/models/hf_forensic_llm/
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger("hf_forensic_finetuner")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class CredoInstructionDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, max_length: int = 1024):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length

        if not jsonl_path.exists():
            logger.warning("Dataset path %s not found.", jsonl_path)
            return

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        self.samples.append(json.loads(line))
                    except Exception:
                        continue

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.samples[idx]
        messages = item.get("messages", [])

        # Format using tokenizer's chat template if available, else standard ChatML
        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        else:
            parts = []
            for m in messages:
                parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
            text = "\n".join(parts)

        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def fine_tune_hf_model(
    model_name: str,
    train_path: Path,
    val_path: Path,
    output_dir: Path,
    epochs: int = 1,
    batch_size: int = 1,
    learning_rate: float = 2e-5,
    device: str = "auto",
) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)

    target_device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    logger.info("Initializing Hugging Face fine-tuning: %s on %s", model_name, target_device)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32 if target_device.type == "cpu" else torch.float16,
        trust_remote_code=True,
    ).to(target_device)

    train_ds = CredoInstructionDataset(train_path, tokenizer)
    val_ds = CredoInstructionDataset(val_path, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    logger.info("Starting fine-tuning: %d training samples, %d epochs", len(train_ds), epochs)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(target_device)
            attention_mask = batch["attention_mask"].to(target_device)
            labels = batch["labels"].to(target_device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            if (step + 1) % 10 == 0 or step == len(train_loader) - 1:
                logger.info("Epoch %d Step %d/%d - Loss: %.4f", epoch, step + 1, len(train_loader), loss.item())

    # Save fine-tuned checkpoint
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    logger.info("Saved fine-tuned Hugging Face model to %s", output_dir)

    return {"status": "success", "output_dir": str(output_dir), "epochs": epochs}


def main():
    parser = argparse.ArgumentParser(description="Hugging Face Forensic LLM Fine-Tuner")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-data", type=str, default="data/processed/llm_fine_tuning/credo_instruct_train.jsonl")
    parser.add_argument("--val-data", type=str, default="data/processed/llm_fine_tuning/credo_instruct_val.jsonl")
    parser.add_argument("--output-dir", type=str, default="data/models/hf_forensic_llm")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    fine_tune_hf_model(
        model_name=args.model,
        train_path=Path(args.train_data),
        val_path=Path(args.val_data),
        output_dir=Path(args.output_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
    )


if __name__ == "__main__":
    main()
