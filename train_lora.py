#!/usr/bin/env python3
"""LoRA SFT do modelo local do Atomic no dataset "modo DeepSeek" (batching de tool calls).

Roda numa máquina com GPU (não nesta). Exemplo (QLoRA 4-bit, ~48 GB de VRAM):

    python train_lora.py \
        --model Qwen/Qwen4-35B-A3B \
        --data ~/.hermes/datasets/atomic_sft \
        --out ~/lora-atomic-batch \
        --epochs 3 --rank 16 --max-seq-len 16384 --load-4bit

Dependências: pip install torch transformers trl peft datasets accelerate bitsandbytes

O dataset (train.jsonl / val.jsonl) tem linhas {"messages": [...], "tools": [...]} no formato
chat + tool_calls OpenAI. Cada linha é renderizada com o chat template do modelo
(`apply_chat_template(messages, tools=tools)`) antes do treino.
"""

from __future__ import annotations

import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "data")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="repo HF dos pesos ORIGINAIS (não quantizados), ex.: Qwen/Qwen4-35B-A3B")
    ap.add_argument("--data", default=DEFAULT_DATA, help="diretório com train.jsonl / val.jsonl")
    ap.add_argument("--out", required=True, help="diretório de saída do adapter LoRA")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--load-4bit", action="store_true", help="QLoRA 4-bit (bitsandbytes)")
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def fmt(ex):
        text = tok.apply_chat_template(
            ex["messages"], tools=ex["tools"], tokenize=False, add_generation_prompt=False
        )
        return {"text": text}

    paths = {"train": os.path.join(args.data, "train.jsonl")}
    val_path = os.path.join(args.data, "val.jsonl")
    if os.path.exists(val_path) and os.path.getsize(val_path) > 0:
        paths["validation"] = val_path
    ds = load_dataset("json", data_files=paths)
    train_ds = ds["train"].map(fmt, remove_columns=ds["train"].column_names)
    eval_ds = ds["validation"].map(fmt, remove_columns=ds["validation"].column_names) if "validation" in ds else None
    print(f"dataset: {len(train_ds)} treino / {len(eval_ds) if eval_ds else 0} validação")

    model_kwargs = dict(trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto")
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)

    fields = SFTConfig.__dataclass_fields__
    cfg = dict(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        logging_steps=1,
        save_strategy="epoch",
        bf16=True,
        gradient_checkpointing=True,
        report_to="none",
        dataset_text_field="text",
    )
    cfg["max_length" if "max_length" in fields else "max_seq_length"] = args.max_seq_len

    trainer_kwargs = dict(
        model=model, args=SFTConfig(**cfg), train_dataset=train_ds, eval_dataset=eval_ds,
        peft_config=LoraConfig(
            r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM", target_modules="all-linear",
        ),
    )
    try:
        trainer = SFTTrainer(processing_class=tok, **trainer_kwargs)
    except TypeError:
        trainer = SFTTrainer(tokenizer=tok, **trainer_kwargs)
    trainer.train()
    trainer.save_model(args.out)
    print("Adapter LoRA salvo em", args.out)


if __name__ == "__main__":
    main()
