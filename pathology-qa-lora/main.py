import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb
from dotenv import load_dotenv
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

@dataclass(frozen=True)
class DefaultSettings:
    model_name: str = "meta-llama/Llama-3.2-1B-Instruct"
    source_dataset: str = "dataset/dataset.csv"
    source_benchmark: str = "dataset/benchmark.csv"
    train_path: str = "dataset/train.csv"
    val_path: str = "dataset/val.csv"
    benchmark_path: str = "dataset/benchmark.csv"
    metrics_path: str = "saved_models/metrics.jsonl"
    best_checkpoint_dir: str = "saved_models/best_checkpoint"
    global_best_checkpoint_dir: str = "saved_models/global_best_checkpoint"
    global_best_info_path: str = "saved_models/global_best.json"
    eval_predictions_path: str = "saved_models/eval_predictions.csv"
    benchmark_output_path: str = "saved_models/benchmark_predictions.csv"
    training_curves_path: str = "saved_models/training_curves.png"
    wandb_project: str = "pathology-qa"
    config_path: str = "configs/default.toml"


DEFAULTS = DefaultSettings()
DATASET_COLUMNS = ["question_id", "question", "opa", "opb", "opc", "opd", "ans"]
BENCHMARK_COLUMNS = ["question_id", "question", "opa", "opb", "opc", "opd"]


def ensure_dirs() -> None:
    Path("dataset").mkdir(parents=True, exist_ok=True)
    Path("saved_models").mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, str]], columns: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def label_distribution(rows: List[Dict[str, str]], label_key: str = "ans") -> Dict[str, int]:
    return dict(Counter(row.get(label_key, "") for row in rows))


def stratified_train_val_split(
    rows: List[Dict[str, str]],
    test_size: float,
    seed: int,
    label_key: str = "ans",
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    if not rows:
        raise ValueError("Cannot split empty dataset.")

    labels = [row.get(label_key, "") for row in rows]
    if any(label == "" for label in labels):
        raise ValueError(f"Missing '{label_key}' in one or more rows; stratified split requires labels.")

    counts = Counter(labels)
    min_count = min(counts.values())
    if min_count < 2:
        raise ValueError(
            "Stratified split requires at least 2 samples per class. "
            f"Current distribution: {dict(counts)}"
        )

    train_rows, val_rows = train_test_split(
        rows,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )
    return train_rows, val_rows


def render_zero_shot_prompt(row: Dict[str, str]) -> str:
    return (
        "You are a pathology exam assistant. Choose exactly one option index from 0, 1, 2, 3.\n"
        "Only output a single digit: 0, 1, 2, or 3.\n\n"
        f"Question: {row['question']}\n"
        f"0: {row['opa']}\n"
        f"1: {row['opb']}\n"
        f"2: {row['opc']}\n"
        f"3: {row['opd']}\n\n"
        "Answer:"
    )


def render_few_shot_prompt(row: Dict[str, str]) -> str:
    return (
        "You are a pathology exam assistant. Return only one digit in {0,1,2,3}.\n\n"
        "Example:\n"
        "Question: RBC contains?\n"
        "0: Iron\n1: Folic acid\n2: Vitamin C\n3: Biotin\n"
        "Answer: 0\n\n"
        f"Question: {row['question']}\n"
        f"0: {row['opa']}\n"
        f"1: {row['opb']}\n"
        f"2: {row['opc']}\n"
        f"3: {row['opd']}\n\n"
        "Answer:"
    )


def render_cot_prompt(row: Dict[str, str]) -> str:
    return (
        "You are a pathology exam assistant. Think step by step internally, but output only one digit in {0,1,2,3}.\n\n"
        f"Question: {row['question']}\n"
        f"0: {row['opa']}\n"
        f"1: {row['opb']}\n"
        f"2: {row['opc']}\n"
        f"3: {row['opd']}\n\n"
        "Answer:"
    )


PROMPT_TEMPLATES = {
    "zero_shot": render_zero_shot_prompt,
    "few_shot": render_few_shot_prompt,
    "cot": render_cot_prompt,
}


def normalize_label(text: str) -> Optional[str]:
    if text is None:
        return None
    match = re.search(r"\b([0-3])\b", text.strip())
    if match:
        return match.group(1)
    return None


class QADataset(Dataset):
    def __init__(
        self,
        rows: List[Dict[str, str]],
        tokenizer,
        prompt_mode: str,
        max_length: int,
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.prompt_renderer = PROMPT_TEMPLATES[prompt_mode]
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.rows[idx]
        prompt = self.prompt_renderer(row)
        completion = f" {row['ans']}"

        prompt_ids = self.tokenizer(
            prompt,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
        )["input_ids"]

        full_ids = self.tokenizer(
            prompt + completion,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
        )["input_ids"]

        full_ids = full_ids + [self.tokenizer.eos_token_id]
        full_ids = full_ids[: self.max_length]

        labels = full_ids.copy()
        prompt_len = min(len(prompt_ids), len(labels))
        for i in range(prompt_len):
            labels[i] = -100

        attention_mask = [1] * len(full_ids)
        return {
            "input_ids": torch.tensor(full_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def collate_batch(tokenizer, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    input_ids = [f["input_ids"] for f in features]
    attention_mask = [f["attention_mask"] for f in features]
    labels = [f["labels"] for f in features]

    batch = tokenizer.pad(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        },
        padding=True,
        return_tensors="pt",
    )

    max_len = batch["input_ids"].shape[1]
    padded_labels = torch.full((len(labels), max_len), -100, dtype=torch.long)
    for i, label in enumerate(labels):
        padded_labels[i, : label.shape[0]] = label

    batch["labels"] = padded_labels
    return batch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def copy_if_needed(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Missing source file: {src}")
    if src.resolve() == dst.resolve():
        return
    if not dst.exists():
        shutil.copy2(src, dst)


def prepare_data(args: argparse.Namespace) -> None:
    ensure_dirs()
    raw_src = Path(args.source_dataset)
    benchmark_src = Path(args.source_benchmark)
    raw_dst = Path("dataset/raw_train.csv")
    benchmark_dst = Path("dataset/benchmark.csv")

    if args.overwrite_raw:
        if raw_src.resolve() != raw_dst.resolve():
            shutil.copy2(raw_src, raw_dst)
        if benchmark_src.resolve() != benchmark_dst.resolve():
            shutil.copy2(benchmark_src, benchmark_dst)
    else:
        copy_if_needed(raw_src, raw_dst)
        copy_if_needed(benchmark_src, benchmark_dst)

    rows = read_csv(raw_dst)
    train_rows, val_rows = stratified_train_val_split(rows, test_size=0.1, seed=args.seed, label_key="ans")

    write_csv(Path("dataset/train.csv"), train_rows, DATASET_COLUMNS)
    write_csv(Path("dataset/val.csv"), val_rows, DATASET_COLUMNS)

    print(f"Prepared data splits with seed={args.seed}")
    print(f"train={len(train_rows)} val={len(val_rows)}")
    print(f"train_label_distribution={label_distribution(train_rows)}")
    print(f"val_label_distribution={label_distribution(val_rows)}")


def build_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model_name: str, use_lora: bool) -> torch.nn.Module:
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    device_map = "auto" if torch.cuda.is_available() else None

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device_map,
    )

    if use_lora:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            bias="none",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    return model


def next_token_fallback_label(model, tokenizer, prompt: str) -> str:
    enc = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        logits = model(**enc).logits[0, -1]

    label_scores: Dict[str, float] = {}
    for label in ["0", "1", "2", "3"]:
        ids = tokenizer(label, add_special_tokens=False)["input_ids"]
        if not ids:
            continue
        label_scores[label] = logits[ids[0]].item()

    if not label_scores:
        return "0"
    return max(label_scores, key=label_scores.get)


def predict_single_label(model, tokenizer, prompt: str, max_new_tokens: int = 4) -> str:
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    input_len = inputs["input_ids"].shape[1]
    new_tokens = outputs[0][input_len:]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
    parsed = normalize_label(decoded)
    if parsed is not None:
        return parsed
    return next_token_fallback_label(model, tokenizer, prompt)


def evaluate_rows(
    model,
    tokenizer,
    rows: List[Dict[str, str]],
    prompt_mode: str,
    max_samples: Optional[int] = None,
) -> Tuple[float, List[Dict[str, str]]]:
    renderer = PROMPT_TEMPLATES[prompt_mode]
    subset = rows if max_samples is None else rows[:max_samples]

    correct = 0
    preds: List[Dict[str, str]] = []

    for row in subset:
        pred = predict_single_label(model, tokenizer, renderer(row))
        is_correct = int(pred == row.get("ans")) if "ans" in row else -1
        if is_correct == 1:
            correct += 1
        preds.append(
            {
                "question_id": row["question_id"],
                "ans": pred,
                "gold": row.get("ans", ""),
                "correct": str(is_correct) if "ans" in row else "",
            }
        )

    accuracy = correct / len(subset) if subset and "ans" in subset[0] else 0.0
    return accuracy, preds


def compute_loss(model, loader, device) -> float:
    model.eval()
    losses: List[float] = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            losses.append(out.loss.item())
    return float(np.mean(losses)) if losses else 0.0


def append_metrics(path: Path, row: Dict[str, float]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def load_global_best_accuracy(info_path: Path) -> float:
    if not info_path.exists():
        return -1.0
    try:
        with info_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        value = data.get("best_val_accuracy")
        return float(value) if value is not None else -1.0
    except (json.JSONDecodeError, OSError, TypeError, ValueError):
        return -1.0


def read_global_best_info(info_path: Path) -> Dict[str, Any]:
    if not info_path.exists():
        return {}
    try:
        with info_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def resolve_inference_target(
    checkpoint_dir: str,
    prompt_mode: str,
    checkpoint_default: Optional[str],
    prompt_default: Optional[str],
    global_best_info_path: str,
    prefer_global_best: bool,
) -> Tuple[Path, str]:
    resolved_checkpoint = Path(checkpoint_dir)
    resolved_prompt = prompt_mode

    if not prefer_global_best:
        return resolved_checkpoint, resolved_prompt

    info = read_global_best_info(Path(global_best_info_path))
    if not info:
        return resolved_checkpoint, resolved_prompt

    if checkpoint_default is not None and checkpoint_dir == checkpoint_default:
        info_checkpoint = info.get("checkpoint_dir")
        if isinstance(info_checkpoint, str) and info_checkpoint.strip():
            resolved_checkpoint = Path(info_checkpoint)

    if prompt_default is not None and prompt_mode == prompt_default:
        info_prompt = info.get("prompt_mode")
        if isinstance(info_prompt, str) and info_prompt in PROMPT_TEMPLATES:
            resolved_prompt = info_prompt

    return resolved_checkpoint, resolved_prompt


def save_global_best_info(
    info_path: Path,
    val_accuracy: float,
    epoch: int,
    run_id: str,
    checkpoint_dir: Path,
    prompt_mode: str,
    seed: int,
) -> None:
    info_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "best_val_accuracy": round(float(val_accuracy), 6),
        "best_epoch": int(epoch),
        "run_id": run_id,
        "checkpoint_dir": str(checkpoint_dir),
        "prompt_mode": prompt_mode,
        "seed": int(seed),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with info_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def start_wandb_run(
    project: Optional[str],
    run_name: Optional[str],
    mode: str,
    config: Dict[str, Any],
):
    if mode == "disabled" or not project:
        return None

    init_kwargs: Dict[str, Any] = {"project": project, "config": config}
    if run_name:
        init_kwargs["name"] = run_name
    if mode in {"online", "offline"}:
        init_kwargs["mode"] = mode

    return wandb.init(**init_kwargs)


def resolve_wandb_mode(requested_mode: str) -> str:
    valid_modes = {"online", "offline", "disabled"}
    if requested_mode in valid_modes:
        return requested_mode

    env_mode = os.getenv("WANDB_MODE", "").strip().lower()
    if env_mode in valid_modes:
        return env_mode

    if os.getenv("WANDB_API_KEY") or os.getenv("WANDB_PROJECT"):
        return "online"
    return "disabled"


def load_toml_config(config_path: str) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        if path == Path(DEFAULTS.config_path):
            return {}
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("rb") as f:
        data = tomllib.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a table: {path}")
    return data


def cfg_get(config: Dict[str, Any], section: str, key: str, fallback: Any) -> Any:
    section_data = config.get(section, {})
    if isinstance(section_data, dict) and key in section_data:
        return section_data[key]
    return fallback


def load_adapter_if_exists(base_model_name: str, checkpoint_dir: Path):
    model = load_model(base_model_name, use_lora=False)
    adapter_config = checkpoint_dir / "adapter_config.json"
    if adapter_config.exists():
        model = PeftModel.from_pretrained(model, str(checkpoint_dir))
    return model


def train_baseline(args: argparse.Namespace) -> None:
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    ensure_dirs()
    set_seed(args.seed)

    train_rows = read_csv(Path(args.train_path))
    val_rows = read_csv(Path(args.val_path))

    tokenizer = build_tokenizer(args.model_name)
    model = load_model(args.model_name, use_lora=True)

    train_dataset = QADataset(train_rows, tokenizer, args.prompt_mode, args.max_length)
    val_dataset = QADataset(val_rows, tokenizer, args.prompt_mode, args.max_length)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda x: collate_batch(tokenizer, x),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda x: collate_batch(tokenizer, x),
    )

    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    metrics_path = Path(args.metrics_path)
    if args.reset_metrics and metrics_path.exists():
        metrics_path.unlink()

    wandb_project = (
        args.wandb_project
        or os.getenv("WANDB_PROJECT")
        or args.wandb_project_default
        or DEFAULTS.wandb_project
    )
    wandb_mode = resolve_wandb_mode(args.wandb_mode)
    wandb_config = {
        "model_name": args.model_name,
        "prompt_mode": args.prompt_mode,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "seed": args.seed,
        "eval_max_samples": args.eval_max_samples,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
    }
    wandb_run = start_wandb_run(
        wandb_project,
        args.wandb_run_name,
        wandb_mode,
        wandb_config,
    )

    best_val_acc = -1.0
    best_dir = Path(args.best_checkpoint_dir)
    best_dir.mkdir(parents=True, exist_ok=True)
    global_best_dir = Path(args.global_best_checkpoint_dir)
    global_best_dir.mkdir(parents=True, exist_ok=True)
    global_best_info_path = Path(args.global_best_info_path)
    global_best_val_acc = load_global_best_accuracy(global_best_info_path)
    run_id = wandb_run.id if wandb_run is not None else f"local-{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_losses: List[float] = []

            for batch in train_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch)
                loss = out.loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                train_losses.append(loss.item())

            train_loss = float(np.mean(train_losses)) if train_losses else 0.0
            val_loss = compute_loss(model, val_loader, device)

            val_eval_rows = val_rows
            if args.eval_max_samples is not None and args.eval_max_samples > 0:
                val_eval_rows = val_rows[: args.eval_max_samples]

            val_acc, _ = evaluate_rows(model, tokenizer, val_eval_rows, args.prompt_mode)

            metric_row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_accuracy": round(val_acc, 6),
            }
            append_metrics(metrics_path, metric_row)
            print(json.dumps(metric_row))

            if wandb_run is not None:
                wandb_run.log(metric_row, step=epoch)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                model.save_pretrained(str(best_dir))
                tokenizer.save_pretrained(str(best_dir))
                print(f"Saved best checkpoint to {best_dir} (val_acc={val_acc:.4f})")
                if wandb_run is not None:
                    wandb_run.summary["best_val_accuracy"] = best_val_acc
                    wandb_run.summary["best_epoch"] = epoch

            if val_acc > global_best_val_acc:
                global_best_val_acc = val_acc
                model.save_pretrained(str(global_best_dir))
                tokenizer.save_pretrained(str(global_best_dir))
                save_global_best_info(
                    global_best_info_path,
                    val_accuracy=global_best_val_acc,
                    epoch=epoch,
                    run_id=run_id,
                    checkpoint_dir=global_best_dir,
                    prompt_mode=args.prompt_mode,
                    seed=args.seed,
                )
                print(f"Updated GLOBAL best checkpoint at {global_best_dir} (val_acc={global_best_val_acc:.4f})")
                if wandb_run is not None:
                    wandb_run.summary["global_best_val_accuracy"] = global_best_val_acc
    finally:
        if wandb_run is not None:
            wandb_run.finish()


def evaluate(args: argparse.Namespace) -> None:
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    checkpoint_dir, prompt_mode = resolve_inference_target(
        checkpoint_dir=args.checkpoint_dir,
        prompt_mode=args.prompt_mode,
        checkpoint_default=getattr(args, "checkpoint_dir_default", None),
        prompt_default=getattr(args, "prompt_mode_default", None),
        global_best_info_path=args.global_best_info_path,
        prefer_global_best=args.prefer_global_best,
    )

    rows = read_csv(Path(args.data_path))
    tokenizer = build_tokenizer(args.model_name)
    model = load_adapter_if_exists(args.model_name, checkpoint_dir)

    accuracy, preds = evaluate_rows(
        model,
        tokenizer,
        rows,
        prompt_mode,
        max_samples=args.max_samples,
    )

    print(f"using checkpoint_dir={checkpoint_dir} prompt_mode={prompt_mode}")
    print(f"accuracy={accuracy:.6f} on {len(preds)} samples")

    if args.save_predictions:
        out_path = Path(args.save_predictions)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_csv(out_path, preds, ["question_id", "ans", "gold", "correct"])
        print(f"Saved predictions to {out_path}")


def predict_benchmark(args: argparse.Namespace) -> None:
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    checkpoint_dir, prompt_mode = resolve_inference_target(
        checkpoint_dir=args.checkpoint_dir,
        prompt_mode=args.prompt_mode,
        checkpoint_default=getattr(args, "checkpoint_dir_default", None),
        prompt_default=getattr(args, "prompt_mode_default", None),
        global_best_info_path=args.global_best_info_path,
        prefer_global_best=args.prefer_global_best,
    )

    rows = read_csv(Path(args.benchmark_path))
    tokenizer = build_tokenizer(args.model_name)
    model = load_adapter_if_exists(args.model_name, checkpoint_dir)

    renderer = PROMPT_TEMPLATES[prompt_mode]
    preds = []
    for row in rows:
        pred = predict_single_label(model, tokenizer, renderer(row))
        preds.append({"question_id": row["question_id"], "ans": pred})

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out_path, preds, ["question_id", "ans"])
    print(f"using checkpoint_dir={checkpoint_dir} prompt_mode={prompt_mode}")
    print(f"Saved benchmark predictions: {out_path} rows={len(preds)}")


def plot_metrics(args: argparse.Namespace) -> None:
    metrics_path = Path(args.metrics_path)
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")

    rows = []
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        raise RuntimeError("No metrics rows found.")

    epochs = [r["epoch"] for r in rows]
    train_loss = [r["train_loss"] for r in rows]
    val_loss = [r["val_loss"] for r in rows]
    val_acc = [r["val_accuracy"] for r in rows]

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_loss, marker="o", label="train_loss")
    plt.plot(epochs, val_loss, marker="o", label="val_loss")
    plt.plot(epochs, val_acc, marker="o", label="val_accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("Training / Validation Metrics")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    print(f"Saved plot to {out_path}")


def build_parser(config: Dict[str, Any], config_path_default: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pathology multiple-choice QA: LoRA fine-tuning pipeline")
    parser.add_argument(
        "--config",
        default=config_path_default,
        help="Path to TOML config file with command defaults",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare-data", help="Copy raw files and generate a stratified 90/10 train/val split")
    prep.add_argument(
        "--source-dataset",
        default=cfg_get(config, "prepare_data", "source_dataset", DEFAULTS.source_dataset),
    )
    prep.add_argument(
        "--source-benchmark",
        default=cfg_get(config, "prepare_data", "source_benchmark", DEFAULTS.source_benchmark),
    )
    prep.add_argument("--seed", type=int, default=cfg_get(config, "prepare_data", "seed", 42))
    prep.add_argument("--overwrite-raw", action="store_true")
    prep.set_defaults(func=prepare_data)

    train = sub.add_parser("train-baseline", help="Train LoRA baseline and log epoch metrics")
    train.add_argument(
        "--model-name",
        default=cfg_get(config, "train_baseline", "model_name", DEFAULTS.model_name),
    )
    train.add_argument(
        "--prompt-mode",
        choices=list(PROMPT_TEMPLATES.keys()),
        default=cfg_get(config, "train_baseline", "prompt_mode", "zero_shot"),
    )
    train.add_argument(
        "--train-path",
        default=cfg_get(config, "train_baseline", "train_path", DEFAULTS.train_path),
    )
    train.add_argument(
        "--val-path",
        default=cfg_get(config, "train_baseline", "val_path", DEFAULTS.val_path),
    )
    train.add_argument("--epochs", type=int, default=cfg_get(config, "train_baseline", "epochs", 1))
    train.add_argument(
        "--batch-size",
        type=int,
        default=cfg_get(config, "train_baseline", "batch_size", 2),
    )
    train.add_argument(
        "--learning-rate",
        type=float,
        default=cfg_get(config, "train_baseline", "learning_rate", 2e-4),
    )
    train.add_argument(
        "--max-length",
        type=int,
        default=cfg_get(config, "train_baseline", "max_length", 384),
    )
    train.add_argument("--seed", type=int, default=cfg_get(config, "train_baseline", "seed", 42))
    train.add_argument(
        "--eval-max-samples",
        type=int,
        default=cfg_get(config, "train_baseline", "eval_max_samples", 200),
    )
    train.add_argument(
        "--metrics-path",
        default=cfg_get(config, "train_baseline", "metrics_path", DEFAULTS.metrics_path),
    )
    train.add_argument(
        "--best-checkpoint-dir",
        default=cfg_get(config, "train_baseline", "best_checkpoint_dir", DEFAULTS.best_checkpoint_dir),
    )
    train.add_argument(
        "--global-best-checkpoint-dir",
        default=cfg_get(
            config,
            "train_baseline",
            "global_best_checkpoint_dir",
            DEFAULTS.global_best_checkpoint_dir,
        ),
    )
    train.add_argument(
        "--global-best-info-path",
        default=cfg_get(
            config,
            "train_baseline",
            "global_best_info_path",
            DEFAULTS.global_best_info_path,
        ),
    )
    train.add_argument("--reset-metrics", action="store_true")
    train.add_argument(
        "--wandb-project",
        default=None,
        help="Weights & Biases project name (CLI > env WANDB_PROJECT > config/default)",
    )
    train.add_argument(
        "--wandb-run-name",
        default=cfg_get(config, "train_baseline", "wandb_run_name", None),
        help="Optional run name shown in the W&B dashboard",
    )
    train.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled", "auto"],
        default=cfg_get(config, "train_baseline", "wandb_mode", "auto"),
        help="W&B mode: auto (default), online, offline, or disabled",
    )
    train.set_defaults(
        func=train_baseline,
        wandb_project_default=cfg_get(config, "train_baseline", "wandb_project", DEFAULTS.wandb_project),
    )

    eva = sub.add_parser("evaluate", help="Evaluate accuracy on a labeled split")
    eva.add_argument(
        "--model-name",
        default=cfg_get(config, "evaluate", "model_name", DEFAULTS.model_name),
    )
    eval_prompt_default = cfg_get(config, "evaluate", "prompt_mode", "zero_shot")
    eval_checkpoint_default = cfg_get(
        config,
        "evaluate",
        "checkpoint_dir",
        DEFAULTS.global_best_checkpoint_dir,
    )
    eva.add_argument(
        "--prompt-mode",
        choices=list(PROMPT_TEMPLATES.keys()),
        default=eval_prompt_default,
    )
    eva.add_argument("--data-path", default=cfg_get(config, "evaluate", "data_path", DEFAULTS.val_path))
    eva.add_argument(
        "--checkpoint-dir",
        default=eval_checkpoint_default,
    )
    eva.add_argument("--max-samples", type=int, default=None)
    eva.add_argument(
        "--global-best-info-path",
        default=cfg_get(
            config,
            "evaluate",
            "global_best_info_path",
            DEFAULTS.global_best_info_path,
        ),
    )
    eva.add_argument(
        "--prefer-global-best",
        action=argparse.BooleanOptionalAction,
        default=cfg_get(config, "evaluate", "prefer_global_best", True),
        help="If enabled, use global_best.json values when command defaults are unchanged.",
    )
    eva.add_argument(
        "--save-predictions",
        default=cfg_get(config, "evaluate", "save_predictions", DEFAULTS.eval_predictions_path),
    )
    eva.set_defaults(
        func=evaluate,
        checkpoint_dir_default=eval_checkpoint_default,
        prompt_mode_default=eval_prompt_default,
    )

    pred = sub.add_parser("predict-benchmark", help="Generate Kaggle benchmark predictions")
    pred.add_argument(
        "--model-name",
        default=cfg_get(config, "predict_benchmark", "model_name", DEFAULTS.model_name),
    )
    pred_prompt_default = cfg_get(config, "predict_benchmark", "prompt_mode", "zero_shot")
    pred_checkpoint_default = cfg_get(
        config,
        "predict_benchmark",
        "checkpoint_dir",
        DEFAULTS.global_best_checkpoint_dir,
    )
    pred.add_argument(
        "--prompt-mode",
        choices=list(PROMPT_TEMPLATES.keys()),
        default=pred_prompt_default,
    )
    pred.add_argument(
        "--benchmark-path",
        default=cfg_get(config, "predict_benchmark", "benchmark_path", DEFAULTS.benchmark_path),
    )
    pred.add_argument(
        "--checkpoint-dir",
        default=pred_checkpoint_default,
    )
    pred.add_argument(
        "--global-best-info-path",
        default=cfg_get(
            config,
            "predict_benchmark",
            "global_best_info_path",
            DEFAULTS.global_best_info_path,
        ),
    )
    pred.add_argument(
        "--prefer-global-best",
        action=argparse.BooleanOptionalAction,
        default=cfg_get(config, "predict_benchmark", "prefer_global_best", True),
        help="If enabled, use global_best.json values when command defaults are unchanged.",
    )
    pred.add_argument(
        "--output-path",
        default=cfg_get(config, "predict_benchmark", "output_path", DEFAULTS.benchmark_output_path),
    )
    pred.set_defaults(
        func=predict_benchmark,
        checkpoint_dir_default=pred_checkpoint_default,
        prompt_mode_default=pred_prompt_default,
    )

    plt_cmd = sub.add_parser("plot-metrics", help="Plot train/val metrics from JSONL")
    plt_cmd.add_argument(
        "--metrics-path",
        default=cfg_get(config, "plot_metrics", "metrics_path", DEFAULTS.metrics_path),
    )
    plt_cmd.add_argument(
        "--output-path",
        default=cfg_get(config, "plot_metrics", "output_path", DEFAULTS.training_curves_path),
    )
    plt_cmd.set_defaults(func=plot_metrics)

    return parser


def main() -> None:
    load_dotenv()
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=DEFAULTS.config_path)
    config_args, _ = config_parser.parse_known_args(sys.argv[1:])

    config_data = load_toml_config(config_args.config)
    parser = build_parser(config_data, config_args.config)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

