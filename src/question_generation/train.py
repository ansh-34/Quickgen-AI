"""Training Module for T5 Question Generation (Phase 2).

Implements fine-tuning of T5 on the SciQ question generation task:
- Cross-entropy loss with -100 label padding mask
- Automatic device detection (CUDA with mixed precision fp16 fallback to CPU)
- Dynamic batch padding via DataLoader to prevent GPU Out-Of-Memory (OOM)
- AdamW optimizer with linear warmup and learning rate decay
- Validation loss checkpointing: saves best model weights
- Comprehensive loss logging to JSON for auditability and visualization
- Built-in smoke test mode for fast local verification
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import argparse
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    T5ForConditionalGeneration,
    get_linear_schedule_with_warmup,
)
import yaml

from src.config import (
    CONFIGS_DIR,
    DEFAULT_BASE_MODEL,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    QUESTION_GEN_MODEL_DIR,
    get_logger,
)
from src.question_generation.data_preparation import (
    PreparedExample,
    QuestionDataPreparator,
)
from src.question_generation.model_loader import get_device, save_qg_model
from src.question_generation.tokenizer import QuestionTokenizer

logger = get_logger("Trainer")


@dataclass
class TrainingConfig:
    """Configuration schema for Question Generation fine-tuning."""

    model_name_or_path: str = DEFAULT_BASE_MODEL
    max_input_length: int = 512
    max_target_length: int = 64
    train_batch_size: int = 8
    eval_batch_size: int = 8
    learning_rate: float = 5e-4
    num_train_epochs: int = 3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    gradient_accumulation_steps: int = 2
    max_grad_norm: float = 1.0
    mixed_precision: str = "auto"
    seed: int = 42
    logging_steps: int = 20
    output_dir: str = str(QUESTION_GEN_MODEL_DIR)
    history_file: str = str(OUTPUTS_DIR / "training_history.json")
    is_smoke_test: bool = False
    smoke_train_samples: int = 40
    smoke_val_samples: int = 15

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "TrainingConfig":
        """Loads configuration from a YAML file."""
        path = Path(yaml_path).resolve()
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        model_cfg = raw.get("model", {})
        train_cfg = raw.get("training", {})
        log_cfg = raw.get("logging", {})
        path_cfg = raw.get("paths", {})
        smoke_cfg = raw.get("smoke_test", {})

        return cls(
            model_name_or_path=model_cfg.get("model_name_or_path", DEFAULT_BASE_MODEL),
            max_input_length=model_cfg.get("max_input_length", 512),
            max_target_length=model_cfg.get("max_target_length", 64),
            train_batch_size=train_cfg.get("train_batch_size", 8),
            eval_batch_size=train_cfg.get("eval_batch_size", 8),
            learning_rate=train_cfg.get("learning_rate", 5e-4),
            num_train_epochs=train_cfg.get("num_train_epochs", 3),
            weight_decay=train_cfg.get("weight_decay", 0.01),
            warmup_ratio=train_cfg.get("warmup_ratio", 0.05),
            gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 2),
            max_grad_norm=train_cfg.get("max_grad_norm", 1.0),
            mixed_precision=train_cfg.get("mixed_precision", "auto"),
            seed=train_cfg.get("seed", 42),
            logging_steps=log_cfg.get("logging_steps", 20),
            output_dir=path_cfg.get("output_dir", str(QUESTION_GEN_MODEL_DIR)),
            history_file=path_cfg.get("history_file", str(OUTPUTS_DIR / "training_history.json")),
            is_smoke_test=smoke_cfg.get("enabled", False),
            smoke_train_samples=smoke_cfg.get("max_train_samples", 40),
            smoke_val_samples=smoke_cfg.get("max_val_samples", 15),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Converts config to dictionary format."""
        return asdict(self)


class InMemoryQGDataset(Dataset):
    """PyTorch Dataset wrapper for pre-tokenized Question Generation records."""

    def __init__(self, tokenized_data: List[Dict[str, Any]]) -> None:
        self.data = tokenized_data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.data[idx]


class Seq2SeqDataCollator:
    """Dynamically pads input_ids, attention_mask, and labels to the batch maximum length.

    Avoids allocating memory for maximum sequence length (512/64) when batch sequences
    are significantly shorter, drastically reducing GPU VRAM consumption.
    """

    def __init__(self, pad_token_id: int, label_pad_token_id: int = -100) -> None:
        self.pad_token_id = pad_token_id
        self.label_pad_token_id = label_pad_token_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_input_len = max(len(item["input_ids"]) for item in batch)
        max_label_len = max(len(item["labels"]) for item in batch)

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for item in batch:
            input_ids = item["input_ids"]
            attn_mask = item["attention_mask"]
            labels = item["labels"]

            input_pad = [self.pad_token_id] * (max_input_len - len(input_ids))
            mask_pad = [0] * (max_input_len - len(attn_mask))
            label_pad = [self.label_pad_token_id] * (max_label_len - len(labels))

            batch_input_ids.append(input_ids + input_pad)
            batch_attention_mask.append(attn_mask + mask_pad)
            batch_labels.append(labels + label_pad)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


class QuestionGenerationTrainer:
    """Orchestrates fine-tuning, validation, checkpointing, and logging for T5."""

    def __init__(
        self,
        config: Optional[TrainingConfig] = None,
        model: Optional[T5ForConditionalGeneration] = None,
        tokenizer: Optional[QuestionTokenizer] = None,
    ) -> None:
        """Initializes the trainer.

        Args:
            config: Training configuration parameters.
            model: Optional pre-loaded T5 model instance.
            tokenizer: Optional pre-loaded QuestionTokenizer.
        """
        self.config = config or TrainingConfig()
        self._set_seed(self.config.seed)
        self.device = get_device()

        # Tokenizer setup
        self.tokenizer = tokenizer or QuestionTokenizer(
            model_name=self.config.model_name_or_path,
            max_input_length=self.config.max_input_length,
            max_target_length=self.config.max_target_length,
        )

        # Model setup
        if model is not None:
            self.model = model.to(self.device)
        else:
            logger.info("Initializing base T5 model '%s'...", self.config.model_name_or_path)
            try:
                self.model = T5ForConditionalGeneration.from_pretrained(
                    self.config.model_name_or_path,
                    local_files_only=True,
                ).to(self.device)
            except Exception:
                self.model = T5ForConditionalGeneration.from_pretrained(
                    self.config.model_name_or_path
                ).to(self.device)

        # Mixed precision setup
        self.use_amp = (
            self.device.type == "cuda"
            and (self.config.mixed_precision in ("auto", "fp16", "bf16"))
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        logger.info(
            "Trainer initialized on %s (Mixed precision AMP: %s).",
            self.device,
            self.use_amp,
        )

    @staticmethod
    def _set_seed(seed: int) -> None:
        """Sets random seeds for deterministic execution."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def prepare_dataloader(
        self,
        examples: List[PreparedExample],
        batch_size: int,
        shuffle: bool = True,
    ) -> DataLoader:
        """Converts raw prepared examples into a memory-efficient PyTorch DataLoader."""
        tokenized_items: List[Dict[str, Any]] = []

        for ex in examples:
            encoded_in = self.tokenizer.tokenizer(
                ex.source_text,
                max_length=self.config.max_input_length,
                truncation=True,
            )
            encoded_out = self.tokenizer.tokenizer(
                text_target=ex.target_text,
                max_length=self.config.max_target_length,
                truncation=True,
            )

            # Mask padding in labels with -100
            pad_id = self.tokenizer.pad_token_id
            clean_labels = [
                t if t != pad_id else -100 for t in encoded_out["input_ids"]
            ]

            tokenized_items.append({
                "input_ids": encoded_in["input_ids"],
                "attention_mask": encoded_in["attention_mask"],
                "labels": clean_labels,
            })

        dataset = InMemoryQGDataset(tokenized_items)
        collator = Seq2SeqDataCollator(pad_token_id=self.tokenizer.pad_token_id)

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collator,
            pin_memory=(self.device.type == "cuda"),
        )

    def evaluate_loss(self, val_loader: DataLoader) -> float:
        """Computes average cross-entropy loss over the validation split."""
        self.model.eval()
        total_loss = 0.0
        total_batches = 0

        with torch.inference_mode():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                if self.use_amp:
                    with torch.amp.autocast("cuda"):
                        outputs = self.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                        )
                else:
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )

                loss = outputs.loss
                if not torch.isnan(loss):
                    total_loss += loss.item()
                    total_batches += 1

        avg_loss = total_loss / max(total_batches, 1)
        return float(avg_loss)

    def train(
        self,
        train_examples: Optional[List[PreparedExample]] = None,
        val_examples: Optional[List[PreparedExample]] = None,
    ) -> Dict[str, Any]:
        """Runs the fine-tuning training loop with checkpointing and logging.

        Args:
            train_examples: Optional pre-loaded training examples list.
            val_examples: Optional pre-loaded validation examples list.

        Returns:
            Dictionary containing final training metrics and loss history.
        """
        # Load prepared data if not supplied
        data_prep = QuestionDataPreparator()
        if train_examples is None or val_examples is None:
            logger.info("Loading prepared SciQ dataset splits from disk...")
            raw_train = data_prep.load_prepared_split("train", as_dataset=False)
            raw_val = data_prep.load_prepared_split("validation", as_dataset=False)

            train_examples = [
                PreparedExample(**row.to_dict()) for _, row in raw_train.iterrows()
            ]
            val_examples = [
                PreparedExample(**row.to_dict()) for _, row in raw_val.iterrows()
            ]

        # Handle smoke test subsampling
        if self.config.is_smoke_test:
            logger.info(
                "SMOKE TEST MODE ENABLED: Truncating to %d train and %d val samples.",
                self.config.smoke_train_samples,
                self.config.smoke_val_samples,
            )
            train_examples = train_examples[: self.config.smoke_train_samples]
            val_examples = val_examples[: self.config.smoke_val_samples]

        train_loader = self.prepare_dataloader(
            train_examples,
            batch_size=self.config.train_batch_size,
            shuffle=True,
        )
        val_loader = self.prepare_dataloader(
            val_examples,
            batch_size=self.config.eval_batch_size,
            shuffle=False,
        )

        total_steps = (
            len(train_loader) // self.config.gradient_accumulation_steps
        ) * self.config.num_train_epochs
        warmup_steps = int(total_steps * self.config.warmup_ratio)

        # Optimizer & Scheduler
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [
                    p for n, p in self.model.named_parameters()
                    if not any(nd in n for nd in no_decay) and p.requires_grad
                ],
                "weight_decay": self.config.weight_decay,
            },
            {
                "params": [
                    p for n, p in self.model.named_parameters()
                    if any(nd in n for nd in no_decay) and p.requires_grad
                ],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters,
            lr=self.config.learning_rate,
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=max(total_steps, 1),
        )

        logger.info("==================================================")
        logger.info("Starting T5 Question Generation Training")
        logger.info("Train examples: %d | Val examples: %d", len(train_examples), len(val_examples))
        logger.info("Epochs: %d | Batch size: %d | LR: %s", self.config.num_train_epochs, self.config.train_batch_size, self.config.learning_rate)
        logger.info("Device: %s | Total Optimization Steps: %d", self.device, total_steps)
        logger.info("==================================================")

        history: Dict[str, Any] = {
            "config": self.config.to_dict(),
            "epochs": [],
            "step_loss": [],
            "best_val_loss": float("inf"),
            "best_epoch": 0,
            "training_time_seconds": 0.0,
        }

        best_val_loss = float("inf")
        start_time = time.time()
        global_step = 0

        for epoch in range(1, self.config.num_train_epochs + 1):
            epoch_start = time.time()
            self.model.train()
            running_loss = 0.0
            epoch_loss = 0.0
            accumulated_loss = 0.0
            optimizer.zero_grad()

            for step, batch in enumerate(train_loader, start=1):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                if self.use_amp:
                    with torch.amp.autocast("cuda"):
                        outputs = self.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                        )
                        loss = outputs.loss / self.config.gradient_accumulation_steps
                    self.scaler.scale(loss).backward()
                else:
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    loss = outputs.loss / self.config.gradient_accumulation_steps
                    loss.backward()

                running_loss += loss.item() * self.config.gradient_accumulation_steps
                epoch_loss += loss.item() * self.config.gradient_accumulation_steps

                # Optimizer step upon gradient accumulation boundary
                if step % self.config.gradient_accumulation_steps == 0 or step == len(train_loader):
                    if self.use_amp:
                        self.scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.config.max_grad_norm
                        )
                        self.scaler.step(optimizer)
                        self.scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.config.max_grad_norm
                        )
                        optimizer.step()

                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    if global_step % self.config.logging_steps == 0 or global_step == 1:
                        avg_step_loss = running_loss / self.config.logging_steps if global_step > 1 else running_loss
                        history["step_loss"].append({
                            "step": global_step,
                            "epoch": epoch,
                            "loss": round(avg_step_loss, 4),
                            "lr": float(scheduler.get_last_lr()[0]),
                        })
                        logger.info(
                            "Epoch %d/%d | Step %d/%d | Loss: %.4f | LR: %.2e",
                            epoch,
                            self.config.num_train_epochs,
                            global_step,
                            total_steps,
                            avg_step_loss,
                            scheduler.get_last_lr()[0],
                        )
                        running_loss = 0.0

            # End of epoch evaluation
            avg_train_loss = epoch_loss / len(train_loader)
            val_loss = self.evaluate_loss(val_loader)
            epoch_duration = time.time() - epoch_start

            epoch_record = {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "val_loss": round(val_loss, 4),
                "duration_seconds": round(epoch_duration, 2),
            }
            history["epochs"].append(epoch_record)

            logger.info(
                "--- Epoch %d Completed (%.2fs) | Train Loss: %.4f | Val Loss: %.4f ---",
                epoch,
                epoch_duration,
                avg_train_loss,
                val_loss,
            )

            # Checkpointing: Save best model weights
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                history["best_val_loss"] = round(best_val_loss, 4)
                history["best_epoch"] = epoch
                logger.info(
                    "New validation loss minimum (%.4f)! Saving best model checkpoint...",
                    best_val_loss,
                )
                save_qg_model(
                    model=self.model,
                    tokenizer=self.tokenizer.tokenizer,
                    output_dir=self.config.output_dir,
                    metrics={"best_val_loss": best_val_loss, "best_epoch": epoch},
                    extra_config=self.config.to_dict(),
                )

        total_training_time = time.time() - start_time
        history["training_time_seconds"] = round(total_training_time, 2)
        logger.info(
            "Training finished in %.2f seconds. Best validation loss: %.4f (Epoch %d).",
            total_training_time,
            best_val_loss,
            history["best_epoch"],
        )

        # Persist training history
        history_path = Path(self.config.history_file).resolve()
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        logger.info("Saved training history to %s", history_path)

        return history


def main() -> None:
    """CLI entrypoint for question generation training."""
    parser = argparse.ArgumentParser(
        description="QuizGen AI Phase 2: T5 Question Generation Training"
    )
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=str(CONFIGS_DIR / "training_config.yaml"),
        help="Path to training YAML configuration.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run quick smoke test on 40 samples to verify end-to-end execution.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override checkpoint output directory.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if config_path.exists():
        config = TrainingConfig.from_yaml(config_path)
    else:
        logger.warning("Config path %s not found. Using defaults.", config_path)
        config = TrainingConfig()

    if args.smoke_test:
        config.is_smoke_test = True
    if args.epochs is not None:
        config.num_train_epochs = args.epochs
    if args.batch_size is not None:
        config.train_batch_size = args.batch_size
        config.eval_batch_size = args.batch_size
    if args.lr is not None:
        config.learning_rate = args.lr
    if args.output_dir is not None:
        config.output_dir = args.output_dir

    trainer = QuestionGenerationTrainer(config=config)
    trainer.train()


if __name__ == "__main__":
    main()

