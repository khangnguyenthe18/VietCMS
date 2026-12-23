"""
Training loop for the multi-task PhoBERT moderation model.

- Weighted BCE (or focal loss) against class imbalance
- Thresholds tuned on the dev split after every epoch
- Early stopping on macro F1 over the ViHSD classes
- Mixed precision on GPU, gradient accumulation
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup
from transformers.trainer_pt_utils import LengthGroupedSampler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.multitask_phobert import MultiTaskLoss, MultiTaskPhoBERT
from training.metrics import tune_thresholds

logger = logging.getLogger(__name__)


class ModerationDataset(Dataset):
    """Comments that are preprocessed and tokenized once, padded per batch"""

    def __init__(
        self,
        texts: List[str],
        labels_multi: np.ndarray,  # [N, num_labels]
        severity_labels: np.ndarray,  # [N]
        tokenizer,
        preprocess: Callable[[str], Tuple[str, Dict]],
        max_length: int = 128
    ):
        processed = [preprocess(text)[0] for text in texts]
        self.input_ids = tokenizer(processed, max_length=max_length, truncation=True)['input_ids']
        self.labels_multi = labels_multi
        self.severity_labels = severity_labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> Dict:
        return {
            'input_ids': self.input_ids[idx],
            'labels_multi': self.labels_multi[idx],
            'severity_labels': self.severity_labels[idx]
        }


def make_collate(tokenizer) -> Callable[[List[Dict]], Dict[str, torch.Tensor]]:
    """Batch builder that pads to the longest comment in the batch"""

    def collate(items: List[Dict]) -> Dict[str, torch.Tensor]:
        batch = dict(tokenizer.pad(
            {'input_ids': [item['input_ids'] for item in items]},
            return_tensors='pt'
        ))
        batch['labels_multi'] = torch.tensor(np.stack([i['labels_multi'] for i in items]), dtype=torch.float)
        batch['severity_labels'] = torch.tensor([i['severity_labels'] for i in items], dtype=torch.float)
        return batch

    return collate


def predict_probs(model: MultiTaskPhoBERT, loader: DataLoader, device: str) -> np.ndarray:
    """Label probabilities [N, num_labels] in the order of the loader"""
    model.eval()
    chunks = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            outputs = model(
                input_ids=batch['input_ids'].to(device),
                attention_mask=batch['attention_mask'].to(device)
            )
            chunks.append(torch.sigmoid(outputs['multi_label_logits']).float().cpu().numpy())
    return np.vstack(chunks)


class ModerationTrainer:
    """Trainer for the multi-task moderation model"""

    def __init__(
        self,
        model: MultiTaskPhoBERT,
        tokenizer,
        train_dataset: ModerationDataset,
        val_dataset: ModerationDataset,
        checkpoint_config: Dict,
        output_dir: str = "./checkpoints",
        batch_size: int = 32,
        gradient_accumulation_steps: int = 1,
        learning_rate: float = 2e-5,
        num_epochs: int = 5,
        warmup_ratio: float = 0.1,
        max_grad_norm: float = 1.0,
        use_focal_loss: bool = False,
        focal_gamma: float = 2.0,
        class_weights: Optional[torch.Tensor] = None,
        early_stopping_patience: int = 2,
        seed: int = 42,
        device: str = 'cpu'
    ):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.checkpoint_config = checkpoint_config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.num_epochs = num_epochs
        self.max_grad_norm = max_grad_norm
        self.early_stopping_patience = early_stopping_patience
        self.device = device

        self.criterion = MultiTaskLoss(
            num_labels=model.num_labels,
            use_focal_loss=use_focal_loss,
            focal_gamma=focal_gamma,
            class_weights=class_weights.to(device) if class_weights is not None else None
        )
        self.val_severity = np.asarray(val_dataset.severity_labels)
        self._build_loaders(train_dataset, val_dataset, batch_size, seed)
        self._build_optimizer(learning_rate, warmup_ratio)

        self.best_f1 = -1.0
        self.history: List[Dict] = []

    def _build_loaders(self, train_dataset, val_dataset, batch_size: int, seed: int):
        collate = make_collate(self.tokenizer)
        # Comments of similar length share a batch, so little time goes to padding
        sampler = LengthGroupedSampler(
            batch_size,
            lengths=[len(ids) for ids in train_dataset.input_ids],
            generator=torch.Generator().manual_seed(seed)
        )
        self.train_loader = DataLoader(train_dataset, batch_size, sampler=sampler, collate_fn=collate)
        self.val_loader = DataLoader(val_dataset, batch_size * 2, shuffle=False, collate_fn=collate)

    def _build_optimizer(self, learning_rate: float, warmup_ratio: float):
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        steps_per_epoch = -(-len(self.train_loader) // self.gradient_accumulation_steps)
        total_steps = steps_per_epoch * self.num_epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(total_steps * warmup_ratio),
            num_training_steps=total_steps
        )
        self.use_amp = self.device.startswith('cuda')
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None

    def _batch_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        batch = {key: value.to(self.device) for key, value in batch.items()}
        with torch.autocast(device_type='cuda' if self.use_amp else 'cpu', enabled=self.use_amp):
            outputs = self.model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])
            loss, _ = self.criterion(
                outputs['multi_label_logits'], batch['labels_multi'],
                outputs['severity_logits'], batch['severity_labels']
            )
        return loss

    def _optimizer_step(self):
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()

    def train_epoch(self) -> float:
        """Train one epoch and return the mean loss"""
        self.model.train()
        total_loss, num_batches = 0.0, len(self.train_loader)
        progress = tqdm(self.train_loader, desc="Training")

        for step, batch in enumerate(progress, start=1):
            loss = self._batch_loss(batch)
            scaled = loss / self.gradient_accumulation_steps
            (self.scaler.scale(scaled) if self.scaler is not None else scaled).backward()
            if step % self.gradient_accumulation_steps == 0 or step == num_batches:
                self._optimizer_step()
            total_loss += loss.item()
            progress.set_postfix({'loss': total_loss / step}, refresh=False)

        return total_loss / num_batches

    def evaluate(self) -> Tuple[float, List[float]]:
        """Best dev macro F1 and the thresholds that reach it"""
        probs = predict_probs(self.model, self.val_loader, self.device)
        thresholds, f1 = tune_thresholds(self.val_severity, probs)
        return f1, thresholds

    def train(self) -> float:
        """Train until the last epoch or early stopping. Returns the best dev macro F1"""
        epochs_without_gain = 0
        for epoch in range(1, self.num_epochs + 1):
            train_loss = self.train_epoch()
            val_f1, thresholds = self.evaluate()
            self.history.append({
                'epoch': epoch, 'train_loss': train_loss,
                'dev_macro_f1': val_f1, 'thresholds': thresholds
            })
            logger.info(f"Epoch {epoch}: loss={train_loss:.4f} dev macro F1={val_f1:.4f} thresholds={thresholds}")
            self.save_history()

            if val_f1 > self.best_f1:
                self.best_f1, epochs_without_gain = val_f1, 0
                self.save_checkpoint('best_model', thresholds)
                continue
            epochs_without_gain += 1
            if epochs_without_gain >= self.early_stopping_patience:
                logger.info("Early stopping")
                break

        return self.best_f1

    def save_checkpoint(self, name: str, thresholds: List[float]):
        """Save the backbone, the tokenizer and task_heads.pt for the worker"""
        checkpoint_dir = self.output_dir / name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.model.phobert.save_pretrained(checkpoint_dir)
        self.tokenizer.save_pretrained(checkpoint_dir)

        torch.save({
            'multi_label_classifier': self.model.multi_label_classifier.state_dict(),
            'severity_regressor': self.model.severity_regressor.state_dict(),
            'span_detector': self.model.span_detector.state_dict() if self.model.use_span_detection else None,
            'config': {
                'num_labels': self.model.num_labels,
                'num_severity_levels': self.model.num_severity_levels,
                'use_span_detection': self.model.use_span_detection,
                'thresholds': thresholds,
                **self.checkpoint_config
            }
        }, checkpoint_dir / 'task_heads.pt')
        logger.info(f"Checkpoint saved to {checkpoint_dir}")

    def save_history(self):
        best = max(epoch['dev_macro_f1'] for epoch in self.history)
        history = {'best_dev_macro_f1': best, 'epochs': self.history}
        (self.output_dir / 'training_history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')


def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    """
    Weight of the positive class per label: sqrt(negatives / positives)

    The square root keeps rare labels from dominating the loss.
    """
    positives = labels.sum(axis=0)
    ratio = (len(labels) - positives) / np.maximum(positives, 1)
    return torch.tensor(np.where(positives > 0, np.sqrt(ratio), 1.0), dtype=torch.float)
