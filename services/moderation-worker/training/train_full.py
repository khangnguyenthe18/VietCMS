"""
Train the moderation model on the official ViHSD splits.

The test split is only read to remove its duplicates from the training side.
Scores on it come from training/evaluate.py.

Usage:
    python training/train_full.py --data-dir ./datasets --output-dir ./checkpoints
"""

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoTokenizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset_loader import DatasetLoader
from data.splits import drop_split_overlap
from models.multitask_phobert import MultiTaskPhoBERT
from nlp.preprocessing_advanced import PREPROCESSORS
from nlp.taxonomy import MODEL_LABELS
from training.trainer import ModerationDataset, ModerationTrainer, compute_class_weights

logger = logging.getLogger(__name__)

LABEL_NAMES = [label.value for label in MODEL_LABELS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PhoBERT on ViHSD for the moderation worker")
    parser.add_argument('--data-dir', default='./datasets', help='Directory that contains ViHSD/')
    parser.add_argument('--output-dir', default='./checkpoints', help='Output directory')
    parser.add_argument('--model-name', default='vinai/phobert-base-v2', help='PhoBERT name or path')
    parser.add_argument('--preprocessing', choices=sorted(PREPROCESSORS), default='light')
    parser.add_argument('--max-length', type=int, default=128, help='Maximum number of tokens')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--gradient-accumulation', type=int, default=1)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--warmup-ratio', type=float, default=0.1)
    parser.add_argument('--early-stopping-patience', type=int, default=2)
    parser.add_argument('--use-focal-loss', action='store_true', help='Focal loss instead of weighted BCE')
    parser.add_argument('--focal-gamma', type=float, default=2.0)
    parser.add_argument('--no-class-weights', action='store_true')
    parser.add_argument('--random-seed', type=int, default=42)
    parser.add_argument('--limit', type=int, default=None, help='Rows per split, for a quick check of the script')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_splits(args: argparse.Namespace) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Official train and dev splits without duplicates of dev or test"""
    loader = DatasetLoader(args.data_dir)
    train, dev, test = (loader.load_vihsd_split(split) for split in ('train', 'dev', 'test'))
    report = {'official_rows': {'train': len(train), 'dev': len(dev), 'test': len(test)}}

    train, dev, removed = drop_split_overlap(train, dev, test)
    report.update(removed, used_rows={'train': len(train), 'dev': len(dev)})

    if args.limit:
        train = train.sample(min(args.limit, len(train)), random_state=args.random_seed)
        dev = dev.sample(min(args.limit, len(dev)), random_state=args.random_seed)
    return train, dev, report


def build_dataset(data: pd.DataFrame, tokenizer, args: argparse.Namespace) -> ModerationDataset:
    return ModerationDataset(
        texts=data['text'].tolist(),
        labels_multi=data[LABEL_NAMES].to_numpy(),
        severity_labels=data['severity'].to_numpy(),
        tokenizer=tokenizer,
        preprocess=PREPROCESSORS[args.preprocessing],
        max_length=args.max_length
    )


def build_trainer(train: pd.DataFrame, dev: pd.DataFrame, args: argparse.Namespace) -> ModerationTrainer:
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = MultiTaskPhoBERT(args.model_name, num_labels=len(LABEL_NAMES), use_span_detection=False)
    weights = None if args.no_class_weights else compute_class_weights(train[LABEL_NAMES].to_numpy())

    return ModerationTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=build_dataset(train, tokenizer, args),
        val_dataset=build_dataset(dev, tokenizer, args),
        checkpoint_config={
            'label_names': LABEL_NAMES,
            'label_severity': {'toxicity': 1, 'hate': 2},
            'preprocessing': args.preprocessing,
            'max_length': args.max_length,
            'dataset': 'ViHSD',
            'seed': args.random_seed
        },
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        num_epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        use_focal_loss=args.use_focal_loss,
        focal_gamma=args.focal_gamma,
        class_weights=weights,
        early_stopping_patience=args.early_stopping_patience,
        seed=args.random_seed,
        device=args.device
    )


def save_run_info(args: argparse.Namespace, data_report: Dict, best_f1: float):
    info = {
        'args': vars(args),
        'data': data_report,
        'best_dev_macro_f1': best_f1,
        'versions': {'torch': torch.__version__, 'transformers': transformers.__version__}
    }
    path = Path(args.output_dir) / 'run_info.json'
    path.write_text(json.dumps(info, indent=2), encoding='utf-8')


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', force=True)
    args = parse_args()
    set_seed(args.random_seed)

    train, dev, data_report = load_splits(args)
    logger.info(f"Data: {json.dumps(data_report)}")
    logger.info(f"Train classes: {train['label'].value_counts().to_dict()}")

    trainer = build_trainer(train, dev, args)
    best_f1 = trainer.train()
    save_run_info(args, data_report, best_f1)
    logger.info(f"Best dev macro F1: {best_f1:.4f}. Checkpoint: {Path(args.output_dir) / 'best_model'}")


if __name__ == "__main__":
    main()
