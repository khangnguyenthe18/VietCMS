"""
Compare the rules, the model and two ways to combine them on one official ViHSD split.

The numbers come from the engine the worker runs, not from a separate copy of
the logic. Texts of the dataset are written to the errors file only, which must
stay out of the repository (ViHSD is for research use).

Usage:
    python training/evaluate.py --model-path ./checkpoints/best_model --split test
"""

import argparse
import hashlib
import json
import logging
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset_loader import DatasetLoader
from nlp.inference_multitask import MultiTaskModerationInference
from training.metrics import CLASS_NAMES, CLEAN, HATE, OFFENSIVE, summarize

logger = logging.getLogger(__name__)

# ViHSD calls abuse HATE when it is aimed at a person or a group, else OFFENSIVE.
# Rules for spam and personal data have no counterpart in ViHSD, so a hit from
# them alone counts as CLEAN here. false_blocks reports them separately.
TARGETED_LABELS = {'hate', 'harassment', 'threat'}
UNTARGETED_LABELS = {'toxicity', 'profanity', 'insult', 'obfuscation_bypass', 'sexual'}


def result_class(result: Optional[Dict]) -> int:
    """ViHSD class of one engine result. None means that no rule fired"""
    labels = set(result['labels']) if result else set()
    if labels & TARGETED_LABELS:
        return HATE
    return OFFENSIVE if labels & UNTARGETED_LABELS else CLEAN


def predict_sorted(engine: MultiTaskModerationInference, texts: List[str], batch_size: int) -> List[Dict]:
    """batch_predict with comments of similar length together, which saves most of the padding"""
    order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    predictions = engine.batch_predict([texts[index] for index in order], batch_size=batch_size)
    results = [None] * len(texts)
    for index, prediction in zip(order, predictions):
        results[index] = prediction
    return results


def run_systems(engine: MultiTaskModerationInference, texts: List[str], batch_size: int) -> Dict[str, List]:
    """
    Engine results per system.

    rules_then_model lets any rule hit decide. worker is what batch_predict does:
    rules decide only the labels that the model was not trained on.
    """
    rules = [engine.rule_based_check(text) for text in texts]
    other_rules = [engine.rule_based_check(text, engine.labels_left_to_model) for text in texts]
    engine.use_rule_based_fallback = False
    model = predict_sorted(engine, texts, batch_size)
    engine.use_rule_based_fallback = True
    return {
        'rules_only': rules,
        'model_only': model,
        'rules_then_model': [rule or prediction for rule, prediction in zip(rules, model)],
        'worker': [rule or prediction for rule, prediction in zip(other_rules, model)],
    }


def false_blocks(true: np.ndarray, results: List[Optional[Dict]]) -> Dict:
    """How many CLEAN comments the worker would not simply allow"""
    clean_results = [result for label, result in zip(true, results) if label == CLEAN]
    blocked = Counter(result['action'] for result in clean_results if result)
    held = blocked['reject'] + blocked['review']
    return {
        'clean_comments': len(clean_results),
        'rejected': blocked['reject'],
        'sent_to_review': blocked['review'],
        'share_not_allowed': held / max(len(clean_results), 1),
    }


def score_system(true: np.ndarray, results: List[Optional[Dict]]) -> Dict:
    predicted = np.array([result_class(result) for result in results])
    return {
        'three_class': summarize(true, predicted, CLASS_NAMES),
        'violation_vs_clean': summarize(true > CLEAN, predicted > CLEAN, ['CLEAN', 'VIOLATION']),
        'false_blocks': false_blocks(true, results),
    }


def trigger_names(result: Dict) -> set:
    """
    Words that made a rule fire, safe to publish.

    Personal data and long matches are parts of a comment, so only the name of
    the rule is kept for them.
    """
    if 'pii' in result['labels']:
        return {result['method'] + ':pii'}
    words = result.get('flagged_words') or [result['method']]
    return {word if len(word) <= 20 else result['method'] + ':phrase' for word in words}


def trigger_table(true: np.ndarray, rules: List[Optional[Dict]], top: int = 25) -> List[Dict]:
    """Rule triggers that hit the most CLEAN comments"""
    hits = defaultdict(Counter)
    for label, result in zip(true, rules):
        if result:
            for word in trigger_names(result):
                hits[word]['clean' if label == CLEAN else 'violation'] += 1
    ranked = sorted(hits.items(), key=lambda item: -item[1]['clean'])[:top]
    return [{'trigger': word, 'clean': c['clean'], 'violation': c['violation']} for word, c in ranked]


def save_errors(data: pd.DataFrame, true: np.ndarray, systems: Dict[str, List], path: Path):
    """Write every comment that at least one system gets wrong"""
    frame = pd.DataFrame({'text': data['text'], 'true': data['label']})
    for name, results in systems.items():
        frame[name] = [CLASS_NAMES[result_class(result)] for result in results]
        frame[f'{name}_reason'] = [result['reasoning'] if result else '' for result in results]
    wrong = np.any([frame[name] != frame['true'] for name in systems], axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[wrong].to_csv(path, index=False, encoding='utf-8-sig')


def _matrix_table(matrix: List[List[int]]) -> List[str]:
    lines = [f"| true \\ predicted | {' | '.join(CLASS_NAMES)} |", '|---' * 4 + '|']
    return lines + [f"| **{name}** | {' | '.join(map(str, row))} |" for name, row in zip(CLASS_NAMES, matrix)]


def _system_section(name: str, scores: Dict) -> List[str]:
    three, binary, blocks = scores['three_class'], scores['violation_vs_clean'], scores['false_blocks']
    lines = [f"## {name}", '', '| Class | Precision | Recall | F1 | Support |', '|---|---|---|---|---|']
    rows = list(three['per_class'].items()) + [('VIOLATION (OFFENSIVE or HATE)', binary['per_class']['VIOLATION'])]
    lines += [f"| {c} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} | {s['support']} |" for c, s in rows]
    low, high = three['macro_f1_95ci']
    return lines + [
        '', f"Macro F1 over three classes: **{three['macro_f1']:.3f}** (95% interval {low:.3f} to {high:.3f}), "
        f"accuracy {three['accuracy']:.3f}.",
        f"CLEAN comments not allowed: {blocks['share_not_allowed']:.1%} "
        f"({blocks['rejected']} rejected, {blocks['sent_to_review']} sent to review, of {blocks['clean_comments']}).",
        '', *_matrix_table(three['confusion_matrix']), ''
    ]


def to_markdown(report: Dict) -> str:
    lines = [f"# ViHSD {report['split']} split, {report['rows']} comments", '',
             f"Checkpoint: `{json.dumps(report['checkpoint'])}`", '']
    for name, scores in report['systems'].items():
        lines += _system_section(name, scores)
    lines += ['## Rule triggers that hit the most CLEAN comments', '',
              '| Trigger | CLEAN comments | OFFENSIVE or HATE comments |', '|---|---|---|']
    lines += [f"| `{row['trigger']}` | {row['clean']} | {row['violation']} |" for row in report['rule_triggers']]
    return '\n'.join(lines) + '\n'


def checkpoint_summary(engine: MultiTaskModerationInference) -> Dict:
    thresholds = engine.thresholds
    return {
        'labels': engine.label_names,
        'thresholds': thresholds.tolist() if hasattr(thresholds, 'tolist') else thresholds,
        'max_length': engine.max_length,
    }


def evaluate(engine: MultiTaskModerationInference, data: pd.DataFrame, batch_size: int) -> tuple:
    true = data['severity'].to_numpy()
    systems = run_systems(engine, data['text'].tolist(), batch_size)
    report = {
        'rows': len(data),
        'checkpoint': checkpoint_summary(engine),
        'systems': {name: score_system(true, results) for name, results in systems.items()},
        'rule_triggers': trigger_table(true, systems['rules_only']),
    }
    return report, systems


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the moderation engine on ViHSD")
    parser.add_argument('--data-dir', default='./datasets')
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--split', choices=['dev', 'test'], default='test')
    parser.add_argument('--report-dir', default='./training/reports')
    parser.add_argument('--errors-dir', default='./checkpoints/errors', help='Contains dataset texts, never commit it')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--limit', type=int, default=None, help='First rows only, for a quick check')
    parser.add_argument('--device', default='cpu')
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.WARNING)
    # A Windows pipe defaults to cp1252, which cannot print Vietnamese rule triggers
    sys.stdout.reconfigure(encoding='utf-8')
    args = parse_args()
    if not (Path(args.model_path) / 'task_heads.pt').exists():
        sys.exit(f"{args.model_path} has no task_heads.pt, so there is no trained model to evaluate")

    data = DatasetLoader(args.data_dir).load_vihsd_split(args.split).head(args.limit or None)
    engine = MultiTaskModerationInference(args.model_path, device=args.device)
    report, systems = evaluate(engine, data, args.batch_size)

    source = Path(args.data_dir) / 'ViHSD' / f'{args.split}.csv'
    report = {'split': args.split, 'file_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), **report}
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f'vihsd_{args.split}.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    (report_dir / f'vihsd_{args.split}.md').write_text(to_markdown(report), encoding='utf-8')
    save_errors(data, data['severity'].to_numpy(), systems, Path(args.errors_dir) / f'vihsd_{args.split}_errors.csv')
    print(to_markdown(report))


if __name__ == "__main__":
    main()
