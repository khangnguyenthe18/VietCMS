"""Training, checkpoint and evaluation run end to end on tiny data"""

import json
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from models.multitask_phobert import MultiTaskLoss
from training import evaluate, train_full
from training.metrics import CLEAN, HATE, OFFENSIVE
from training.trainer import compute_class_weights


@pytest.fixture
def checkpoint(tiny_phobert, vihsd_dir, tmp_path, monkeypatch):
    output = tmp_path / 'checkpoints'
    monkeypatch.setattr(sys, 'argv', [
        'train_full.py', '--data-dir', vihsd_dir, '--output-dir', str(output), '--model-name', tiny_phobert,
        '--epochs', '2', '--batch-size', '4', '--gradient-accumulation', '3', '--device', 'cpu'
    ])
    train_full.main()
    return output


def test_training_writes_a_checkpoint_that_describes_itself(checkpoint):
    config = torch.load(checkpoint / 'best_model' / 'task_heads.pt', weights_only=True)['config']
    assert config['label_names'] == ['toxicity', 'hate']
    assert len(config['thresholds']) == 2
    assert config['preprocessing'] == 'light'

    info = json.loads((checkpoint / 'run_info.json').read_text(encoding='utf-8'))
    assert info['data']['official_rows'] == {'train': 8, 'dev': 3, 'test': 3}
    assert info['data']['used_rows'] == {'train': 7, 'dev': 3}  # "giá tốt" is also in test


def test_evaluation_report(checkpoint, vihsd_dir, tmp_path, monkeypatch):
    reports, errors = tmp_path / 'reports', tmp_path / 'errors'
    monkeypatch.setattr(sys, 'argv', [
        'evaluate.py', '--data-dir', vihsd_dir, '--model-path', str(checkpoint / 'best_model'),
        '--report-dir', str(reports), '--errors-dir', str(errors)
    ])
    evaluate.main()

    report = json.loads((reports / 'vihsd_test.json').read_text(encoding='utf-8'))
    assert set(report['systems']) == {'rules_only', 'model_only', 'rules_then_model', 'worker'}
    for scores in report['systems'].values():
        assert np.sum(scores['three_class']['confusion_matrix']) == 3
    assert 'giá tệ' not in (reports / 'vihsd_test.md').read_text(encoding='utf-8')


def test_combined_system_equals_the_worker_path(checkpoint):
    engine = evaluate.MultiTaskModerationInference(str(checkpoint / 'best_model'))
    texts = ['phim hay', 'địt mẹ mày', 'giá 169k', 'liên hệ 0912345678']
    combined = evaluate.run_systems(engine, texts, batch_size=2)['worker']
    worker = engine.batch_predict(texts, batch_size=2)
    assert [(r['action'], r['labels']) for r in combined] == [(r['action'], r['labels']) for r in worker]


def test_evaluation_refuses_an_untrained_model(tiny_phobert, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['evaluate.py', '--model-path', tiny_phobert])
    with pytest.raises(SystemExit, match='no trained model'):
        evaluate.main()


@pytest.mark.parametrize('labels, expected', [
    (None, CLEAN), ([], CLEAN), (['spam', 'ads'], CLEAN), (['pii', 'phone'], CLEAN),
    (['sexual'], OFFENSIVE), (['toxicity', 'profanity'], OFFENSIVE), (['toxicity', 'harassment'], HATE),
])
def test_class_of_a_rule_result(labels, expected):
    assert evaluate.result_class(None if labels is None else {'labels': labels}) == expected


def test_class_weights_and_missing_label():
    weights = compute_class_weights(np.array([[1, 0], [0, 0], [0, 0], [0, 0], [0, 0]]))
    assert weights.tolist() == [2.0, 1.0]


def test_focal_loss_with_class_weights_is_never_negative():
    loss = MultiTaskLoss(num_labels=2, use_focal_loss=True, class_weights=torch.tensor([5.0, 9.0]))
    total, _ = loss(torch.tensor([[3.0, -2.0]]), torch.tensor([[0.0, 0.0]]))
    assert total.item() > 0


def test_report_does_not_leak_personal_data_or_comments():
    phone = {'labels': ['pii', 'phone'], 'method': 'rules', 'flagged_words': ['0912345678']}
    long_match = {'labels': ['harassment'], 'method': 'rules', 'flagged_words': ['a long part of the comment']}
    word = {'labels': ['toxicity'], 'method': 'rules', 'flagged_words': ['vcl']}
    assert evaluate.trigger_names(phone) == {'rules:pii'}
    assert evaluate.trigger_names(long_match) == {'rules:phrase'}
    assert evaluate.trigger_names(word) == {'vcl'}


def test_sorting_by_length_keeps_the_order_of_the_results():
    class EchoEngine:
        def batch_predict(self, texts, batch_size):
            return list(texts)

    texts = ['a long comment', 'b', 'medium', '']
    assert evaluate.predict_sorted(EchoEngine(), texts, batch_size=2) == texts
