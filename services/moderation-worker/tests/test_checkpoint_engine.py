"""The worker engine with trained checkpoints, old checkpoints and no checkpoint"""

import shutil
from pathlib import Path

import pytest
import torch

from models.multitask_phobert import MultiTaskPhoBERT
from nlp.inference_multitask import MultiTaskModerationInference
from nlp.taxonomy import DEFAULT_LABELS

CONFIG = {
    'label_names': ['toxicity', 'hate'], 'label_severity': {'toxicity': 1, 'hate': 2},
    'thresholds': [0.5, 0.5], 'preprocessing': 'light', 'max_length': 32
}


@pytest.fixture
def make_checkpoint(tiny_phobert, tmp_path):
    """Checkpoint whose heads always output the given logits"""

    def build(logits, config=CONFIG) -> str:
        path = tmp_path / 'checkpoint'
        shutil.copytree(tiny_phobert, path)
        model = MultiTaskPhoBERT(tiny_phobert, num_labels=len(logits), use_span_detection=False)
        with torch.no_grad():
            model.multi_label_classifier[-1].weight.zero_()
            model.multi_label_classifier[-1].bias.copy_(torch.tensor(logits))
        torch.save({
            'multi_label_classifier': model.multi_label_classifier.state_dict(),
            'severity_regressor': model.severity_regressor.state_dict(),
            'span_detector': None,
            'config': {'num_labels': len(logits), 'num_severity_levels': 3, 'use_span_detection': False, **config}
        }, path / 'task_heads.pt')
        return str(path)

    return build


@pytest.mark.parametrize('logits, labels, action', [
    ([-5.0, -5.0], [], 'allowed'),
    ([5.0, -5.0], ['toxicity'], 'review'),
    ([5.0, 5.0], ['toxicity', 'hate'], 'reject'),
])
def test_action_follows_the_predicted_labels(make_checkpoint, logits, labels, action):
    engine = MultiTaskModerationInference(make_checkpoint(logits), confidence_threshold=0.7)
    single, batched = engine.predict('phim đẹp'), engine.batch_predict(['phim đẹp', 'hàng tốt'])
    for result in [single, *batched]:
        assert (result['labels'], result['action']) == (labels, action)


def test_thresholds_of_the_checkpoint_replace_the_global_one(make_checkpoint):
    # sigmoid(0) = 0.5 is under the global 0.7 but over the tuned 0.4
    path = make_checkpoint([0.0, 0.0], {**CONFIG, 'thresholds': [0.4, 0.6]})
    engine = MultiTaskModerationInference(path, confidence_threshold=0.7)
    assert engine.predict('phim đẹp')['labels'] == ['toxicity']


def test_checkpoint_without_metadata_keeps_the_seven_labels(make_checkpoint):
    engine = MultiTaskModerationInference(make_checkpoint([-5.0] * 6 + [5.0], {}), confidence_threshold=0.7)
    assert engine.label_names == [label.value for label in DEFAULT_LABELS]
    assert engine.thresholds == 0.7
    assert engine.predict('phim đẹp')['labels'] == ['pii']


def test_label_count_mismatch_is_an_error(make_checkpoint):
    with pytest.raises(ValueError, match='label names'):
        MultiTaskModerationInference(make_checkpoint([0.0, 0.0, 0.0]))


def test_missing_heads_are_reported(tiny_phobert, caplog):
    assert not (Path(tiny_phobert) / 'task_heads.pt').exists()
    MultiTaskModerationInference(tiny_phobert)
    assert 'UNTRAINED' in caplog.text


def test_profanity_in_product_feedback_goes_to_review(make_checkpoint):
    """This path used SeverityLevel.MILD, which does not exist, and failed the whole batch"""
    engine = MultiTaskModerationInference(make_checkpoint([-5.0, -5.0]))
    result = engine.rule_based_check('Sản phẩm này không tốt, tệ như cứt')
    assert result['method'] == 'rule_based_feedback_profanity'
    assert result['action'] == 'review'


@pytest.mark.parametrize('text', [
    'đéo hiểu nổi',                # three layer pipeline: profanity
    'địt mẹ',                      # variant detector: obfuscation
    'tệ như cứt',                  # critical word
])
def test_trained_model_overrules_the_profanity_rules(make_checkpoint, tiny_phobert, text):
    untrained = MultiTaskModerationInference(tiny_phobert)
    assert untrained.predict(text)['method'] != 'ml_model'
    trained = MultiTaskModerationInference(make_checkpoint([-5.0, -5.0]))
    assert trained.predict(text)['action'] == 'allowed'
    assert trained.batch_predict([text])[0]['action'] == 'allowed'


@pytest.mark.parametrize('text, label', [
    ('gọi 0912345678 nhé', 'pii'),
    ('địt mẹ mày, gọi 0912345678 nhé', 'pii'),   # the insult must not hide the phone number
    ('phim sex 69 full', 'sexual'),
    ('tao sẽ giết mày', 'threat'),
    ('địt mẹ mày', 'harassment'),                # profanity aimed at a person
    ('cá độ bóng đá uy tín', 'spam'),
])
def test_rules_still_decide_labels_the_model_does_not_know(make_checkpoint, text, label):
    engine = MultiTaskModerationInference(make_checkpoint([-5.0, -5.0]))
    for result in [engine.predict(text), *engine.batch_predict([text])]:
        assert label in result['labels'] and result['action'] != 'allowed'


def test_rule_check_without_a_model_is_unchanged(make_checkpoint):
    engine = MultiTaskModerationInference(make_checkpoint([-5.0, -5.0]))
    assert engine.rule_based_check('đéo hiểu nổi')['action'] == 'reject'
    assert engine.rule_based_check('đéo hiểu nổi', engine.labels_left_to_model) is None
