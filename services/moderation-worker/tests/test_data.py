import pandas as pd
import pytest

from data.dataset_loader import DatasetLoader
from data.splits import drop_split_overlap, text_key
from nlp.preprocessing_advanced import preprocess_light


def frame(*rows):
    return pd.DataFrame(rows, columns=['text', 'label'])


def test_text_key_ignores_case_punctuation_and_unicode_form():
    assert text_key('Đẹp  quá!!') == text_key('đẹp quá') == text_key('đe\u0323p qua\u0301')


def test_text_key_keeps_symbol_only_comments_apart():
    assert text_key('😂') != text_key('😡')


def test_overlap_leaves_train_and_dev_but_not_test():
    train = frame(('a', 'CLEAN'), ('b', 'CLEAN'), ('c', 'HATE'), ('d', 'CLEAN'))
    dev = frame(('B!', 'CLEAN'), ('c', 'HATE'))
    test = frame(('C', 'HATE'), ('c', 'HATE'))

    clean_train, clean_dev, report = drop_split_overlap(train, dev, test)

    assert clean_train['text'].tolist() == ['a', 'd']
    assert clean_dev['text'].tolist() == ['B!']
    assert len(test) == 2
    assert report == {'dev_rows_also_in_test': 1, 'train_rows_also_in_dev_or_test': 2, 'repeated_train_rows': 0}


def test_repeated_train_rows_are_dropped_only_with_the_same_label():
    train = frame(('a', 'CLEAN'), ('A', 'CLEAN'), ('a', 'HATE'))
    clean_train, _, report = drop_split_overlap(train, frame(), frame())
    assert clean_train['label'].tolist() == ['CLEAN', 'HATE']
    assert report['repeated_train_rows'] == 1


def test_loader_reads_the_official_format(vihsd_dir):
    data = DatasetLoader(vihsd_dir).load_vihsd_split('dev')
    assert data[['label', 'toxicity', 'hate', 'severity']].values.tolist() == [
        ['CLEAN', 0, 0, 0], ['OFFENSIVE', 1, 0, 1], ['HATE', 1, 1, 2]
    ]


def test_loader_keeps_the_text_null_and_rejects_unknown_labels(tmp_path):
    folder = tmp_path / 'ViHSD'
    folder.mkdir()
    (folder / 'dev.csv').write_text('free_text,label_id\nnull,0\n', encoding='utf-8')
    assert DatasetLoader(tmp_path).load_vihsd_split('dev')['text'].tolist() == ['null']

    (folder / 'dev.csv').write_text('free_text,label_id\nx,7\n', encoding='utf-8')
    with pytest.raises(ValueError, match='without a valid label'):
        DatasetLoader(tmp_path).load_vihsd_split('dev')


def test_loader_explains_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match='uitnlp/vihsd'):
        DatasetLoader(tmp_path).load_vihsd_split('test')


def test_light_preprocessing_keeps_words():
    text, _ = preprocess_light('Cho mình hỏi  giá đượcccc không http://a.vn')
    assert text.replace('_', ' ') == 'cho mình hỏi giá đượcc không'


@pytest.mark.parametrize('text', ['', '   ', 'http://a.vn'])
def test_light_preprocessing_accepts_empty_text(text):
    assert preprocess_light(text)[0] == ''
