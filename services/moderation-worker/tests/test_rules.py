"""Rules must catch abuse without hitting harmless Vietnamese words"""

import pytest

from nlp.inference_multitask import MultiTaskModerationInference


@pytest.fixture(scope='module')
def engine(tiny_phobert):
    return MultiTaskModerationInference(tiny_phobert)


@pytest.mark.parametrize('text', [
    'Áo này giá 169k, rất đẹp',          # 69
    'Tức cười các môn này quá',           # "c c", and "các" without its tone mark
    'Thủ môn Bùi Tiến Dũng chơi hay',     # bùi
    'Video success story rất hay',        # deo, cc
    'Trường học lớn nhất thành phố',      # "lớn" without its tone mark
    'Nhớ đeo khẩu trang khi ra đường',    # đeo
    'Đi qua đèo rất đẹp',                 # đèo
    'Tối nay xem bóng đá với bố',         # bóng đá
    'Haha vui quá :))',                   # smiley read as "cc"
    'Buồn ghê :((',
])
def test_harmless_text_is_not_flagged(engine, text):
    assert engine.rule_based_check(text) is None


@pytest.mark.parametrize('text', [
    'địt mẹ mày', 'dit me may', 'thằng này như cặc', 'con cac', 'đéo hiểu nổi', 'deo mua nua',
    'vcl luôn', 'đ.m thằng này', 'cá độ bóng đá uy tín', 'phim sex 69 full',
])
def test_abuse_is_still_flagged(engine, text):
    assert engine.rule_based_check(text) is not None
