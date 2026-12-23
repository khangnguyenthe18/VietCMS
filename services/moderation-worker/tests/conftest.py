"""Shared fixtures: a tiny PhoBERT and small ViHSD files, so no download is needed"""

import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
from transformers import PhobertTokenizer, RobertaConfig, RobertaModel

WORKER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKER_DIR))

WORDS = ['đẹp', 'tốt', 'hay', 'xấu', 'ghét', 'tệ', 'phim', 'hàng', 'giá', 'bạn']


@pytest.fixture(scope='session')
def tiny_phobert(tmp_path_factory) -> str:
    """Directory with a randomly initialized PhoBERT of a few kilobytes"""
    path = tmp_path_factory.mktemp('tiny_phobert')
    (path / 'vocab.txt').write_text('\n'.join(f'{word} 1' for word in WORDS), encoding='utf-8')
    (path / 'bpe.codes').write_text('đ ẹ 1\n', encoding='utf-8')
    tokenizer = PhobertTokenizer(str(path / 'vocab.txt'), str(path / 'bpe.codes'))
    tokenizer.save_pretrained(path)

    torch.manual_seed(0)
    config = RobertaConfig(
        vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=16, max_position_embeddings=258, type_vocab_size=1, pad_token_id=1
    )
    RobertaModel(config).save_pretrained(path)
    return str(path)


@pytest.fixture
def vihsd_dir(tmp_path) -> str:
    """Small ViHSD copy in the official file format"""
    rows = {
        'train': [('phim hay', 0), ('hàng tốt', 0), ('hàng đẹp', 0), ('phim tệ', 1), ('xấu tệ', 1),
                  ('ghét bạn', 2), ('bạn xấu', 2), ('giá tốt', 0)],
        'dev': [('phim đẹp', 0), ('hàng tệ', 1), ('ghét ghét bạn', 2)],
        'test': [('Giá tốt!', 0), ('giá tệ', 1), ('bạn tệ', 2)],
    }
    folder = tmp_path / 'datasets' / 'ViHSD'
    folder.mkdir(parents=True)
    for split, data in rows.items():
        pd.DataFrame(data, columns=['free_text', 'label_id']).to_csv(folder / f'{split}.csv', index=False)
    return str(folder.parent)
