"""
Duplicate removal between the official train / dev / test splits.

The test split is never changed, so scores stay comparable with other work.
Overlapping rows are removed from the training side instead.
"""

import re
import unicodedata
from typing import Dict, Tuple

import pandas as pd


def text_key(text: str) -> str:
    """Key under which two comments count as the same text"""
    normalized = unicodedata.normalize('NFC', str(text)).casefold()
    words_only = re.sub(r'[\W_]+', ' ', normalized).strip()
    return words_only or normalized.strip()


def drop_split_overlap(
    train: pd.DataFrame,
    dev: pd.DataFrame,
    test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """
    Remove duplicates from train and dev. The test split is only read.

    Returns:
        (train, dev, counts of removed rows)
    """
    train_keys, dev_keys = train['text'].map(text_key), dev['text'].map(text_key)
    test_keys = set(test['text'].map(text_key))

    dev_in_test = dev_keys.isin(test_keys)
    train_in_heldout = train_keys.isin(test_keys | set(dev_keys))
    repeated = pd.DataFrame({'key': train_keys, 'label': train['label']}).duplicated()

    report = {
        'dev_rows_also_in_test': int(dev_in_test.sum()),
        'train_rows_also_in_dev_or_test': int(train_in_heldout.sum()),
        'repeated_train_rows': int((repeated & ~train_in_heldout).sum()),
    }
    clean_train = train[~(train_in_heldout | repeated)].reset_index(drop=True)
    clean_dev = dev[~dev_in_test].reset_index(drop=True)
    return clean_train, clean_dev, report
