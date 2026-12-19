"""Verify product coding and pairing independently of CUDA and model training."""
import pytest

from evaluate import SPEC, ci, contrast, differences


def test_all_product_columns():
    for term in list(SPEC['arms'])[1:]:
        panel = {}
        for name in SPEC['arms']:
            factors = '' if name == 'Control' else name
            sign = (-1) ** len(set(term) - set(factors))
            panel[name] = [17 + sign, -23 + sign]
        for column in list(SPEC['arms'])[1:]:
            effect = ci(contrast(panel, column))
            assert effect['mean'] == (2 if term == column else 0)
            assert effect['se'] == 0


def test_deal_alignment_and_balance():
    blocks = [dict(seed=s, games=6, policy_seat_counts={'candidate': 12, 'opponent': 12},
                   policy_means={'candidate': s, 'opponent': -s}) for s in (3, 2)]
    summary = {'seed_blocks': blocks}
    assert differences(summary, [2, 3]) == [4, 6]
    with pytest.raises(ValueError):
        differences(summary, [2, 4])
    blocks[0]['games'] = 5
    with pytest.raises(ValueError):
        differences(summary, [2, 3])
