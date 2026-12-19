"""Audit the retained game records against policy hashes and deal summaries."""
from collections import defaultdict
import json
from itertools import combinations

from mahjong_eval.arena import seeds_sha256
from evaluate import matches
from train import ROOT, SPEC


def verify(name, tag, opponent):
    base = ROOT / name
    path = base / f'{tag}-vs-{opponent}'
    plan = json.loads((path / 'plan.json').read_text())
    if seeds_sha256(plan['seeds']) != SPEC['validation'][2]:
        raise ValueError(f'{path}: wrong deal panel')
    ids = [json.loads((base / 'done.json').read_text())['actors'][tag + '.pt'],
           (SPEC['models'][opponent] if opponent != 'Control' else
            json.loads((ROOT / 'Control/done.json').read_text())['actors']['ppo-256.pt'])]
    policies = ['candidate', 'opponent']
    if ids != [plan['policies'][pid]['checkpoint']['sha256'] for pid in policies] or (
        ids != json.loads((path / 'match.json').read_text())['sha256']
    ):
        raise ValueError(f'{path}: policy mismatch')
    seats = defaultdict(list)
    sums = defaultdict(lambda: dict.fromkeys(policies, 0))
    with (path / 'games.jsonl').open() as games:
        for line in games:
            game = json.loads(line)
            seed = game['seed']
            placement = game['seat_policies']
            if len(placement) != 4 or sum(game['scores']):
                raise ValueError(f'{path}: invalid game')
            seats[seed].append(tuple(i for i, pid in enumerate(placement) if pid == 'candidate'))
            for pid, score in zip(placement, game['scores'], strict=True):
                sums[seed][pid] += score
    blocks = json.loads((path / 'summary.json').read_text())['seed_blocks']
    if set(seats) != set(plan['seeds']) or sorted(b['seed'] for b in blocks) != sorted(plan['seeds']):
        raise ValueError(f'{path}: deal mismatch')
    for b in blocks:
        seed = b['seed']
        if sorted(seats[seed]) != list(combinations(range(4), 2)) or any(
            sums[seed][pid] / 12 != b['policy_means'][pid] for pid in policies
        ):
            raise ValueError(f'{path}: seating or scores mismatch on {seed}')
    return len(blocks) * 6


if __name__ == '__main__':
    counts = [verify(name, tag, opponent) for name in SPEC['arms'] for tag, opponent in matches(name)]
    print(f'{len(counts)} matches, {sum(counts)} games verified')
