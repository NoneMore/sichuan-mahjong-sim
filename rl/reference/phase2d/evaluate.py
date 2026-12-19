"""Run the frozen Validation panel, then report deal-level contrasts."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
from statistics import fmean, stdev
import subprocess
import sys
import time

from train import ROOT, SPEC, check, digest, save


def actor(name, tag):
    path = ROOT / name / f'{tag}.pt'
    done = json.loads((path.parent / 'done.json').read_text())
    if done['config'] != SPEC['arms'][name]['sha256'] or digest(path) != done['actors'][path.name]:
        raise RuntimeError(f'identity mismatch: {path}')
    return path


def matches(name):
    yield from (('ppo-256', key) for key in SPEC['models'])
    if name != 'Control':
        yield 'ppo-256', 'Control'
    if json.loads((ROOT / name / 'done.json').read_text())['timed_ppo'] != 256:
        yield from (('timed', key) for key in SPEC['models'])


def arena(name, seeds):
    for tag, opponent in matches(name):
        left = actor(name, tag)
        right = actor('Control', 'ppo-256') if opponent == 'Control' else Path(f'models/{opponent}.pt')
        dest = ROOT / name / f'{tag}-vs-{opponent}'
        ids = [digest(left), digest(right)]
        if dest.exists():
            if json.loads((dest / 'match.json').read_text())['sha256'] != ids:
                raise RuntimeError(f'stale result: {dest}')
            continue
        tmp = dest.with_suffix('.partial')
        if tmp.exists():
            shutil.rmtree(tmp)
        start = time.monotonic()
        subprocess.run([sys.executable, '-m', 'mahjong_eval', 'arena', '--policy',
                        f'candidate=checkpoint:{left}', '--policy', f'opponent=checkpoint:{right}',
                        '--matchup', '2v2', '--split', 'validation', '--seeds', ','.join(map(str, seeds)),
                        '--batch-size', '64', '--concurrent-games', '128', '--device', 'cuda:0',
                        '--out', str(tmp)], check=True, stdout=subprocess.DEVNULL)
        elapsed = time.monotonic() - start
        save(tmp / 'match.json', {'sha256': ids, 'seconds': elapsed})
        tmp.rename(dest)
        print(dest, elapsed, flush=True)


def differences(summary, seeds):
    blocks = summary['seed_blocks']
    if len(blocks) != len(seeds) or {b['seed'] for b in blocks} != set(seeds):
        raise ValueError('unpaired seeds')
    values = {}
    for b in blocks:
        if b['games'] != 6 or b['policy_seat_counts'] != {'candidate': 12, 'opponent': 12}:
            raise ValueError('unbalanced deal')
        m = b['policy_means']
        values[b['seed']] = m['candidate'] - m['opponent']
    return [values[s] for s in seeds]


def ci(values):
    mean = fmean(values)
    se = stdev(values) / math.sqrt(len(values))
    return dict(mean=mean, se=se, low=mean - 1.96 * se, high=mean + 1.96 * se)


def contrast(panel, term):
    # Standard 2^3 effects: high-minus-low for the product column, not beta.
    signs = {name: math.prod(1 if name != 'Control' and f in name else -1 for f in term)
             for name in SPEC['arms']}
    return [sum(row) / 4 for row in zip(*([sign * x for x in panel[name]]
            for name, sign in signs.items()), strict=True)]


def delta(x, y):
    return [a - b for a, b in zip(x, y, strict=True)]


def analyze(seeds):
    result = {}
    panels = {'games': {}, 'time': {}}
    for name in SPEC['arms']:
        directory = ROOT / name
        done = json.loads((directory / 'done.json').read_text())
        result[name] = done
        scores = {}
        for tag, opponent in matches(name):
            path = directory / f'{tag}-vs-{opponent}'
            values = differences(json.loads((path / 'summary.json').read_text()), seeds)
            scores[tag, opponent] = values
            done[path.name] = {**ci(values), **json.loads((path / 'match.json').read_text())}
        for budget, panel in panels.items():
            tag = 'timed' if budget == 'time' and done['timed_ppo'] < 256 else 'ppo-256'
            panel[name] = list(map(fmean, zip(*(scores[tag, key] for key in SPEC['models']), strict=True)))
            done[budget] = ci(panel[name])
            done[budget + '_delta'] = ci(delta(panel[name], panel['Control']))
    for budget, panel in panels.items():
        result[budget] = {t: ci(contrast(panel, t)) for t in SPEC['arms'] if t != 'Control'}
    rank = {n: min(result[n][k + '_delta']['mean'] for k in panels)
            for n in ('AB', 'AC', 'BC', 'ABC') if result[n]['ppo-256-vs-Control']['mean'] > 0}
    result['screen'] = [n for n in sorted(rank, key=rank.get, reverse=True) if rank[n] > 0]
    save(ROOT / 'results.json', result)
    with (ROOT / 'curves.csv').open('w', newline='') as f:
        writer = None
        for name in SPEC['arms']:
            seconds = 0
            for i in range(1, 265):
                row = json.loads((ROOT / name / f'iter-{i:03}.json').read_text())
                seconds += row['seconds']
                diag = row['diagnostics']
                aux = diag.get('belief_aux', {})
                dist = diag.get('distributional_critic', {})
                record = dict(arm=name, iteration=i, ppo=row['ppo'], games=i*512, seconds=seconds,
                              **{k: diag.get(k) for k in ('explained_variance', 'out_of_sample_explained_variance',
                                 'out_of_sample_value_mae', 'entropy', 'approx_old_new_kl', 'clipping_fraction',
                                 'actor_gradient_variance', 'actor_gradient_mean_norm_sq', 'actor_gradient_noise_ratio',
                                 'critic_grad_norm_mean', 'actor_grad_norm_mean')},
                              aux_oos=aux.get('oos', {}).get('total_weighted_loss'),
                              aux_post=aux.get('post', {}).get('total_weighted_loss'),
                              shared_aux_norm=(aux.get('shared_encoder_grad') or {}).get('aux_norm'),
                              **{k: dist.get(k, {}).get('in_support_rate') for k in ('target_support', 'mc_support')})
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['report', 'all', *SPEC['arms']])
    action = parser.parse_args().action
    os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    from mahjong_rl.distill_collect import scan_split_seeds
    from mahjong_eval.arena import seeds_sha256
    seeds, _ = scan_split_seeds('validation', 0, SPEC['validation'][0])
    if seeds_sha256(seeds) != SPEC['validation'][2]:
        raise RuntimeError('validation seed drift')
    if action != 'report':
        check()
        for name in SPEC['arms'] if action == 'all' else [action]:
            arena(name, seeds)
    if action in ('all', 'report'):
        analyze(seeds)
