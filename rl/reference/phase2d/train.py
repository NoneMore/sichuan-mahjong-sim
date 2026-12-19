"""Phase 2D worker. Run from the workspace containing models/ and wheels/."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / 'manifest.json').read_text())
ROOT = Path('phase2d')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False, sort_keys=True) + '\n')
    tmp.replace(path)


def check():
    import mahjong_eval
    from mahjong_rl.recovery import compatibility
    from mahjong_rl.validation import training_seed_interval

    if compatibility('cuda:0') != SPEC['environment']:
        raise RuntimeError('environment/source drift')
    wheel, = Path('wheels').glob('mahjong_eval*.whl')
    native = Path(mahjong_eval._native.__file__)
    with zipfile.ZipFile(wheel) as archive:
        if digest(wheel) != SPEC['wheel_sha256'] or native.read_bytes() != archive.read('mahjong_eval/' + native.name):
            raise RuntimeError('native wheel drift')
    for name, sha in SPEC['models'].items():
        if digest(Path(f'models/{name}.pt')) != sha:
            raise RuntimeError(name)
    for split in ('train', 'validation'):
        n, end, sha = SPEC[split]
        audit = training_seed_interval(start=0, games=n, split=split)
        if (audit['end_exclusive'], audit['seeds_sha256']) != (end, sha):
            raise RuntimeError(split)


def link(source, destination):
    tmp = destination.with_suffix('.pending')
    tmp.unlink(missing_ok=True)
    os.link(source, tmp)
    tmp.replace(destination)


def train(name):
    from mahjong_rl import recovery, run
    from mahjong_rl.config import TrainConfig
    from mahjong_rl.validation import sha256_json, validate_compile_execution

    arm = SPEC['arms'][name]
    config = TrainConfig.from_dict({**SPEC['base'], **arm['overrides']})
    if sha256_json(config.to_dict()) != arm['sha256']:
        raise RuntimeError('config drift')
    out = ROOT / name
    directory = out / 'run'
    clock = out / 'clock.json'
    last = directory / recovery.COMMIT_NAME
    out.mkdir(parents=True, exist_ok=True)
    budget = float('inf')
    if name != 'Control':
        budget = json.loads((ROOT / 'Control/done.json').read_text())['seconds']
    times = json.loads(clock.read_text()) if clock.exists() else []

    def committed(report, seconds):
        p = report['progress']
        version = p['version']
        if version != len(times) + 1:
            raise RuntimeError('clock discontinuity')
        diag = report['last_diagnostics']
        # Oversize rollout batches legitimately bypass the fixed graph buckets.
        # Require active replay and full compiled optimization, and retain counts.
        execution = validate_compile_execution(diag, 'full')
        eligible = sum(m['eligible'] for m in diag['mode_counts'].values())
        if not execution['packed_attention'] or not 0 < execution['learner_graph_rows'] <= eligible:
            raise RuntimeError('packed attention or learner graph replay inactive')
        record = {**p, 'seconds': seconds, 'diagnostics': diag}
        save(out / f'iter-{version:03}.json', record)
        # A two-slot journal protects the timed commit even if interrupted
        # between the trainer's atomic write and this callback.
        link(last, out / f'slot-{version % 2}.pt')
        if p['ppo'] in SPEC['stages']:
            run.export_policy(directory, out / f"ppo-{p['ppo']}.pt")
        times.append(seconds)
        if sum(times) <= budget:
            link(last, out / f'budget-{version % 2}.pt')
        save(clock, times)
        print(name, version, round(seconds, 3), round(sum(times), 2), flush=True)
        return False

    if times:
        link(out / f'slot-{len(times) % 2}.pt', last)
    if last.exists():
        previous = recovery.read_commit(directory)
        if sha256_json(previous['config']) != arm['sha256'] or previous['progress']['version'] != len(times):
            raise RuntimeError('unmatched recovery; restart this arm in a clean directory')
        del previous
        if len(times) < 264:
            run.resume(directory, post_commit=committed)
    else:
        run.train('models/p0.pt', directory, config=config, post_commit=committed)
    verified = run.verify_history(directory)
    if verified['verified_iterations'] != 264 or recovery.read_commit(directory)['progress']['seed_cursor'] != SPEC['train'][1]:
        raise RuntimeError('incomplete training')
    k = max(i for i in range(len(times) + 1) if sum(times[:i]) <= budget)
    if k <= 8:
        raise RuntimeError('no timed PPO checkpoint')
    if k == len(times):
        link(out / 'ppo-256.pt', out / 'timed.pt')
    else:
        timed = out / 'timed-run'
        timed.mkdir(exist_ok=True)
        link(out / f'budget-{k % 2}.pt', timed / recovery.COMMIT_NAME)
        if recovery.read_commit(timed)['progress']['version'] != k:
            raise RuntimeError('budget checkpoint mismatch')
        run.export_policy(timed, out / 'timed.pt')
    identities = {p.name: digest(p) for p in [*out.glob('ppo-*.pt'), out / 'timed.pt']}
    save(out / 'done.json', {**verified, 'config': arm['sha256'], 'seconds': sum(times),
         'timed_ppo': k - 8, 'timed_seconds': sum(times[:k]), 'actors': identities})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=[*SPEC['arms'], 'all'])
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if args.arm == 'all':
        for name in SPEC['arms']:
            if not (ROOT / name / 'done.json').exists():
                subprocess.run([sys.executable, __file__, name], check=True)
        return
    cache = (ROOT / args.arm / 'cache').resolve()
    for key in ('TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'CUDA_CACHE_PATH'):
        os.environ[key] = str(cache / key)
    check()
    train(args.arm)


if __name__ == '__main__':
    main()
