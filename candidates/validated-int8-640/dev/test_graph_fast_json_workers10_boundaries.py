#!/usr/bin/env python3
"""Check one-graph and reference workers on synthetic sizes around slot boundaries."""
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path('/data/supership_experiments_20261106')
name = 'cpp_int8_graph_fast_json_workers10_b8_v1'
reference = 'cpp_int8_fpn_stem_tactic_b8_v2'
synthetic = root / 'experiments' / (name + '_synthetic')
dest = root / 'experiments' / (name + '_boundary_cases')
dest.mkdir(exist_ok=False)
images = synthetic / 'images with spaces'
entries = json.loads((synthetic / 'meta.json').read_text())['images']
sizes = [0, 1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49]
env = os.environ.copy()
env.update(SS_PER_CLASS_LIMIT='100', SS_SCORE_THRESHOLD='0', SS_DECODE_ADAPTIVE='0')
for count in sizes:
    meta = dest / f'meta_{count}.json'
    meta.write_text(json.dumps({'images': entries[:count]}), encoding='utf-8')
    outputs = []
    for role, worker in [('candidate', name), ('reference', reference)]:
        output = dest / f'{role}_{count}.json'
        command = [sys.executable, 'supership/benchmark_submission.py', '--image-dir', str(images),
                   '--meta-file', str(meta), '--output-file', str(output), '--runs', '1',
                   '--init-timeout', '300', '--run-timeout', '120', '--', 'bash', 'run.sh', '--worker']
        result = subprocess.run(command, cwd=root / 'candidates' / worker, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=430)
        (dest / f'{role}_{count}.log').write_bytes(result.stdout)
        if result.returncode:
            raise RuntimeError(f'{role} failed for {count} inputs; see retained log')
        outputs.append(output)
    if outputs[0].read_bytes() != outputs[1].read_bytes():
        raise RuntimeError(f'output differs for {count} inputs')
    print(f'PASS: {count} inputs, valid output identical to serial reference', flush=True)
(dest / 'status.txt').write_text('exit_code=0\n', encoding='utf-8')
