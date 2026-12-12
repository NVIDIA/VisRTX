# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Compare TestMdlVolumeLight --traversal-reference and --matched-time logs."""

import argparse
import math
import statistics as stats
from pathlib import Path


BATCHES = 16  # Independent, paired groups of interlaced pixel streams.


def read_run(path, spp):
    batches = {key: {} for key in spp}
    frames = {key: {} for key in spp}
    for line in path.read_text().splitlines():
        words = line.split()
        if not words or words[0] not in ('batch', 'frame'):
            continue
        key = tuple(words[1:3])
        if key not in spp:
            raise ValueError(f'{path}: unexpected measurement: {line}')
        if words[0] == 'batch':
            index, value = words[3:]
            records, index, value = batches[key], int(index), float(value)
        else:
            fields = dict(word.split('=') for word in words[3:])
            index, value = int(fields['id']), float(fields['ms'])
            if int(fields['spp']) != spp[key] or not value > 0:
                raise ValueError(f'{path}: invalid frame: {line}')
            records = frames[key]
        if index in records or not math.isfinite(value):
            raise ValueError(f'{path}: duplicate or nonfinite measurement: {line}')
        records[index] = value

    for key, step in spp.items():
        ids = sorted(frames[key])
        if len(ids) != 4 or ids != [ids[0] + i * step for i in range(4)]:
            raise ValueError(f'{path}: expected four consecutive timed frames for {key}, got {ids}')
        if batches[key].keys() != set(range(BATCHES)):
            raise ValueError(f'{path}: missing or unexpected batch for {key}')
    return batches, {key: sum(ms.values()) / BATCHES for key, ms in frames.items()}


def compare(reference, direct):
    ref, ref_ms = read_run(reference, {('quality', r): 256 for r in ('phase', 'diffuse')})
    new, ms = read_run(direct, {('quality', 'phase'): 128, ('quality', 'diffuse'): 160,
                                ('interactive', 'diffuse'): 8, ('interactive', 'phase'): 8})
    for key, batch in new.items():
        control = ('quality', key[1])
        baseline = stats.mean(ref[control].values())
        diff = [batch[i] - ref[control][i] for i in range(BATCHES)]
        mean = stats.mean(diff)
        half = 2.13145 * stats.stdev(diff) / math.sqrt(BATCHES)  # t(15), two-sided 95%
        tolerance = max(.01, .05 * baseline)
        print(f'{key}: mean {stats.mean(batch.values()):.6f}, reference {baseline:.6f}, '
              f'paired CI [{mean-half:.6f}, {mean+half:.6f}], tolerance ±{tolerance:.6f}')
        if not (baseline > .1 and abs(mean) + half < tolerance):
            raise ValueError(f'{key}: traversal control or mean agreement failed')
        if key[0] == 'quality':
            cost = ms[key] * stats.variance(batch.values())
            ref_cost = ref_ms[control] * stats.variance(ref[control].values())
            ratio = ms[key] / ref_ms[control]
            print(f'  GPU ms/batch: direct {ms[key]:.4f}, reference {ref_ms[control]:.4f}, '
                  f'ratio {ratio:.3f}; ms × variance: direct {cost:.6g}, reference {ref_cost:.6g}')
            if not (.5 <= ratio <= 2 and cost < ref_cost):
                raise ValueError(f'{key}: comparable-time variance gate failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('direct', type=Path)
    args = parser.parse_args()
    try:
        compare(args.reference, args.direct)
    except (ValueError, KeyError, OSError) as err:
        parser.exit(1, f'{err}\n')
