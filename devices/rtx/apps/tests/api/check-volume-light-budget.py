# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Check per-pixel shader traces from --connections and --intervals (probes build)."""

import argparse
import re
from collections import Counter
from pathlib import Path


PIXELS = [(x, y) for x in range(16) for y in range(16)]
RATES = (.03125, 2.)


def read_cases(path, header, case_values):
    cases = {}
    case = None
    for line in path.read_text().splitlines():
        match = re.fullmatch(header, line)
        if match:
            case = float(match[1]), float(match[2])
            if case in cases:
                raise ValueError(f'{path}: repeated {line}')
            cases[case] = []
        elif line.startswith(('MDL connection', 'MDL volume connection', 'MDL ambient connection')):
            trace = re.fullmatch(r'MDL (?:(volume|ambient) )?connection (\d+) (\d+) z=(\S+)', line)
            if not trace or case is None:
                raise ValueError(f'{path}: unexpected trace: {line}')
            pixel = int(trace[2]), int(trace[3])
            if not all(0 <= coord < 16 for coord in pixel):
                raise ValueError(f'{path}: pixel outside fixture: {line}')
            cases[case].append((pixel, trace[1] or 'physical', float(trace[4])))
    expected = {(rate, value) for rate in RATES for value in case_values}
    if cases.keys() != expected:
        raise ValueError(f'{path}: missing or unexpected cases: {cases.keys() ^ expected}')
    return cases


def check_families(path):
    families = {'physical': 1, 'volume': 2, 'ambient': 4}
    for (rate, mask), traces in read_cases(path, r'families rate=(\S+) mask=([0-7])', range(8)).items():
        mask = int(mask)
        counts, totals = Counter(), Counter()
        for pixel, family, z in traces:
            if not (2.95 <= z <= 3.05 and mask & families[family]):
                raise ValueError(f'rate={rate} mask={mask}: invalid family or receiver at {pixel}')
            counts[pixel] += 1
            totals[family] += 1
        for pixel in PIXELS:
            if counts[pixel] != int(mask != 0):
                raise ValueError(f'rate={rate} mask={mask}: {counts[pixel]} connections at {pixel}')
        if any(bool(totals[f]) != bool(mask & bit) for f, bit in families.items()):
            raise ValueError(f'rate={rate} mask={mask}: did not sample all active families')
        print(f'rate={rate} mask={mask}: {dict(totals)}')


def check_intervals(path, sparse=False):
    far_limits = (6,) if sparse else (6, 3.5, 2.5, 2, 1)
    for (rate, far), traces in read_cases(path, r'interval case rate=(\S+) far=(\S+)', far_limits).items():
        # The camera sees [2,3] and [4,5], clipped by far. A point contact
        # does not constitute an interval. Count by slab, not just by ray.
        slabs = [lo for lo in (2, 4) if lo < far]
        counts = Counter()
        for pixel, family, z in traces:
            slab = next((lo for lo in slabs if lo <= z <= min(lo + 1, far)), None)
            if family != 'physical' or slab is None or (sparse and not 4.25 <= z <= 4.5):
                raise ValueError(f'rate={rate} far={far}: unexpected connection at {pixel}, z={z}')
            counts[pixel, slab] += 1
        for pixel in PIXELS:
            for slab in slabs:
                n = counts[pixel, slab]
                if n > 1 or (not sparse and n != 1):
                    raise ValueError(f'rate={rate} far={far}: {n} connections at {pixel} in slab {slab}')
        if sparse and not 0 < len(traces) < len(PIXELS):
            raise ValueError(f'rate={rate}: expected both vacuum and scattering samples')
        print(f'rate={rate} far={far}: {len(traces)} interval connections')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('connections', type=Path)
    parser.add_argument('intervals', type=Path)
    parser.add_argument('sparse_intervals', type=Path, nargs='?')
    args = parser.parse_args()
    try:
        check_families(args.connections)
        check_intervals(args.intervals)
        if args.sparse_intervals:
            check_intervals(args.sparse_intervals, sparse=True)
    except (ValueError, OSError) as err:
        parser.exit(1, f'{err}\n')
