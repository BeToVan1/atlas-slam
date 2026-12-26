"""Compare stationary OAK clips at pixel locations shared by every filter."""
import argparse
from collections import deque
from pathlib import Path

import numpy as np

from stationary import fixed_map, read_clip


def measure(depth):
    valid = (depth > 0) & (depth <= 4)
    counts = valid.sum(axis=0)
    span = np.full(counts.shape, np.nan)
    # Group pixels with the same sample count so missing depths never enter percentiles.
    for n in range((len(depth) + 1) // 2, len(depth) + 1):
        mask = counts == n
        if mask.any():
            samples = depth[:, mask].T
            samples = samples[valid[:, mask].T].reshape(-1, n)
            low, high = np.percentile(samples, [10, 90], axis=1)
            span[mask] = high - low
    return valid.mean(), span


DEFAULT_MODES = ('off', 'median', 'speckle', 'spatial', 'temporal')
PAIR_MODES = ('off', 'median', 'speckle', 'median-speckle')


def compare(folder, modes=DEFAULT_MODES):
    results = {}
    for mode in modes:
        depth, calibration = read_clip(folder / f'controlled_{mode}.atlas')
        if results and (depth.shape, calibration) != reference:
            raise ValueError('Expected matching frame counts, dimensions and calibration')
        reference = (depth.shape, calibration)
        coverage, span = measure(depth)
        cells = deque(fixed_map(depth, calibration), maxlen=1).pop()
        results[mode] = coverage, span, cells
    common = np.logical_and.reduce([np.isfinite(s) for _, s, _ in results.values()])
    if not common.any():
        raise ValueError('No shared pixels with usable depth in at least half the frames')
    print(f'{len(depth)} frames per clip, {common.sum():,} shared pixels for span statistics')
    print('Filter          Coverage  Median span  Span >50cm  Voxels 3+  Voxels 15+')
    for mode, (coverage, span, cells) in results.items():
        s = span[common]
        hits = np.array(list(cells.values()))
        print(f'{mode:14} {coverage:8.1%} {100*np.median(s):9.2f} cm {(s>.5).mean():10.2%}'
              f' {(hits>=3).sum():10} {(hits>=15).sum():11}')
    return results


def plot(results, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(results), figsize=(2.8 * len(results), 4.8), facecolor='#091420')
    fig.subplots_adjust(left=.05, right=.99, top=.79, bottom=.22, wspace=.12)
    for i, (mode, (_, _, cells)) in enumerate(results.items()):
        ax = axes[i]
        ax.set_facecolor('#0d2030')
        for low, high, color in [(3, 15, '#ffac57'), (15, np.inf, '#4ce3c9')]:
            keys = [k for k, count in cells.items() if low <= count < high]
            if keys:
                x, _, z = (np.array(keys).T + .5) * .05
                ax.scatter(x, z, s=4, c=color, marker='s', lw=0)
        ax.set(xlim=(-3, 3), ylim=(0, 4.1), aspect='equal', xticks=[-2, 0, 2])
        ax.tick_params(colors='#c0d1df', labelleft=i == 0)
        ax.grid(color='#314253', alpha=.6)
        ax.set_axisbelow(True)
        ax.set_title(mode.capitalize(), color='white', pad=10)
    axes[0].set_ylabel('Forward depth (m)', color='white')
    fig.suptitle('ATLAS    /    Stationary depth    /    20 cm slice at camera height', color='white', fontsize=17, y=.93)
    fig.text(.5, .18, 'Lateral position (m)', color='white', ha='center')
    fig.text(.47, .08, '3-14 frames', color='#ffac57', ha='right', fontsize=13)
    fig.text(.53, .08, '15+ frames', color='#4ce3c9', fontsize=13)
    fig.savefig(path, dpi=115)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=Path('recordings'))
    parser.add_argument('--plot', type=Path)
    parser.add_argument('--pair', action='store_true', help='Compare off, median, speckle and both together')
    args = parser.parse_args()
    results = compare(args.folder, PAIR_MODES if args.pair else DEFAULT_MODES)
    if args.plot:
        plot(results, args.plot)
