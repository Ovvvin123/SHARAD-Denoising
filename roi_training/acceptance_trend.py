"""Acceptance numbers of one Noisier2Noise run over its epochs.

Reads the ``summary.json`` of several roi_training.acceptance runs, one per saved epoch
(each with exactly one roi_training_n2n_v1 method, the same fixed blocks and the same
number of passes), and lays the numbers side by side so that it can be seen whether
weak-layer retention, geometry and brightness move with training.

  python -m roi_training.acceptance_trend --runs_dir outputs/acceptance_v2_e40_20261116 --out_dir outputs/<new directory>

Retention refers to synthetic layers injected into validation blocks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

KIND = 'roi_training_n2n_v1'
CLASSES = (('roi_weak', '选区弱信号区'), ('roi_layered', '选区亮层区'), ('pure_noise', '纯噪声区'))
GAINS = ('+10%', '+30%', '+100%')
GEOMETRY = (('double_valley_contrast', '两层分离度'), ('slope0.6_peak', '斜层峰值保留（斜率 0.6）'),
            ('short_core', '短层保留'))
RETENTION_TARGET, GEOMETRY_TARGET = (0.80, 1.10), 0.85


def read_epoch(path):
    """Numbers of the single Noisier2Noise method in one acceptance summary."""
    document = json.loads(Path(path).read_text(encoding='utf-8'))
    names = [name for name, info in document['methods'].items() if info.get('kind') == KIND]
    if len(names) != 1:
        raise ValueError(f'Expected exactly one Noisier2Noise method in {path}')
    info, summary = document['methods'][names[0]], document['summaries'][names[0]]
    row = dict(epoch=int(info['checkpoint_epoch']), passes=int(info['passes']), method=names[0],
               checkpoint_sha256=info['checkpoint_sha256'], samples_sha256=document['samples_sha256'],
               validation=info.get('validation'), gate2_failed=document['gate2']['failed'],
               gate2_passed=document['gate2']['passed'], gate2_version=document['gate2'].get('version', 'first'),
               classes={},
               failed_checks=[(r['check'], r['block_class'], r['gain']) for r in document['gate2']['rows']
                              if not r['passed']])
    for key, _ in CLASSES:
        entry = summary.get(key)
        if entry is None:
            continue
        row['classes'][key] = dict(
            retention={gain: entry['retention'][gain]['mean'] for gain in entry['retention']},
            retention_se={gain: entry['retention'][gain]['se'] for gain in entry['retention']},
            retention_spread=entry['retention_spread'], mean_ratio=entry['mean_ratio']['mean'],
            detectability_ratio=entry['retention']['+30%']['detectability_ratio'],
            output_fluctuation=entry['cv_out']['mean'], negative_fraction=entry['negative_fraction']['mean'],
            geometry={name: entry['geometry'][name]['mean'] for name in entry['geometry']})
    bins = summary.get('roi_brightness_bins')
    row['brightest_bin_mean_ratio'] = bins[-1]['mean_ratio'] if bins else None
    return row


def collect(runs_dir):
    """Rows of every ``*/summary.json`` under ``runs_dir``, ordered by epoch."""
    paths = sorted(Path(runs_dir).glob('*/summary.json'))
    if not paths:
        raise ValueError(f'No acceptance summaries under {runs_dir}')
    rows = sorted((read_epoch(path) for path in paths), key=lambda row: row['epoch'])
    if len({row['samples_sha256'] for row in rows}) != 1 or len({row['passes'] for row in rows}) != 1:
        raise ValueError('The summaries use different acceptance blocks or numbers of passes')
    if len({row['epoch'] for row in rows}) != len(rows):
        raise ValueError('Two summaries describe the same epoch')
    if len({row['gate2_version'] for row in rows}) != 1:
        raise ValueError('The summaries were judged with different versions of gate 2')
    return rows


def summarize(rows):
    first, last = rows[0], rows[-1]

    def change(getter):
        return getter(last) - getter(first)

    best = max(rows, key=lambda row: row['classes']['roi_weak']['retention']['+10%'])
    return dict(schema='radar_n2n_acceptance_trend_v1', epochs=[row['epoch'] for row in rows], passes=first['passes'],
                samples_sha256=first['samples_sha256'], rows=rows,
                change_first_to_last=dict(
                    roi_weak_retention_plus_10=change(lambda r: r['classes']['roi_weak']['retention']['+10%']),
                    roi_weak_retention_plus_30=change(lambda r: r['classes']['roi_weak']['retention']['+30%']),
                    pure_noise_retention_plus_10=change(lambda r: r['classes']['pure_noise']['retention']['+10%']),
                    double_valley_contrast=change(lambda r: r['classes']['roi_weak']['geometry']['double_valley_contrast']),
                    slope_0_6_peak=change(lambda r: r['classes']['roi_weak']['geometry']['slope0.6_peak'])),
                best_epoch_for_weak_layers=best['epoch'], any_epoch_passes_gate2=any(row['gate2_passed'] for row in rows),
                fewest_failed_checks=min(row['gate2_failed'] for row in rows), clean_ground_truth=False)


def _percent(value):
    return f'{value * 100:.0f}%'


def markdown(summary, title):
    rows = summary['rows']
    lines = [f'# {title}', '', f"同一批固定验收块，每次平均 K={summary['passes']} 遍。没有干净真值，保留率针对人工注入的规则层。", '',
             '## 弱层保留率', '',
             '| 轮次 | 验证 MSE | 弱信号区 +10% / +30% / +100% | 亮层区 +10% / +30% / +100% | 纯噪声区 +10% / +30% / +100% |',
             '|---:|---:|---:|---:|---:|']
    for row in rows:
        cells = [' / '.join(_percent(row['classes'][key]['retention'][gain]) for gain in GAINS) for key, _ in CLASSES]
        mse = '—' if not row['validation'] else f"{row['validation']['mse']:.4f}"
        lines.append(f"| {row['epoch']} | {mse} | " + ' | '.join(cells) + ' |')
    lines += ['', f'要求：各强度都不低于 {_percent(RETENTION_TARGET[0])}。', '',
              '## 几何、亮度和降噪量', '',
              '| 轮次 | 两层分离度 | 斜层峰值保留（0.6） | 短层保留 | 均值比：弱信号区 / 亮层区 / 纯噪声区 | 最亮一组的均值比 | 纯噪声区输出起伏 | 关卡 2 没过的项 |',
              '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        geometry = row['classes']['roi_weak']['geometry']
        ratios = ' / '.join(f"{row['classes'][key]['mean_ratio']:.3f}" for key, _ in CLASSES)
        brightest = '—' if row['brightest_bin_mean_ratio'] is None else f"{row['brightest_bin_mean_ratio']:.3f}"
        lines.append(f"| {row['epoch']} | {geometry['double_valley_contrast']:.2f} | {geometry['slope0.6_peak']:.2f} "
                     f"| {geometry['short_core']:.2f} | {ratios} | {brightest} "
                     f"| {row['classes']['pure_noise']['output_fluctuation']:.3f} | {row['gate2_failed']} |")
    change = summary['change_first_to_last']
    first, last = rows[0]['epoch'], rows[-1]['epoch']
    lines += ['', f'几何三项的目标是不低于 {GEOMETRY_TARGET}（关卡 3）；均值比的要求是 1.00 ± 0.03。', '',
              f'## 从第 {first} 轮到第 {last} 轮的变化', '',
              f"- 弱信号区 +10% 的层：{change['roi_weak_retention_plus_10'] * 100:+.0f} 个百分点；"
              f"+30% 的层：{change['roi_weak_retention_plus_30'] * 100:+.0f} 个百分点。",
              f"- 纯噪声区 +10% 的层：{change['pure_noise_retention_plus_10'] * 100:+.0f} 个百分点。",
              f"- 两层分离度：{change['double_valley_contrast']:+.2f}；斜层峰值保留：{change['slope_0_6_peak']:+.2f}。",
              f"- 弱层保留最好的是第 {summary['best_epoch_for_weak_layers']} 轮。"
              + ('有的轮次通过了关卡 2。' if summary['any_epoch_passes_gate2'] else
                 f"没有哪一轮通过关卡 2，最少的一轮还有 {summary['fewest_failed_checks']} 项没过。")]
    return '\n'.join(lines)


def label_positions(values, gap):
    """Heights for the end-of-line labels: the values themselves, moved apart where two would overlap."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    placed = [float(values[index]) for index in order]
    for _ in range(50):
        moved = False
        for k in range(1, len(placed)):
            short = gap - (placed[k] - placed[k - 1])
            if short > 1e-9:
                placed[k - 1] -= short / 2
                placed[k] += short / 2
                moved = True
        if not moved:
            break
    positions = [0.] * len(values)
    for position, index in zip(placed, order):
        positions[index] = position
    return positions


def _label_gap(ax, points=11.):
    """``points`` of height in the data units of ``ax`` (its limits and position must already be final)."""
    low, high = ax.get_ylim()
    return points * (high - low) / (ax.get_position().height * ax.figure.get_figheight() * 72)


def plot(path, summary, title):
    """Retention and geometry against the epoch; every number is also in the table."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    from roi_training.acceptance import AXIS, BAND, GRID, INK, INK_MUTED, INK_SECONDARY, SURFACE

    rows = summary['rows']
    epochs = [row['epoch'] for row in rows]
    colours, markers = ('#2a78d6', '#eb6834', '#1baf7a'), ('o', 's', '^')
    fonts = {'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
             'axes.unicode_minus': False}
    line = dict(linewidth=2, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.3, solid_capstyle='round')
    with plt.rc_context(fonts):
        fig, axes = plt.subplots(1, 3, figsize=(13.6, 5.0), facecolor=SURFACE)
        fig.subplots_adjust(left=0.05, right=0.99, top=0.76, bottom=0.2, wspace=0.17)
        end = dict(xytext=(8, 0), textcoords='offset points', ha='left', va='center', fontsize=8.5, color=INK_SECONDARY)
        for ax, key, name in ((axes[0], 'roi_weak', '选区弱信号区的层保留率'), (axes[1], 'pure_noise', '纯噪声区的层保留率')):
            ax.set_ylim(0, 118)
            ax.axhspan(100 * RETENTION_TARGET[0], 100 * RETENTION_TARGET[1], color=BAND, linewidth=0, zorder=0)
            series = [[100 * row['classes'][key]['retention'][gain] for row in rows] for gain in GAINS]
            for values, colour, marker in zip(series, colours, markers):
                ax.plot(epochs, values, color=colour, marker=marker, zorder=3, **line)
            for values, height in zip(series, label_positions([values[-1] for values in series], _label_gap(ax))):
                ax.annotate(f'{values[-1]:.0f}%', (epochs[-1], height), **end)
            ax.set_title(name, loc='left', fontsize=10, color=INK, pad=30)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.0f}%'))
            ax.legend(handles=[Line2D([], [], color=c, marker=m, label=f'{g} 的层', **line)
                               for g, c, m in zip(GAINS, colours, markers)]
                      + [Patch(facecolor=BAND, edgecolor='none', label='目标')],
                      loc='lower left', bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=8.5,
                      labelcolor=INK_SECONDARY, handlelength=2., columnspacing=1.2, borderaxespad=0)
        ax = axes[2]
        ax.set_ylim(0, 1.1)
        ax.axhline(GEOMETRY_TARGET, color=INK_MUTED, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
        ax.annotate(f'目标 {GEOMETRY_TARGET}', (epochs[0] - 1.5, GEOMETRY_TARGET), xytext=(2, 4), textcoords='offset points',
                    ha='left', va='bottom', fontsize=8.5, color=INK_MUTED)        # named on the line: the legend row is full
        series = [[row['classes']['roi_weak']['geometry'][name] for row in rows] for name, _ in GEOMETRY]
        for values, colour, marker in zip(series, colours, markers):
            ax.plot(epochs, values, color=colour, marker=marker, zorder=3, **line)
        for values, height in zip(series, label_positions([values[-1] for values in series], _label_gap(ax))):
            ax.annotate(f'{values[-1]:.2f}', (epochs[-1], height), **end)
        ax.set_title('几何保真（注入比背景亮一倍的层）', loc='left', fontsize=10, color=INK, pad=30)
        ax.legend(handles=[Line2D([], [], color=c, marker=m, label=label.split('（')[0], **line)
                           for (_, label), c, m in zip(GEOMETRY, colours, markers)],
                  loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.5,
                  labelcolor=INK_SECONDARY, handlelength=2., columnspacing=1.2, borderaxespad=0)
        for ax in axes:
            ax.set_facecolor(SURFACE)
            ax.grid(axis='y', color=GRID, linewidth=0.75)
            ax.set_axisbelow(True)
            for side in ('top', 'right', 'left'):
                ax.spines[side].set_visible(False)
            ax.spines['bottom'].set_color(AXIS)
            ax.tick_params(axis='both', length=0, labelsize=8.5, labelcolor=INK_SECONDARY)
            if len(epochs) <= 12:
                ax.set_xticks(epochs)                                     # one tick per measured snapshot
            else:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_xlim(epochs[0] - 1.5, epochs[-1] + 4.5)
            ax.set_xlabel('训练轮次', fontsize=9, color=INK_SECONDARY)
        fig.suptitle(title, x=0.05, y=0.975, ha='left', fontsize=12, fontweight='bold', color=INK)
        fig.text(0.05, 0.03, f"同一批固定验收块（三类各 60 块，验证集），每次平均 K={summary['passes']} 遍。"
                             '保留率 = 输出中留下的超出量 ÷ 注入的超出量。注入的是规则的合成层，没有干净真值。',
                 fontsize=8, color=INK_MUTED, ha='left', va='bottom')
        fig.savefig(path, dpi=200, facecolor=SURFACE)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs_dir', required=True, help='directory with one acceptance output folder per epoch')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--title', default='验收数字随训练轮次的变化')
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError('Use a new empty output directory')
    summary = summarize(collect(args.runs_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'trend.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False) + '\n',
                                        encoding='utf-8', newline='\n')
    (out_dir / 'trend.md').write_text(markdown(summary, args.title) + '\n', encoding='utf-8', newline='\n')
    try:
        plot(out_dir / 'trend.png', summary, args.title)
    except ImportError as error:
        print(f'acceptance_trend: figure skipped ({error})')
    print(json.dumps(dict(out_dir=str(out_dir), epochs=summary['epochs'],
                          best_epoch_for_weak_layers=summary['best_epoch_for_weak_layers'],
                          any_epoch_passes_gate2=summary['any_epoch_passes_gate2'],
                          change=summary['change_first_to_last']), ensure_ascii=False))


if __name__ == '__main__':
    main()
