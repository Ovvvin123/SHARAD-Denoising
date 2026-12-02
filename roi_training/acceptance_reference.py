"""Where does a model sit relative to the simplest filter at the same amount of noise reduction?

The reference line is a family of along-track running means (widths 1, 3, 5, 9, ... samples),
measured by roi_training.acceptance on the same fixed blocks as the models:

  python -m roi_training.acceptance run ... --boxcar 3 --boxcar 5 --boxcar 17 --boxcar 33 --boxcar 65 --boxcar 129 --boxcar 257
  python -m roi_training.acceptance_reference --line outputs/acceptance_v2_linear_20261117 \
      --point outputs/acceptance_v2_e40_20261116/epoch_040:n2n_e040 --out_dir outputs/<new directory>

The horizontal position of every method is its output fluctuation on pure-noise blocks
(standard deviation / mean; the input is about 0.50). For each model the line is read at
the same fluctuation, by interpolation between neighbouring widths in log fluctuation;
a model cleaner than the widest running mean is compared with that widest one.

Retention and geometry refer to synthetic injected layers.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

N2N_KIND, ROI_KIND = 'roi_training_n2n_v1', 'roi_training_v1'
CLASSES = (('roi_weak', '选区弱信号区'), ('roi_layered', '选区亮层区'), ('pure_noise', '纯噪声区'))
GAINS = ('+10%', '+30%', '+100%')
# key, label, target (lower limit), in the order of the figure panels
PANELS = (('weak_retention', '细弱层保留率（弱信号区，比背景亮 10% 的层）', 0.80),
          ('separation', '相邻两层分离度（间隔 6 行）', 0.85),
          ('slope06', '斜层峰值保留（斜率 0.6 行/列）', 0.85),
          ('short', '短层保留（长 32 列）', 0.85))
COMPARED = ('weak_retention', 'separation', 'slope03', 'slope06', 'short')
ROI_LABELS = {'best_roi': '旧基线 best', 'last_roi': '旧基线 last'}
LABELLED_WIDTHS = (9, 33, 129, 257)


def metrics(summary):
    """The numbers of one method that the reference comparison uses."""
    noise, geometry = summary['pure_noise'], summary['roi_weak']['geometry']
    retention = {key: {gain: summary[key]['retention'][gain]['mean'] for gain in GAINS + ('+200%',)} for key, _ in CLASSES}
    return dict(fluctuation=noise['cv_out']['mean'], input_fluctuation=noise['cv_in']['mean'],
                reduction=noise['cv_in']['mean'] / noise['cv_out']['mean'], retention=retention,
                weak_retention=retention['roi_weak']['+10%'], separation=geometry['double_valley_contrast']['mean'],
                slope03=geometry['slope0.3_peak']['mean'], slope06=geometry['slope0.6_peak']['mean'],
                short=geometry['short_core']['mean'], short_tail=geometry['short_tail']['mean'],
                mean_ratio={key: summary[key]['mean_ratio']['mean'] for key, _ in CLASSES})


def read(directory):
    return json.loads((Path(directory) / 'summary.json').read_text(encoding='utf-8'))


def reference_line(document):
    """Running means of the acceptance run, narrowest first; width 1 is no processing."""
    rows = []
    for name in document['methods']:
        match = re.fullmatch(r'boxcar(\d+)', name)
        if name == 'identity' or match:
            width = int(match.group(1)) if match else 1
            rows.append(dict(method=name, width=width, label='不处理' if width == 1 else f'横向 {width} 点平均',
                             **metrics(document['summaries'][name])))
    rows.sort(key=lambda row: row['width'])
    if len(rows) < 3 or rows[0]['width'] != 1:
        raise ValueError('The reference run needs no processing and at least two running means')
    if any(b['fluctuation'] >= a['fluctuation'] for a, b in zip(rows, rows[1:])):
        raise ValueError('Wider running means must leave less fluctuation')
    return rows


def model_names(name, info):
    """Full label, the group it is drawn with (one colour and marker), the group's legend text and a short tag."""
    if info.get('kind') == N2N_KIND:
        group = f"N2N α={info['alpha']:g}"
        return (f"{group}（第 {info['checkpoint_epoch']} 轮，K={info['passes']}）", group, group,
                f"第 {info['checkpoint_epoch']} 轮")
    if info.get('kind') == ROI_KIND:
        label = ROI_LABELS.get(name, name)
        return label, 'roi_v1', '旧基线', label.replace('旧基线 ', '')
    return name, name, name, ''


def model_point(document, method, label=None):
    if method not in document['summaries']:
        raise ValueError(f'No method {method!r} in this acceptance run')
    full, family, family_label, tag = model_names(method, document['methods'][method])
    return dict(method=method, label=label or full, family=family, family_label=family_label, tag=tag,
                **metrics(document['summaries'][method]))


def at_same_fluctuation(line, fluctuation):
    """The reference line read at ``fluctuation``: metric values, the equivalent width and whether it is off the end."""
    if fluctuation >= line[0]['fluctuation']:
        end, beyond = line[0], 'noisier_than_the_input'
    elif fluctuation <= line[-1]['fluctuation']:
        end, beyond = line[-1], 'cleaner_than_the_widest'
    else:
        for a, b in zip(line, line[1:]):
            if b['fluctuation'] <= fluctuation <= a['fluctuation']:
                t = (math.log(a['fluctuation']) - math.log(fluctuation)) / (math.log(a['fluctuation']) - math.log(b['fluctuation']))
                return dict({key: a[key] + t * (b[key] - a[key]) for key in COMPARED},
                            width=math.exp(math.log(a['width']) + t * (math.log(b['width']) - math.log(a['width']))),
                            between=[a['width'], b['width']], beyond=None)
    return dict({key: end[key] for key in COMPARED}, width=float(end['width']), between=[end['width'], end['width']],
                beyond=beyond)


def build(line_dir, points):
    """``points`` is a list of (directory, method, label or None)."""
    document = read(line_dir)
    line = reference_line(document)
    samples = document['samples_sha256']
    models = []
    for directory, method, label in points:
        other = read(directory)
        if other['samples_sha256'] != samples:
            raise ValueError(f'{directory} was measured on different acceptance blocks')
        entry = model_point(other, method, label)
        entry['source'] = str(directory)
        entry['reference_at_same_fluctuation'] = at_same_fluctuation(line, entry['fluctuation'])
        models.append(entry)
    return dict(schema='radar_acceptance_reference_v1', line_source=str(line_dir), samples_sha256=samples, line=line,
                models=models, clean_ground_truth=False, injected_layers_are_synthetic=True)


def _percent(value):
    return f'{value * 100:.0f}%'


def markdown(report, title):
    lines = [f'# {title}', '',
             '同一批固定验收块（验证集，三类各 60 块）。没有干净真值，保留率和几何针对人工注入的规则层。', '',
             '“输出起伏”是纯噪声区处理后的标准差 ÷ 均值，输入约 0.50；“压低倍数”是输入起伏 ÷ 输出起伏。', '',
             '## 全部数字', '',
             '| 方法 | 输出起伏 | 压低倍数 | 弱信号区 +10% / +30% / +100% | 纯噪声区 +10% / +30% / +100% | 两层分离度 '
             '| 斜层 0.3 / 0.6 | 短层保留 | 均值比：弱 / 亮 / 噪 |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in report['line'] + report['models']:
        weak = ' / '.join(_percent(row['retention']['roi_weak'][gain]) for gain in GAINS)
        noise = ' / '.join(_percent(row['retention']['pure_noise'][gain]) for gain in GAINS)
        ratios = ' / '.join(f"{row['mean_ratio'][key]:.3f}" for key, _ in CLASSES)
        lines.append(f"| {row['label']} | {row['fluctuation']:.3f} | {row['reduction']:.1f} | {weak} | {noise} "
                     f"| {row['separation']:.2f} | {row['slope03']:.2f} / {row['slope06']:.2f} | {row['short']:.2f} | {ratios} |")
    lines += ['', '横向平均对平的层一视同仁，所以它的保留率不随层的强弱变化。保留率是平层和缓斜层（0.1 行/列）的平均，'
              '很宽的横向平均会把缓斜层抹开，所以宽到 65 列以上保留率也开始下降。', '',
              '## 同样的降噪量下，和横向平均比', '',
              '每个模型和“输出起伏一样大”的横向平均比（在相邻两个宽度之间插值）。', '',
              '| 模型 | 输出起伏 | 相当于横向平均多少列 | 细弱层保留率（弱信号区 +10%） | 两层分离度 | 斜层 0.3 | 斜层 0.6 | 短层保留 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for model in report['models']:
        ref = model['reference_at_same_fluctuation']
        width = (f"比最宽的 {ref['width']:.0f} 列还干净" if ref['beyond'] == 'cleaner_than_the_widest' else
                 '比不处理还吵' if ref['beyond'] else f"约 {ref['width']:.0f} 列")
        lines.append(f"| {model['label']} | {model['fluctuation']:.3f} | {width} "
                     f"| {_percent(model['weak_retention'])} / {_percent(ref['weak_retention'])} "
                     f"| {model['separation']:.2f} / {ref['separation']:.2f} | {model['slope03']:.2f} / {ref['slope03']:.2f} "
                     f"| {model['slope06']:.2f} / {ref['slope06']:.2f} | {model['short']:.2f} / {ref['short']:.2f} |")
    lines += ['', '每格是“模型 / 同样降噪量的横向平均”。模型比最宽的横向平均还干净时，用最宽的那一个来比。']
    return '\n'.join(lines)


def label_sides(models, near=1.5, same=1.08):
    """Side of each model's number: left when another model sits just to its right, so a number never runs into a marker."""
    sides = []
    for model in models:
        ratios = [other['reduction'] / model['reduction'] for other in models if other is not model]
        sides.append('left' if any(same < ratio < near for ratio in ratios) else 'right')
    return sides


def family_legend(members):
    """Legend text of one group: its name followed by the members drawn with it, in brackets."""
    tags = [member['tag'] for member in members if member['tag']]
    if not tags:
        return members[0]['family_label']
    epochs = [re.fullmatch(r'第 (\d+) 轮', tag) for tag in tags]
    inner = f"第 {'、'.join(match.group(1) for match in epochs)} 轮" if all(epochs) else '、'.join(tags)
    return f"{members[0]['family_label']}（{inner}）"


def plot(path, report, title):
    """Four small panels: detail kept against noise reduction, the running-mean line and the models."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import patheffects, pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    from roi_training.acceptance import AXIS, GRID, INK, INK_MUTED, INK_SECONDARY, SURFACE
    from roi_training.acceptance_trend import _label_gap, label_positions

    styles = (('#2a78d6', 'o'), ('#eb6834', 's'), ('#1baf7a', '^'), ('#8a5cd6', 'D'))
    line, models = report['line'], report['models']
    families = list(dict.fromkeys(model['family'] for model in models))
    if len(families) > len(styles):
        raise ValueError(f'The figure shows at most {len(styles)} groups of models')
    style = dict(zip(families, styles))
    fonts = {'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
             'axes.unicode_minus': False}
    with plt.rc_context(fonts):
        halo = [patheffects.withStroke(linewidth=2.8, foreground=SURFACE)]      # keeps numbers legible over lines
        fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8), facecolor=SURFACE, sharex=True)
        fig.subplots_adjust(left=0.065, right=0.985, top=0.865, bottom=0.115, wspace=0.14, hspace=0.3)
        highest = max(row['reduction'] for row in line + models)
        for ax, (key, name, target) in zip(axes.ravel(), PANELS):
            tagged = key == PANELS[0][0]                                     # who is who, once; positions repeat below
            sides = label_sides(models, near=2.2 if tagged else 1.5)         # tagged numbers are longer
            values = [row[key] for row in line + models]
            ax.set_ylim(min(0., min(values) - 0.1), max(1.14, max(values) + 0.12))
            ax.set_xscale('log')
            ax.set_xlim(0.9, highest * 1.9)
            ax.axhline(target, color=INK_MUTED, linewidth=1.1, linestyle=(0, (5, 3)), zorder=1)
            ax.annotate(f'目标 {target:.0%}' if key == 'weak_retention' else f'目标 {target}', (highest * 1.9, target),
                        xytext=(-3, 3), textcoords='offset points', ha='right', va='bottom', fontsize=8, color=INK_MUTED,
                        path_effects=halo)
            ax.plot([row['reduction'] for row in line], [row[key] for row in line], color=INK_MUTED, linewidth=2,
                    marker='o', markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=1., solid_capstyle='round', zorder=2)
            for row in line:
                if row['width'] in LABELLED_WIDTHS:
                    below = row[key] >= 0.95                                  # the line runs along the top there
                    ax.annotate(str(row['width']), (row['reduction'], row[key]), xytext=(0, -7 if below else 7),
                                textcoords='offset points', ha='center', va='top' if below else 'bottom', fontsize=7.5,
                                color=INK_MUTED, path_effects=halo, zorder=3)
            heights = [model[key] for model in models]
            for i, first in enumerate(models):                               # same side, same place: move numbers apart
                group = [j for j, other in enumerate(models)
                         if sides[j] == sides[i] and 1 / 1.08 < other['reduction'] / first['reduction'] < 1.08]
                if len(group) > 1 and i == group[0]:
                    for j, height in zip(group, label_positions([models[j][key] for j in group], _label_gap(ax))):
                        heights[j] = height
            for model, side, height in zip(models, sides, heights):
                colour, marker = style[model['family']]
                ax.plot([model['reduction']], [model[key]], color=colour, marker=marker, markersize=8.5,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, linestyle='none', zorder=4)
                number = f"{model[key] * 100:.0f}%" if key == 'weak_retention' else f"{model[key]:.2f}"
                if tagged and model['tag']:
                    number = f"{number}（{model['tag'].replace('第 ', '')}）"
                ax.annotate(number, (model['reduction'], height), xytext=(8 if side == 'right' else -8, 0),
                            textcoords='offset points', ha='left' if side == 'right' else 'right', va='center',
                            fontsize=8.5, color=INK_SECONDARY, path_effects=halo, zorder=5)
            ax.set_title(name, loc='left', fontsize=10, color=INK, pad=8)
            if key == 'weak_retention':
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.0%}'))
            ax.set_facecolor(SURFACE)
            ax.grid(axis='y', color=GRID, linewidth=0.75)
            ax.set_axisbelow(True)
            for side_name in ('top', 'right', 'left'):
                ax.spines[side_name].set_visible(False)
            ax.spines['bottom'].set_color(AXIS)
            ax.tick_params(axis='both', which='both', length=0, labelsize=8.5, labelcolor=INK_SECONDARY)
            ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g} 倍'))
        for ax in axes[1]:
            ax.set_xlabel('噪声被压低的倍数（纯噪声区：输入起伏 ÷ 输出起伏），越往右越干净', fontsize=9, color=INK_SECONDARY)
        handles = [Line2D([], [], color=INK_MUTED, linewidth=2, marker='o', markersize=4.5, markeredgecolor=SURFACE,
                          markeredgewidth=1., label='横向平均（参照线，数字是平均的列数）')]
        for family in families:
            colour, marker = style[family]
            handles.append(Line2D([], [], color=colour, marker=marker, markersize=8.5, markeredgecolor=SURFACE,
                                  markeredgewidth=1.5, linestyle='none',
                                  label=family_legend([model for model in models if model['family'] == family])))
        fig.suptitle(title, x=0.065, y=0.975, ha='left', fontsize=12, fontweight='bold', color=INK)
        fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.065, 0.94), ncol=len(handles), frameon=False,
                   fontsize=9, labelcolor=INK_SECONDARY, handlelength=2.2, columnspacing=2., borderaxespad=0)
        fig.text(0.065, 0.02, '同一批固定验收块（验证集，三类各 60 块）。四幅的纵轴都是“留下多少”，1 表示和原图一样；'
                              '每个模型在四幅里的横向位置相同。注入的是规则的合成层，没有干净真值。',
                 fontsize=8, color=INK_MUTED, ha='left', va='bottom')
        fig.savefig(path, dpi=200, facecolor=SURFACE)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--line', required=True, help='acceptance output with the running means (--boxcar)')
    parser.add_argument('--point', action='append', default=[], metavar='DIRECTORY:METHOD[=LABEL]',
                        help='a model measured on the same blocks, for example outputs/acceptance_x/epoch_040:n2n_e040')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--title', default='降噪量和细节保留：模型与横向平均的对照')
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError('Use a new empty output directory')
    points = []
    for item in args.point:
        target, _, label = item.partition('=')
        directory, _, method = target.rpartition(':')
        if not directory or not method:
            parser.error(f'Expected DIRECTORY:METHOD[=LABEL], got {item!r}')
        points.append((directory, method, label or None))
    report = build(args.line, points)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'reference.json').write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + '\n',
                                            encoding='utf-8', newline='\n')
    (out_dir / 'reference.md').write_text(markdown(report, args.title) + '\n', encoding='utf-8', newline='\n')
    try:
        plot(out_dir / 'reference.png', report, args.title)
    except ImportError as error:
        print(f'acceptance_reference: figure skipped ({error})')
    print(json.dumps(dict(out_dir=str(out_dir), widths=[row['width'] for row in report['line']],
                          models=[model['method'] for model in report['models']]), ensure_ascii=True))


if __name__ == '__main__':
    main()
