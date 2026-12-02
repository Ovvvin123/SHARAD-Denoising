"""Curves and a short report for a Noisier2Noise run (roi_training.train_n2n).

Everything is in the log domain and compares with the noisy observation; no clean
image exists. For alpha = 1 three numbers per epoch matter:

  validation MSE     depth-balanced ROI error of f(Z) against the observation Y
  noise bound        half the power of the added speckle; no method can go below it
                     while the added speckle matches the native noise
  clean-signal MSE   4 * (validation MSE - noise bound): error of one corrected pass
                     against the unseen clean signal

For another alpha the bound becomes added power / (1 + alpha^2), a floor for Gaussian
noise only (measured log-speckle is skewed), so it is shown as a reference without an
alarm, and the conversion to a clean-signal error is not available.

  python -m roi_training.curves_n2n --run_dir runs/n2n_log_a1_pilot --out_dir outputs/<new directory>
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

LINEAR_REFERENCE = 0.149      # linear-filter version of the same recipe, measured on other samples
DEPTHS = (('shallow', '浅'), ('middle', '中'), ('deep', '深'))


def _number(text):
    if text in ('', 'None'):
        return None
    if text in ('True', 'False'):
        return text == 'True'
    return float(text)


def load_log(run_dir):
    with open(Path(run_dir) / 'train_log.csv', encoding='utf-8', newline='') as handle:
        rows = [{key: _number(value) for key, value in row.items()} for row in csv.DictReader(handle)]
    if not rows:
        raise ValueError('Empty training log')
    epochs = [int(row['epoch']) for row in rows]
    if epochs != list(range(1, len(rows) + 1)):
        raise ValueError('Training log epochs are not 1, 2, 3, ... (was the run directory written twice?)')
    return rows


def summarize(rows, contract):
    alpha = contract['settings']['alpha']
    best = min(rows, key=lambda row: row['val_selection_loss'])
    last = rows[-1]

    def epoch_view(row):
        # alpha = 1: a floor for any noise distribution. Otherwise the floor for Gaussian noise only, a reference.
        reference = row['val_selection_identity_mse'] / (1 + alpha ** 2)
        return dict(epoch=int(row['epoch']), train_mse=row['train_selection_loss'], val_mse=row['val_selection_loss'],
                    val_weighted_mse=row['val_weighted_loss'], added_noise_mse=row['val_selection_identity_mse'],
                    noise_bound=reference if alpha == 1 else None, noise_reference=reference,
                    above_bound=row['val_selection_loss'] - reference,
                    clean_mse=row['val_selection_clean_mse'], mean_error=row['val_roi_mean_error'],
                    depth={key: dict(mse=row[f'val_{key}_mse'], clean_mse=row[f'val_{key}_clean_mse'],
                                     added_noise_mse=row[f'val_{key}_identity_mse']) for key, _ in DEPTHS},
                    below_noise_bound=bool(row['val_below_noise_bound']), seconds=row['epoch_seconds'],
                    amp_skipped_updates=int(row['train_amp_skipped_updates']))

    epochs = [epoch_view(row) for row in rows]
    final = epoch_view(last)
    return dict(schema='radar_n2n_curves_v1', pipeline=contract['pipeline'], alpha=alpha, reference_is_bound=alpha == 1,
                epochs_logged=len(rows), epochs_planned=contract['settings']['epochs'],
                best_epoch=int(best['epoch']), best_val_mse=best['val_selection_loss'],
                last=final, per_epoch=epochs,
                still_improving=len(rows) > 1 and rows[-1]['val_selection_loss'] < rows[-2]['val_selection_loss'],
                alarm_epochs=[e['epoch'] for e in epochs if e['below_noise_bound']],
                linear_reference=LINEAR_REFERENCE,
                within_gate2_mse_window=(alpha == 1 and final['noise_bound'] <= final['val_mse'] <= LINEAR_REFERENCE),
                total_minutes=sum(row['epoch_seconds'] for row in rows) / 60,
                clean_ground_truth=False)


def markdown(summary, run_dir):
    last, strict, alpha = summary['last'], summary['reference_is_bound'], summary['alpha']
    floor = '下限' if strict else '参考值'
    lines = [f"# Noisier2Noise 训练曲线：`{Path(run_dir).name}`", '',
             f"共 {summary['epochs_logged']} 轮（计划 {summary['epochs_planned']} 轮），用时 {summary['total_minutes']:.0f} 分钟。"
             f"验证误差最低的是第 {summary['best_epoch']} 轮。加噪强度 α = {alpha:g}。", '',
             '所有数字都在对数域，比较对象是带噪的原观测，没有干净真值。', '',
             f'| 轮次 | 训练 MSE | 验证 MSE | {floor} | 高出{floor} | 换算的干净信号误差 | 平均偏差 |',
             '|---:|---:|---:|---:|---:|---:|---:|']
    for e in summary['per_epoch']:
        clean = '—' if e['clean_mse'] is None else f"{e['clean_mse']:.4f}"
        lines.append(f"| {e['epoch']} | {e['train_mse']:.4f} | {e['val_mse']:.4f} | {e['noise_reference']:.4f} "
                     f"| {e['above_bound']:+.4f} | {clean} | {e['mean_error']:+.4f} |")
    lines += ['', f"- 验证 MSE：三个深度段各自的选区误差取平均，模型就按它选。"]
    if strict:
        lines += [f"- 下限：加进去的噪声均方的一半（这批验证块上是 {last['added_noise_mse']:.4f} 的一半）。"
                  '只要加进去的噪声和原生噪声同分布，任何方法都不可能低于它。',
                  '- 换算的干净信号误差 = 4 ×（验证 MSE − 下限）。它是“加噪、校正一次”之后相对干净信号的均方误差，'
                  '只在 α = 1 时成立，前提同上。']
    else:
        lines += [f"- 参考值：加进去的噪声均方 ÷ (1 + α²)（这批验证块上是 {last['added_noise_mse']:.4f} ÷ {1 + alpha ** 2:g}）。"
                  '噪声服从高斯分布时，任何方法都不可能低于它；实测斑点取对数后不是高斯分布，真正的下限会略低。'
                  '所以它只作参照，低于它不算警报。',
                  '- 换算的干净信号误差只在 α = 1 时成立，这里不给。不同 α 之间的验证 MSE 不能直接比，要用验收指标比较。']
    lines += ['- 平均偏差：网络输出减原观测在选区内的平均值，应接近 0。', '',
              '## 最后一轮按深度分', '', '| 深度段 | 验证 MSE | 加进去的噪声 | 换算的干净信号误差 |', '|---|---:|---:|---:|']
    for key, name in DEPTHS:
        d = last['depth'][key]
        clean = '—' if d['clean_mse'] is None else f"{d['clean_mse']:.4f}"
        lines.append(f"| {name} | {d['mse']:.4f} | {d['added_noise_mse']:.4f} | {clean} |")
    lines += ['', '## 判断', '']
    if not strict:
        lines.append(f"- α = {alpha:g} 时没有严格的下限，训练脚本不做“网络认出外加噪声”的判断。"
                     f"最后一轮验证 MSE {last['val_mse']:.4f}，比参考值 {last['noise_reference']:.4f} 高 {last['above_bound']:.4f}。")
    elif summary['alarm_epochs']:
        lines.append(f"- **警报**：第 {'、'.join(map(str, summary['alarm_epochs']))} 轮的验证 MSE 低于下限，"
                     '说明网络能分辨出哪份噪声是外加的，要先查噪声模块。')
    else:
        lines.append('- 没有哪一轮低于下限，没有出现“网络认出外加噪声”的迹象。')
    if strict:
        inside = '在' if summary['within_gate2_mse_window'] else '不在'
        lines.append(f"- 最后一轮验证 MSE {last['val_mse']:.4f}，{inside}“下限 {last['noise_bound']:.4f} 到线性滤波器 "
                     f"{summary['linear_reference']}”之间。{summary['linear_reference']} 是 11 月 13 日用线性滤波器在另一批样本上"
                     '量的，只作参照。')
    lines.append('- 最后一轮仍在下降。' if summary['still_improving'] else '- 最后一轮没有比上一轮更低。')
    lines += ['', '这些数字只说明训练目标达到了什么程度。弱层保留、亮度、几何这些要用验收脚本量，在第 4 步做。']
    return '\n'.join(lines)


def plot(path, summary, title):
    """Validation error against its bound, and the converted clean-signal error by depth. Numbers are in the table."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    from roi_training.acceptance import AXIS, GRID, INK, INK_MUTED, INK_SECONDARY, SURFACE

    blue, orange, green = '#2a78d6', '#eb6834', '#1baf7a'
    epochs = [e['epoch'] for e in summary['per_epoch']]
    fonts = {'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
             'axes.unicode_minus': False}
    line = dict(linewidth=2, markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.5, solid_capstyle='round')
    with plt.rc_context(fonts):
        fig, (left, right) = plt.subplots(1, 2, figsize=(12.6, 4.9), facecolor=SURFACE)
        strict = summary['reference_is_bound']
        bound = summary['last']['noise_reference']
        left.axhline(bound, color=INK_MUTED, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
        if strict:                                   # the linear-filter number was measured with alpha = 1
            left.axhline(summary['linear_reference'], color=INK_MUTED, linewidth=1.2, linestyle=(0, (1, 2)), zorder=1)
        left.plot(epochs, [e['train_mse'] for e in summary['per_epoch']], color=orange, marker='s', zorder=2, **line)
        left.plot(epochs, [e['val_mse'] for e in summary['per_epoch']], color=blue, marker='o', zorder=3, **line)
        last = summary['per_epoch'][-1]
        left.annotate(f"{last['val_mse']:.4f}", (epochs[-1], last['val_mse']), xytext=(8, 0), textcoords='offset points',
                      ha='left', va='center', fontsize=8.5, color=INK_SECONDARY)
        left.set_title('网络输出与原观测的误差（对数域 MSE）', loc='left', fontsize=10, color=INK, pad=30)
        handles = [Line2D([], [], color=blue, marker='o', label='验证', **line),
                   Line2D([], [], color=orange, marker='s', label='训练', **line),
                   Line2D([], [], color=INK_MUTED, linewidth=1.2, linestyle=(0, (5, 3)),
                          label=f'下限 {bound:.4f}' if strict else f'参考值 {bound:.4f}（按高斯噪声算）')]
        if strict:
            handles.append(Line2D([], [], color=INK_MUTED, linewidth=1.2, linestyle=(0, (1, 2)),
                                  label=f"线性滤波器 {summary['linear_reference']}（参照）"))
        left.legend(handles=handles, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=8.5,
                    labelcolor=INK_SECONDARY, handlelength=2.2, columnspacing=1.6, borderaxespad=0)
        colours = dict(shallow=blue, middle=orange, deep=green)
        markers = dict(shallow='o', middle='s', deep='^')
        labelled = []
        quantity = 'clean_mse' if strict else 'mse'      # the conversion to a clean-signal error holds for alpha = 1 only
        for key, name in DEPTHS:
            values = [e['depth'][key][quantity] for e in summary['per_epoch']]
            right.plot(epochs, values, color=colours[key], marker=markers[key], zorder=3, **line)
            if all(abs(values[-1] - other) > 0.004 for other in labelled):
                right.annotate(f'{values[-1]:.3f}' if strict else f'{values[-1]:.4f}', (epochs[-1], values[-1]), xytext=(8, 0),
                               textcoords='offset points', ha='left', va='center', fontsize=8.5, color=INK_SECONDARY)
                labelled.append(values[-1])
        right.legend(handles=[Line2D([], [], color=colours[key], marker=markers[key], label=f'{name}部三分之一', **line)
                              for key, name in DEPTHS],
                     loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.5,
                     labelcolor=INK_SECONDARY, handlelength=2.2, columnspacing=1.6, borderaxespad=0)
        right.set_title('换算出的干净信号误差 = 4 ×（验证 MSE − 下限）' if strict else '各深度段的验证 MSE（对数域）',
                        loc='left', fontsize=10, color=INK, pad=30)
        for ax in (left, right):
            ax.set_facecolor(SURFACE)
            ax.grid(axis='y', color=GRID, linewidth=0.75)
            ax.set_axisbelow(True)
            for side in ('top', 'right', 'left'):
                ax.spines[side].set_visible(False)
            ax.spines['bottom'].set_color(AXIS)
            ax.tick_params(axis='both', length=0, labelsize=8.5, labelcolor=INK_SECONDARY)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            span = epochs[-1] - epochs[0]
            ax.set_xlim(epochs[0] - max(0.4, 0.015 * span), epochs[-1] + max(0.9, 0.12 * span))   # room for the end labels
            ax.set_xlabel('轮次', fontsize=9, color=INK_SECONDARY)
        fig.subplots_adjust(left=0.06, right=0.985, top=0.76, bottom=0.2, wspace=0.16)
        fig.suptitle(title, x=0.06, y=0.975, ha='left', fontsize=12, fontweight='bold', color=INK)
        note = ('比较对象都是带噪的原观测，没有干净真值。下限是加进去的噪声均方的一半；右图只在“底部噪声能代表原生噪声”时成立，'
                '描述的是加噪后校正一次的结果。' if strict else
                f"比较对象都是带噪的原观测，没有干净真值。加噪强度 α = {summary['alpha']:g}。参考值是加进去的噪声均方 ÷ (1 + α²)，"
                '只在噪声服从高斯分布时是严格的下限。')
        fig.text(0.06, 0.03, note, fontsize=8, color=INK_MUTED, ha='left', va='bottom')
        fig.savefig(path, dpi=200, facecolor=SURFACE)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run_dir', required=True)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--title', default='')
    args = parser.parse_args(argv)
    run_dir, out_dir = Path(args.run_dir), Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError('Use a new empty output directory')
    contract = json.loads((run_dir / 'contract.json').read_text(encoding='utf-8'))
    if contract.get('pipeline') != 'roi_training_n2n_v1':
        raise ValueError('Not a roi_training.train_n2n run')
    summary = summarize(load_log(run_dir), contract)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False) + '\n',
                                          encoding='utf-8', newline='\n')
    (out_dir / 'summary.md').write_text(markdown(summary, run_dir) + '\n', encoding='utf-8', newline='\n')
    try:
        plot(out_dir / 'curves.png', summary, args.title or f'Noisier2Noise 训练曲线：{run_dir.name}')
    except ImportError as error:
        print(f'curves_n2n: figure skipped ({error})')
    print(json.dumps(dict(out_dir=str(out_dir), epochs=summary['epochs_logged'], best_epoch=summary['best_epoch'],
                          alpha=summary['alpha'], last_val_mse=summary['last']['val_mse'],
                          noise_bound=summary['last']['noise_bound'], noise_reference=summary['last']['noise_reference'],
                          clean_mse=summary['last']['clean_mse'], alarms=summary['alarm_epochs']), ensure_ascii=False))


if __name__ == '__main__':
    main()
