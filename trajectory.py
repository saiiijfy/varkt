"""Plot a 3D Kerbin path from the kRPC journal."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analysis_utils import BLUE, ORANGE, save
from replay import calculate, columns


# Читает телеметрию, начиная с первого полётного отсчёта.
def airborne_data(path):
    data = np.genfromtxt(path, names=True, delimiter=',', dtype=None, encoding='utf-8')
    data = np.atleast_1d(data)
    launched = np.isin(data['situation'], ['flying', 'sub_orbital', 'orbiting'])
    first = np.flatnonzero(launched)
    if len(first) == 0:
        raise ValueError('В журнале отсутствует участок полёта')
    data = data[first[0]:]
    return data


# Возвращает время и координаты KSP в невращающейся системе Кербина.
def recorded_path(path):
    data = airborne_data(path)
    xyz = columns(data, 'r')
    return data['ut_s'] - data['ut_s'][0], xyz, (
        'Запись kRPC, невращающиеся оси Кербина',
        ('X, км', 'Y, км', 'Z, км'),
    )


# Накладывает траекторию из телеметрии и реконструкцию Python на одни 3D-оси.
def run(path, out):
    elapsed, xyz, (subtitle, labels) = recorded_path(path)
    if len(elapsed) < 2:
        raise ValueError('Для траектории нужны два или более отсчёта')
    out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(8, 6), layout='constrained')
    ax = fig.add_subplot(projection='3d')
    data = airborne_data(path)
    body = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    result = calculate(data, body, area=0., measured_aero=True)
    modeled = result['position_m'].T / 1000
    km = xyz.T / 1000
    ax.plot(*km, color=ORANGE, linewidth=2.3, label='Телеметрия KSP')
    ax.plot(*modeled, color=BLUE, linewidth=1.6, linestyle='--',
            label='Реконструкция, силы KSP')
    ax.scatter(*km[:, 0], color=ORANGE, s=22)
    ax.scatter(*km[:, -1], color=ORANGE, s=22)
    ax.set(xlabel=labels[0], ylabel=labels[1], zlabel=labels[2], title=subtitle)
    ax.legend(loc='upper left')
    fig.suptitle('Трёхмерная траектория', fontweight='bold')
    save(fig, out / 'trajectory_krpc')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output', type=Path, default=Path('results/flight'))
    options = parser.parse_args()
    run(options.csv, options.output)
