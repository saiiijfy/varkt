"""Shared plotting, CSV and error metrics."""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GRAY = '#14657d', '#a44224', '#31333b'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True,
                     'grid.alpha': .23, 'figure.dpi': 135})


# Сводит ряд ошибок к смещению, RMSE, максимальному модулю и последнему значению.
def metrics(error):
    return {'bias': float(error.mean()), 'rmse': float(np.sqrt(np.mean(error**2))),
            'max_abs': float(np.max(np.abs(error))), 'last': float(error[-1])}


# Записывает именованные столбцы CSV с проверкой одинаковой длины.
def write_csv(path, columns):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))


# Сохраняет график в PNG и закрывает фигуру.
def save(fig, destination):
    fig.savefig(destination.with_suffix('.png'), dpi=200)
    plt.close(fig)


# Создаёт сетку графиков с общей осью времени.
def axes_for(title, rows, columns):
    fig, axes = plt.subplots(rows, columns, figsize=(8.4, 2.45 * rows + .45),
                             layout='constrained', sharex=True)
    fig.suptitle(title, fontweight='bold', color=GRAY)
    return fig, np.asarray(axes).reshape(-1)
