"""Reproduce the 30-second KSP launch comparison and measured force balance."""
import argparse
import json
from pathlib import Path

import numpy as np
from analysis_utils import BLUE, GRAY, ORANGE, axes_for, metrics, save, write_csv
from replay import calculate, columns


# Подбирает эффективную площадь сопротивления и сравнивает модели с KSP.
def run(path, out, seconds):
    rows = np.genfromtxt(path, names=True, delimiter=',', dtype=None, encoding='utf-8')
    metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if metadata['body'] != 'Kerbin':
        raise ValueError('Ожидался журнал kRPC на Кербине')
    airborne = np.flatnonzero(np.isin(rows['situation'], ['flying', 'sub_orbital', 'orbiting']))
    if len(airborne) < 3:
        raise ValueError('В журнале слишком мало отсчётов полёта')
    initial = rows['ut_s'][airborne[0]]
    segment = rows[airborne[(rows['ut_s'][airborne]-initial) <= seconds]]
    t = segment['ut_s'] - initial
    position = columns(segment, 'r')
    velocity = columns(segment, 'v')
    air = columns(segment, 'v_air')
    aeroforce = columns(segment, 'aero')
    v_air = np.linalg.norm(air, axis=1)
    # Выделяем составляющую аэродинамической силы против движения относительно воздуха.
    drag_along_air = -np.sum(aeroforce * air, axis=1) / np.maximum(v_air, 1e-8)
    q = .5 * segment['density_kg_m3'] * v_air**2
    fit = (t <= 10.) & (v_air > 15.)
    if np.count_nonzero(fit) < 3:
        raise ValueError('Мало точек для оценки сопротивления')
    # Оцениваем C_D A по зависимости D = q C_D A на первых 10 с при скорости выше 15 м/с.
    area = max(0., float(np.dot(q[fit], drag_along_air[fit]) / np.dot(q[fit], q[fit])))
    actual = dict(height_m=np.linalg.norm(position, axis=1)-metadata['radius_m'],
                  speed_m_s=np.linalg.norm(velocity, axis=1))
    variants = [
        ('area_10', 'Сценарные 10 м²', GRAY, calculate(segment, metadata, 10.)),
        ('calibrated_area', f'Оценка {area:.2f} м²', BLUE, calculate(segment, metadata, area)),
        ('logged_aero', 'Сила из KSP', '#73558A', calculate(segment, metadata, area, measured_aero=True)),
    ]
    # Проверяем качество после 10 с на точках, не участвовавших в подгонке.
    holdout = t > 10
    if np.count_nonzero(holdout) < 3:
        raise ValueError('Мало точек проверки после 10 секунд')
    out.mkdir(parents=True, exist_ok=True)
    thrust = segment['thrust_n']
    mass = segment['mass_kg']
    twr = thrust * np.linalg.norm(position, axis=1)**2 / (mass * metadata['mu_m3_s2'])
    finite_diff_accel = np.gradient(actual['speed_m_s'], t)
    summary = dict(source=metadata['source'], vessel=metadata['vessel'], samples=int(len(t)),
                   holdout_samples=int(np.count_nonzero(holdout)), fit_min_air_speed_m_s=15., duration_s=float(t[-1]),
                   initial_airborne_ut_s=float(initial), area_m2=area, fit_count=int(np.count_nonzero(fit)),
                   final_height_m=float(actual['height_m'][-1]), final_orbit_speed_m_s=float(actual['speed_m_s'][-1]),
                   final_air_speed_m_s=float(v_air[-1]), final_mass_kg=float(mass[-1]),
                   initial_mass_kg=float(mass[0]), q_max_pa=float(np.max(q)),
                   max_rpc_span_s=float(max(segment['rpc_span_s'])),
                   errors={key: {col: metrics((pred[col]-actual[col])[holdout]) for col in actual}
                           for key, _, _, pred in variants})
    (out / 'flight_30s_metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    write_csv(out / 'flight_30s_comparison.csv', dict(
        elapsed_s=t, ksp_air_speed_m_s=v_air, ksp_thrust_n=thrust, ksp_mass_kg=mass,
        ksp_twr=twr, ksp_speed_derivative_m_s2=finite_diff_accel,
        dynamic_pressure_pa=q, ksp_drag_n=drag_along_air,
        **{f'ksp_{key}': values for key, values in actual.items()},
        **{f'{variant}_{key}': pred[key] for variant, _, _, pred in variants for key in actual}))
    fig, axes = axes_for('Наш запуск Hayabusa2 • сравнение движения', 2, 2)
    for i, (key, label) in enumerate([('height_m', 'Высота над уровнем моря, м'),
                                    ('speed_m_s', 'Орбитальная скорость, м/с')]):
        axes[i].plot(t, actual[key], color=ORANGE, lw=2, label='Телеметрия KSP')
        for _, name, color, pred in variants:
            axes[i].plot(t, pred[key], color=color, lw=1.5, ls='--', label=name)
            axes[i+2].plot(t, pred[key]-actual[key], color=color, lw=1.5, label=name)
        axes[i].set_ylabel(label)
        axes[i+2].set_ylabel('Ошибка высоты, м' if i == 0 else 'Ошибка скорости, м/с')
        axes[i+2].set_xlabel('От первого отсчёта в полёте, с')
        axes[i+2].axhline(0, color=ORANGE, lw=.7)
        for ax in (axes[i], axes[i+2]):
            ax.axvspan(0, 10, color=GRAY, alpha=.075)
    axes[0].legend(fontsize=7)
    axes[2].legend(fontsize=7)
    save(fig, out / 'flight_30s_comparison')

    fig, axes = axes_for('Наш запуск Hayabusa2 • параметры тяги и атмосферы', 3, 2)
    for ax, label, values in zip(
        axes, ('Масса, т','Тяга, кН','Тяговооружённость','Расход топлива, кг/с',
               'Динамическое давление, кПа','Проекция сопротивления, кН'),
        (mass/1000., thrust/1000., twr, segment['flow_kg_s'], q/1000., drag_along_air/1000.),
        strict=True,
    ):
        ax.plot(t, values, color=ORANGE, label='Телеметрия KSP')
        ax.set_ylabel(label)
    axes[-1].plot(t, q * area / 1000., ls='--', color=BLUE, label='Оценка по первым 10 с')
    axes[-1].legend(fontsize=8)
    for ax in axes[-2:]:
        ax.set_xlabel('От первого отсчёта в полёте, с')
    save(fig, out / 'flight_30s_forces')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output', type=Path, default=Path('results/flight'))
    parser.add_argument('--seconds', type=float, default=30.)
    args = parser.parse_args()
    print(json.dumps(run(args.csv, args.output, args.seconds), ensure_ascii=False, indent=2))
