"""Predict the first 30 s on Kerbin using launch inputs and a stationary atmosphere."""
import argparse
import json
from pathlib import Path

import numpy as np
from analysis_utils import axes_for, BLUE, ORANGE, GRAY, metrics, save, write_csv
from flight_loads import centered_derivative, integrate_trapezoid
from model import G0, rk4
from replay import columns


# Прогнозирует движение до выгорания ускорителей по стартовым условиям.
def integrate(times, launch, body, atmosphere, pad, *, thrust_factor=1., drag_area=None):
    """Advance position, inertial velocity, mass, scalar impulse and thrust delta-v."""
    radius, mu = body['radius_m'], body['mu_m3_s2']
    r0 = columns(pad, 'r')[0]
    omega = np.asarray(body['omega_rad_s'])
    if np.dot(np.cross(omega, r0), columns(pad, 'v')[0]) < 0:
        omega = -omega
    m0 = float(pad['mass_kg'][0])
    area = launch['drag_area_m2'] if drag_area is None else drag_area
    h_axis = atmosphere['height_m']
    engines = launch['engines']
    thrust_vac = thrust_factor * np.array(
        [e['count'] * e['throttle'] * e['vacuum_thrust_n'] for e in engines])
    isp_vac = np.array([e['vacuum_isp_s'] for e in engines])
    isp_sl = np.array([e['sea_level_isp_s'] for e in engines])
    # Расход каждого типа двигателя равен вакуумной тяге, делённой на g₀ и Isp.
    flow = thrust_vac / (G0 * isp_vac)
    for engine, rate in zip(engines, flow, strict=True):
        if 'solid_fuel_kg_per_engine' in engine:
            endurance = engine['count'] * engine['solid_fuel_kg_per_engine'] / rate
            if times[-1] > endurance:
                raise ValueError('Прогноз ограничен начальным участком до выгорания ускорителей')

    # Считает вектор ускорения, тягу, воздушную скорость и наклон.
    def forces(state):
        position, velocity = state[:3], state[3:6]
        distance = np.linalg.norm(position)
        height = distance - radius
        pressure = np.interp(height, h_axis, atmosphere['pressure_pa'])
        density = np.interp(height, h_axis, atmosphere['density_kg_m3'])
        # Удельный импульс меняется между вакуумным и наземным значениями с давлением.
        ratio = np.clip(pressure / launch['pressure_reference_pa'], 0., 1.)
        total_thrust = float(np.sum(thrust_vac * (1. + ratio * (isp_sl / isp_vac - 1.))))
        # Строим местные направления вверх и на восток в невращающихся осях Кербина.
        up = position / distance
        rotation_speed = np.cross(omega, position)
        east = rotation_speed / np.linalg.norm(rotation_speed)
        fraction = np.clip((height - launch['turn_begin_m'])
                           / (launch['turn_end_m'] - launch['turn_begin_m']), 0., 1.)
        pitch = np.deg2rad(max(launch['minimum_pitch_deg'], 90. - 86.*fraction**.75))
        pointing = np.sin(pitch) * up + np.cos(pitch) * east
        # Вычитаем вращение атмосферы. Сопротивление направлено против скорости относительно воздуха.
        air = velocity - rotation_speed
        drag = -0.5 * density * area * np.linalg.norm(air) * air
        # Основное уравнение движения: тяга и сопротивление на единицу массы плюс тяготение.
        acceleration = (total_thrust * pointing + drag) / state[6] - mu * up / distance**2
        return acceleration, total_thrust, np.linalg.norm(air), np.rad2deg(pitch)

    # Правая часть ОДУ для положения, скорости, массы, импульса и тяговой Δv.
    def rhs(_, state):
        acceleration, thrust, _, _ = forces(state)
        return np.r_[state[3:6], acceleration, -sum(flow), thrust, thrust/state[6]]

    state = np.r_[r0, np.cross(omega, r0), m0, 0., 0.]
    states = [state]
    for begin, end in zip(times[:-1], times[1:]):
        state = rk4(rhs, begin, state, end, launch['step_s'])
        states.append(state)
    states = np.array(states)
    _, thrust, air, pitch = zip(*(forces(state) for state in states), strict=True)
    return dict(height_m=np.linalg.norm(states[:, :3], axis=1)-radius,
                speed_m_s=np.linalg.norm(states[:, 3:6], axis=1),
                mass_kg=states[:, 6], impulse_ns=states[:, 7], thrust_dv_m_s=states[:, 8],
                thrust_n=np.array(thrust), air_speed_m_s=np.array(air),
                mass_flow_kg_s=np.full(len(times), flow.sum()), pitch_deg=np.array(pitch))


# Сравнивает шесть величин Python и KSP на общих отметках времени.
def compare_inputs(t, data, predicted, actual, atmosphere, output):
    density = np.interp(predicted['height_m'], atmosphere['height_m'],
                        atmosphere['density_kg_m3'])
    air = columns(data, 'v_air')
    measured = (
        centered_derivative(t, actual['speed_m_s']), data['mass_kg'] / 1000,
        data['flow_kg_s'], data['thrust_n'] / 1000,
        data['density_kg_m3'] * np.sum(air**2, axis=1) / 2000,
        integrate_trapezoid(t, data['thrust_n'] / data['mass_kg']),
    )
    computed = (
        centered_derivative(t, predicted['speed_m_s']), predicted['mass_kg'] / 1000,
        predicted['mass_flow_kg_s'], predicted['thrust_n'] / 1000,
        density * predicted['air_speed_m_s']**2 / 2000, predicted['thrust_dv_m_s'],
    )
    labels = ('Ускорение, м/с²', 'Масса, т', 'Расход, кг/с',
              'Тяга, кН', 'Динамическое давление, кПа', r'Тяговая $\Delta v$, м/с')
    keys = ('accel_m_s2', 'mass_t', 'flow_kg_s', 'thrust_kn', 'q_kpa', 'thrust_dv_m_s')
    fig, axes = axes_for('Первые 30 секунд: независимый прогноз и KSP', 2, 3)
    fig.set_size_inches(12.4, 6.0)
    errors = {}
    fields = {'elapsed_s': t}
    for ax, label, key, observed, modeled in zip(
            axes.flat, labels, keys, measured, computed, strict=True):
        ax.plot(t, observed, color=ORANGE, linewidth=2, label='Телеметрия KSP')
        ax.plot(t, modeled, color=BLUE, linestyle='--', label='Прогноз Python')
        ax.set_ylabel(label)
        fields[f'ksp_{key}'] = observed
        fields[f'prediction_{key}'] = modeled
        errors[key] = metrics((modeled-observed)[t > 10])
    axes.flat[0].legend(fontsize=8, loc='best')
    for ax in axes[-3:]:
        ax.set_xlabel('От первого отсчёта в полёте, с')
    save(fig, output/'flight_inputs_comparison')
    write_csv(output/'flight_inputs_comparison.csv', fields)
    (output/'flight_inputs_comparison_metrics.json').write_text(
        json.dumps(errors, indent=2), encoding='utf-8')


# Берёт предстартовый отсчёт, запускает прогноз и сохраняет сравнение с KSP.
def run(csv, inputs, atmosphere_path, output):
    launch = json.loads(inputs.read_text(encoding='utf-8'))
    body = json.loads(csv.with_suffix('.json').read_text(encoding='utf-8'))
    atmosphere = np.genfromtxt(atmosphere_path, names=True, delimiter=',')
    rows = np.genfromtxt(csv, names=True, delimiter=',', dtype=None, encoding='utf-8')
    pad = rows[(rows['situation'] == 'pre_launch') & (rows['thrust_n'] < 1.)][-1:]
    airborne = rows[rows['situation'] == 'flying']
    if not len(pad) or not len(airborne):
        raise ValueError('Нужны предстартовый отсчёт без тяги и начало полёта')
    first = airborne['ut_s'][0]
    observed = airborne[airborne['ut_s'] - first <= launch['duration_s']]
    times = observed['ut_s'] - first
    pred = integrate(times, launch, body, atmosphere, pad)
    actual = dict(height_m=np.linalg.norm(columns(observed, 'r'), axis=1)-body['radius_m'],
                  speed_m_s=np.linalg.norm(columns(observed, 'v'), axis=1),
                  mass_kg=observed['mass_kg'], thrust_n=observed['thrust_n'])
    sensitivities = {}
    variants = [
        ('thrust_minus_two_pct', .98, launch['drag_area_m2']),
        ('thrust_plus_two_pct', 1.02, launch['drag_area_m2']),
        ('area_minus_thirty_pct', 1., .7*launch['drag_area_m2']),
        ('area_plus_thirty_pct', 1., 1.3*launch['drag_area_m2']),
    ]
    # Меняем по одному параметру, чтобы оценить чувствительность прогноза.
    for label, factor, area in variants:
        case = integrate(times, launch, body, atmosphere, pad, thrust_factor=factor, drag_area=area)
        sensitivities[label] = {field: float(case[field][-1]-pred[field][-1])
                                for field in ('height_m', 'speed_m_s')}

    from flight_analysis import run as recorded_comparison
    recorded_metrics = output/'flight_30s_metrics.json'
    if not recorded_metrics.exists():
        recorded_comparison(csv, output, launch['duration_s'])
    calibrated = np.genfromtxt(output/'flight_30s_comparison.csv', names=True, delimiter=',')
    if not np.allclose(times, calibrated['elapsed_s']):
        raise ValueError('Сравнительные ряды имеют разные моменты времени')
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'independent_ascent.csv', {
        'elapsed_s': times, **{f'ksp_{key}': values for key, values in actual.items()},
        **{f'prediction_{key}': values for key, values in pred.items()},
    })
    # Метрики для сравнения с калиброванным расчётом считаем на общем участке после 10 с.
    holdout = times > 10
    summary = dict(duration_s=float(times[-1]), samples=int(len(times)),
                   calibration_samples=0, holdout_samples=int(holdout.sum()),
                   initial_mass_kg=float(pad['mass_kg'][0]),
                   initial_height_m=float(np.linalg.norm(columns(pad, 'r')[0])-body['radius_m']),
                   initial_thrust_n=float(pred['thrust_n'][0]),
                   steady_mass_flow_kg_s=float((pred['mass_kg'][0]-pred['mass_kg'][-1])/times[-1]),
                   impulse_ns=float(pred['impulse_ns'][-1]), thrust_dv_m_s=float(pred['thrust_dv_m_s'][-1]),
                   errors={key: metrics((pred[key]-actual[key])[holdout]) for key in actual},
                   sensitivity_at_end=sensitivities)
    (output/'independent_ascent_metrics.json').write_text(json.dumps(summary, indent=2))
    fig, axes = axes_for('Прогноз без подгонки по данным полёта H-IIA F26',2,2)
    for i, (key, units) in enumerate([('height_m','Высота, м'), ('speed_m_s','Орбитальная скорость, м/с')]):
        fitted = calibrated[f'calibrated_area_{key}']
        axes[i].plot(times, actual[key],color=ORANGE,label='Телеметрия KSP')
        axes[i].plot(times, pred[key],color=BLUE,ls='--',label='Независимый прогноз')
        axes[i].set_ylabel(units)
        axes[i+2].axhline(0,color=GRAY,lw=.7)
        axes[i+2].plot(times,pred[key]-actual[key],color=BLUE,label='Независимый прогноз')
        axes[i+2].plot(times,fitted-actual[key],color='#785b87',label='С измеренной массой и тягой')
        axes[i+2].set_ylabel('Ошибка высоты, м' if i == 0 else 'Ошибка скорости, м/с')
        axes[i+2].set_xlabel('От первого отсчёта в полёте, с')
    axes[0].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    save(fig,output/'independent_ascent')
    compare_inputs(times, observed, pred, actual, atmosphere, output)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path)
    parser.add_argument('--inputs',type=Path,default=Path('data/f26_launch_inputs.json'))
    parser.add_argument('--atmosphere',type=Path,default=Path('data/kerbin_atmosphere.csv'))
    parser.add_argument('--output',type=Path,default=Path('results/flight'))
    args = parser.parse_args()
    run(args.csv,args.inputs,args.atmosphere,args.output)
