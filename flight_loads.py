"""Generate full-flight acceleration and propulsion measurements."""
from pathlib import Path
import argparse
import json

import numpy as np
from analysis_utils import axes_for, BLUE, ORANGE, GRAY, save, write_csv
from replay import calculate, columns


# Вычисляет накопленный интеграл методом трапеций на сетке времени KSP.
def integrate_trapezoid(t, values):
    return np.r_[0., np.cumsum(np.diff(t)*(values[1:]+values[:-1])/2.)]


# Оценивает производную по центрированному окну, сокращая его у краёв ряда.
def centered_derivative(t, values, half_window_s=.5):
    """Difference over 1 s with shortened windows at the ends."""
    low = np.maximum(t[0],t-half_window_s)
    high = np.minimum(t[-1],t+half_window_s)
    return (np.interp(high,t,values)-np.interp(low,t,values))/(high-low)


# Сохраняет скачки массы по стадиям и проверяет итоговую орбиту.
def summarize_flight(rows, data, t, mass, thrust, velocity, metadata, events, output):
    stage_changes = np.flatnonzero(data['stage'][1:] != data['stage'][:-1]) + 1
    stage_events = []
    stage_names = {3:'Сброс ускорителей', 2:'Сброс обтекателя',
                   1:'Разделение ступеней', 0:'Отделение зонда'}
    for i in stage_changes:
        name = stage_names.get(int(data['stage'][i]), 'Смена стадии')
        stage_events.append({'name':name,'t_s':float(t[i]),'mass_delta_kg':float(mass[i]-mass[i-1])})
    h_a, h_p = float(data['apo_m'][-1]), float(data['peri_m'][-1])
    summary = dict(source=metadata['source'], vessel=metadata['vessel'], samples=len(rows), flight_samples=len(data),
                   duration_s=float(t[-1]), final_apo_m=h_a, final_peri_m=h_p,
                   final_altitude_m=float(data['altitude_m'][-1]),
                   final_speed_m_s=float(velocity[-1]), final_situation=str(data['situation'][-1]),
                   max_altitude_m=float(np.max(data['altitude_m'])), initial_mass_kg=float(rows['mass_kg'][0]),
                   final_mass_kg=float(mass[-1]), final_thrust_n=float(thrust[-1]),
                   stage_events=stage_events, outcome=events['outcome'],
                   orbit_verified=bool(h_p > 70000 and np.isfinite(h_a) and data['situation'][-1] == 'orbiting' and thrust[-1] < 1.))
    (output/'flight_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


# Строит графики нагрузок и записывает параметры полного запуска.
def run(csv, events_path, output):
    rows = np.genfromtxt(csv,names=True,delimiter=',',dtype=None,encoding='utf-8')
    config = json.loads(events_path.read_text(encoding='utf-8'))
    t = rows['ut_s']-config['liftoff_ut_s']
    mask = t >= 0
    data,t = rows[mask],t[mask]
    thrust = data['thrust_n']
    mass = data['mass_kg']
    speed = np.linalg.norm(columns(data,'v'),axis=1)
    # Сравниваем изменение модуля скорости с тяговым ускорением T/m.
    acceleration = centered_derivative(t,speed)
    thrust_acceleration = thrust/mass
    # Интеграл T/m даёт тяговую Δv, а интеграл T — импульс тяги.
    delta_v = integrate_trapezoid(t,thrust_acceleration)
    impulse = integrate_trapezoid(t,thrust)
    fields = {
        'elapsed_s':t,'orbital_speed_derivative_m_s2':acceleration,
        'thrust_acceleration_m_s2':thrust_acceleration,'mass_kg':mass,
        'engine_mass_flow_kg_s':data['flow_kg_s'],'thrust_n':thrust,
        'thrust_delta_v_m_s':delta_v,'thrust_impulse_ns':impulse,
    }
    output.mkdir(parents=True,exist_ok=True)
    metadata = json.loads(csv.with_suffix('.json').read_text(encoding='utf-8'))
    summarize_flight(rows, data, t, mass, thrust, speed, metadata, config, output)
    reconstructed = calculate(data, metadata, area=0., measured_aero=True)
    modeled_acceleration = centered_derivative(t, reconstructed['speed_m_s'])
    fields['reconstructed_acceleration_m_s2'] = modeled_acceleration
    write_csv(output/'flight_loads.csv', fields)
    fig,axes = axes_for('Ускорение и работа двигателей H-IIA F26',3,2)
    panels = [
        ('Изменение скорости, м/с²',acceleration),
        ('Масса, т',mass/1000),
        ('Расход через двигатели, кг/с',data['flow_kg_s']),
        ('Суммарная тяга, кН',thrust/1000),
        ('Тяговая Δv, м/с',delta_v),
        ('Интеграл тяги, МН·с',impulse/1e6),
    ]
    for ax,(label,values) in zip(axes,panels,strict=True):
        ax.plot(t,values,color=BLUE)
        ax.set_ylabel(label)
        for event in config['events']:
            if event['stage'] in (3,2,1,0) and 'включение' not in event['name'].lower():
                ax.axvline(event['t_s'],color=ORANGE,alpha=.5,lw=.9)
    axes[0].lines[0].set_label('Изменение скорости KSP')
    axes[0].plot(t, modeled_acceleration, color=ORANGE, lw=1.2, ls='--',
                 label='Реконструкция, силы KSP')
    axes[0].plot(t,thrust_acceleration,color=GRAY,lw=1.,ls=':',label='Тяга / масса')
    axes[0].legend(fontsize=8)
    for ax in axes[-2:]:
        ax.set_xlabel('От отрыва, с')
    save(fig,output/'flight_loads')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('csv',type=Path)
    cli.add_argument('events',type=Path)
    cli.add_argument('--output',type=Path,default=Path('results/flight'))
    args = cli.parse_args()
    run(args.csv,args.events,args.output)
