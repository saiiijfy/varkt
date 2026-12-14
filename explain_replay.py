"""Isolate aerodynamic terms and quantify uncertainty against one real KSP run."""
import argparse
import json
from pathlib import Path

import numpy as np
from analysis_utils import axes_for, BLUE, ORANGE, GRAY, metrics, save, write_csv
from replay import calculate, columns


def drag_components(aero, air):
    speed = np.linalg.norm(air, axis=1)
    unit = np.divide(air, speed[:, None], out=np.zeros_like(air), where=speed[:, None] > 1e-8)
    projection = np.sum(aero * unit, axis=1)
    parallel = projection[:, None] * unit
    return parallel, aero-parallel, -projection


def run(csv, output):
    meta = json.loads(csv.with_suffix('.json').read_text(encoding='utf-8'))
    rows = np.genfromtxt(csv,names=True,delimiter=',',dtype=None,encoding='utf-8')
    data = rows[np.isin(rows['situation'], ['flying','sub_orbital','orbiting'])]
    t = data['ut_s']-data['ut_s'][0]
    air = columns(data,'v_air')
    aero = columns(data,'aero')
    parallel, transverse, drag = drag_components(aero, air)
    pressure = .5 * data['density_kg_m3'] * np.sum(air**2,axis=1)
    fit = json.loads((output/'flight_30s_metrics.json').read_text(encoding='utf-8'))
    area = fit['area_m2']
    longitudinal = data.copy()
    for i,axis in enumerate('xyz'):
        longitudinal['aero_'+axis] = parallel[:,i]
    position = columns(data,'r')
    actual = dict(height_m=np.linalg.norm(position,axis=1)-meta['radius_m'],
                  speed_m_s=np.linalg.norm(columns(data,'v'),axis=1))
    models = {
       'constant_area': calculate(data,meta,area),
       'logged_parallel': calculate(longitudinal,meta,area,measured_aero=True),
       'logged_vector': calculate(data,meta,area,measured_aero=True),
    }
    event_brackets = models['constant_area']['events']
    angle = np.rad2deg(np.arctan2(np.linalg.norm(transverse,axis=1),drag))
    stage_rows = []
    for stage in dict.fromkeys(data['stage']):
        mask = data['stage']==stage
        usable = mask & (pressure>1000) & (drag>=0)
        estimate = None
        if usable.sum() >= 3:
            estimate = float(np.dot(pressure[usable],drag[usable])/np.dot(pressure[usable],pressure[usable]))
        stage_rows.append(dict(stage=int(stage), n=int(mask.sum()), fit_count=int(usable.sum()),
                               diagnostic_area_m2=estimate,
                               max_q_pa=float(np.max(pressure[mask])),
                               max_transverse_n=float(np.max(np.linalg.norm(transverse[mask],axis=1)))))
    errors = {label:{field:metrics(prediction[field]-actual[field]) for field in actual}
              for label,prediction in models.items()}
    idx = int(np.argmax(pressure))
    impulse = float(np.trapezoid(data['thrust_n'], t) if hasattr(np,'trapezoid') else np.trapz(data['thrust_n'],t))
    transverse_norm = np.linalg.norm(transverse,axis=1)
    transverse_peak = int(np.argmax(transverse_norm))
    summary = dict(errors=errors, stages=stage_rows, max_q_pa=float(pressure[idx]), max_q_t_s=float(t[idx]),
                   max_q_height_m=float(actual['height_m'][idx]),
                   max_transverse_force_n=float(transverse_norm[transverse_peak]),
                   max_transverse_t_s=float(t[transverse_peak]),
                   time_base='first in-flight sample',
                   stage_max_bracket_s=max((item['time_s']-item['left_s'] for item in event_brackets),default=0),
                   max_rpc_span_s=float(np.max(data['rpc_span_s'])),
                   total_thrust_impulse_ns=impulse,
                   thrust_dv_m_s=float(models['logged_vector']['dv_m_s'][-1]))
    (output/'replay_diagnostics.json').write_text(json.dumps(summary,indent=2))
    write_csv(output/'replay_diagnostics.csv',dict(
        elapsed_s=t, stage=data['stage'], dynamic_pressure_pa=pressure,parallel_drag_n=drag,
        perpendicular_force_n=np.linalg.norm(transverse,axis=1),force_angle_deg=angle,
        **{f'{name}_{key}_error': pred[key]-actual[key] for name,pred in models.items() for key in actual}))
    labels=['Постоянное CᴅA','Измеренная продольная сила','Полный вектор силы KSP']
    colors=[BLUE,ORANGE,'#5b7055']

    fig,axes = axes_for('Полный полёт • влияние аэродинамической модели',2,1)
    for ax,key,units,linear in zip(axes,actual,('Ошибка высоты, м','Ошибка скорости, м/с'),(300,3),strict=True):
        ax.set_yscale('symlog',linthresh=linear)
        ax.axhline(0,color=GRAY,lw=.6)
        for event in event_brackets:
            ax.axvline(event['time_s'],lw=.8,color='#a5a9ae',ls='--')
        for (name,pred),label,color in zip(models.items(),labels,colors,strict=True):
            ax.plot(t,pred[key]-actual[key],label=label,color=color)
        ax.set_ylabel(units)
    axes[0].legend(fontsize=8, loc='upper left')
    labels_by_stage = {3:'Ускорители',2:'Обтекатель',1:'I ступень',0:'Зонд'}
    text_events = []
    for event in event_brackets:
        label = labels_by_stage.get(event['stage_after'],'Разделение')
        moment = event['time_s']
        if text_events and moment-text_events[-1][0] < 4.:
            previous_moment,previous_label = text_events.pop()
            text_events.append(((moment+previous_moment)/2,f'{previous_label}, {label}'))
        else:
            text_events.append((moment,label))
    for moment,label in text_events:
        axes[1].annotate(label,(moment,.96),xycoords=axes[1].get_xaxis_transform(),
                         rotation=90,ha='right',va='top',fontsize=8)
    axes[1].set_xlabel('От первого отсчёта в полёте, с')
    save(fig,output/'fullflight_errors')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path)
    parser.add_argument('--output',type=Path,default=Path('results/flight'))
    args = parser.parse_args()
    run(args.csv,args.output)
