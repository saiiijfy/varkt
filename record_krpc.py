"""Read-only recorder for a stock Kerbin flight with the KSP 1 kRPC server."""
import argparse
import csv
import json
from pathlib import Path
import time

import krpc
import numpy as np
from model import G0

VECTOR_NAMES = ('r', 'v', 'v_air', 'thrust', 'aero')
FIELDS = ['ut_s', 'rpc_span_s', 'stage', 'situation', 'mass_kg', 'altitude_m',
          'density_kg_m3', 'thrust_n', 'flow_kg_s', 'apo_m', 'peri_m',
          'dv_remaining_m_s', 'surface_speed_m_s']
FIELDS += [f'{name}_{axis}' for name in VECTOR_NAMES for axis in 'xyz']


# Записывает телеметрию KSP в CSV, а параметры Кербина и системы отсчёта — в JSON.
def record(path, seconds, period):
    with krpc.connect(name='Hayabusa2 Kerbin telemetry', address='127.0.0.1') as conn:
        sc = conn.space_center
        vessel = sc.active_vessel
        if vessel is None:
            raise RuntimeError('Откройте ракету на стартовой площадке KSP 1')
        body = vessel.orbit.body
        if body.name != 'Kerbin':
            raise RuntimeError('Регистратор предназначен только для игрового Кербина')
        # Положение, скорость и силы записываем в невращающихся осях с началом в центре Кербина.
        frame = body.non_rotating_reference_frame
        rotating = body.reference_frame
        flight = vessel.flight(frame)
        radius = body.equatorial_radius
        mu = body.gravitational_parameter
        omega = np.asarray(body.angular_velocity(frame))
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = path.with_suffix('.json')
        if meta.exists():
            raise FileExistsError(meta)
        with path.open('x', newline='', encoding='utf-8') as file:
            meta.write_text(json.dumps({
                'source': 'KSP 1 / kRPC', 'body': body.name, 'vessel': vessel.name,
                'radius_m': radius, 'mu_m3_s2': mu, 'omega_rad_s': omega.tolist(),
                'frame': 'Kerbin non-rotating', 'requested_period_s': period,
            }, indent=2), encoding='utf-8')
            writer = csv.writer(file)
            writer.writerow(FIELDS)
            until = time.monotonic() + seconds
            previous = -np.inf
            print(f'Запись {vessel.name}. Стартуйте в игре. Ctrl+C завершает запись.')
            while time.monotonic() < until:
                wall = time.monotonic()
                if vessel.orbit.body.name != 'Kerbin' or sc.active_vessel != vessel:
                    print('Активный аппарат или небесное тело изменилось. Запись завершена.')
                    break
                if sc.physics_warp_factor or sc.rails_warp_factor:
                    raise RuntimeError('Отключите ускорение времени и запишите новый прогон')
                start = sc.ut
                stage = vessel.control.current_stage
                situation = vessel.situation.name
                orbit = vessel.orbit
                position = vessel.position(frame)
                velocity = vessel.velocity(frame)
                # Берём скорость в системе, вращающейся с Кербином, и поворачиваем её компоненты в общие оси.
                air_relative = sc.transform_direction(vessel.velocity(rotating), rotating, frame)
                aero = flight.aerodynamic_force
                thrust = np.zeros(3)
                total_thrust = 0.
                flow = 0.
                # Складываем тягу сопел как векторы. Расход оцениваем по тяге и удельному импульсу.
                for engine in vessel.parts.engines:
                    engine_thrust = engine.thrust
                    if engine_thrust <= 0:
                        continue
                    total_thrust += engine_thrust
                    isp = engine.specific_impulse
                    if isp > 0:
                        flow += engine_thrust / (G0 * isp)
                    for thruster in engine.thrusters:
                        thrust += thruster.thrust * np.asarray(thruster.thrust_direction(frame))
                scalars = [stage, situation, vessel.mass, flight.mean_altitude,
                           flight.atmosphere_density, total_thrust, flow,
                           orbit.apoapsis_altitude, orbit.periapsis_altitude,
                           vessel.delta_v if vessel.delta_v_ready else np.nan,
                           np.linalg.norm(air_relative)]
                end = sc.ut

                # Пропускаем повтор времени и отсчёт, внутри которого сменилась стадия.
                if end > previous and stage == vessel.control.current_stage:
                    writer.writerow([end, end-start, *scalars, *position, *velocity,
                                     *air_relative, *thrust, *aero])
                    file.flush()
                    previous = end
                time.sleep(max(0., period - (time.monotonic() - wall)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('csv', type=Path)
    cli.add_argument('--seconds', type=float, default=540)
    cli.add_argument('--period', type=float, default=0.25)
    args = cli.parse_args()
    if args.seconds <= 0 or args.period <= 0 or args.csv.suffix.lower() != '.csv':
        cli.error('Нужны положительные интервалы и выходной файл .csv')
    try:
        record(args.csv, args.seconds, args.period)
    except KeyboardInterrupt:
        print('\nЗаписанные строки сохранены.')
    except (OSError, RuntimeError) as error:
        cli.exit(1, f'{error}\nПроверьте, что сервер kRPC запущен в KSP 1.\n')
