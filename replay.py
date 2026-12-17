"""Integrate motion from measured mass, thrust and aerodynamic inputs."""
import numpy as np
from model import rk4, apsides


# Собирает координаты x, y, z в вектор для каждой строки телеметрии.
def columns(data, prefix):
    return np.column_stack([data[f'{prefix}_{axis}'] for axis in 'xyz'])


# Восстанавливает траекторию по журналу массы, тяги и аэродинамики KSP.
def calculate(data, meta, area, measured_aero=False):
    radius, mu = meta['radius_m'], meta['mu_m3_s2']
    t = data['ut_s'] - data['ut_s'][0]
    position, velocity = columns(data, 'r'), columns(data, 'v')
    thrust, aero = columns(data, 'thrust'), columns(data, 'aero')
    mass, density = data['mass_kg'], data['density_kg_m3']
    omega = np.asarray(meta['omega_rad_s'])
    if np.any(np.diff(t) <= 0) or np.any(mass <= 0) or np.any(density < 0):
        raise ValueError('Некорректное время, масса или плотность в журнале')
    game_air_velocity = velocity - columns(data, 'v_air')
    if np.sum(np.cross(omega, position) * game_air_velocity) < 0:
        omega = -omega
    state = np.r_[position[0], velocity[0], 0., 0.]
    states = [state]
    events = []
    for i, dt in enumerate(np.diff(t)):
        start, end = t[i:i+2]
        expected_loss = max(data['flow_kg_s'][i:i+2]) * dt
        dropped = mass[i] - mass[i+1] > expected_loss + max(3, .003 * mass[i])
        event = data['stage'][i] != data['stage'][i+1] or dropped
        if event:
            events.append({'time_s': float(end), 'left_s': float(start),
                           'mass_delta_kg': float(mass[i+1] - mass[i]),
                           'stage_before': int(data['stage'][i]),
                           'stage_after': int(data['stage'][i+1])})

        # При разделении не растягиваем скачок массы и сил на весь интервал.
        j = i if event else i + 1

        # Интерполирует входы и вычисляет правую часть ОДУ между отсчётами.
        def rhs(instant, y):
            fraction = (instant - start) / dt
            m = (1 - fraction) * mass[i] + fraction * mass[j]
            u = (1 - fraction) * thrust[i] + fraction * thrust[j]
            rho = (1 - fraction) * density[i] + fraction * density[i+1]
            r, v = y[:3], y[3:6]
            r_norm = np.linalg.norm(r)
            if r_norm < radius - 2000:
                raise ValueError('Расчёт пересёк поверхность. Ограничьте интервал полёта.')
            air = v - np.cross(omega, r)
            air_speed = np.linalg.norm(air)
            force = ((1 - fraction) * aero[i] + fraction * aero[j] if measured_aero
                     else -0.5 * rho * area * air_speed * air)
            # Вектор тяготения направлен к центру. Куб нормы даёт модуль μ / r².
            acceleration = (u + force) / m - mu * r / r_norm**3
            return np.r_[v, acceleration, np.linalg.norm(u) / m, air_speed]

        state = rk4(rhs, start, state, end, .25)
        states.append(state)
    states = np.array(states)
    heights = np.linalg.norm(states[:, :3], axis=1) - radius
    speed = np.linalg.norm(states[:, 3:6], axis=1)
    air = states[:, 3:6] - np.cross(omega, states[:, :3])
    air_speed = np.linalg.norm(air, axis=1)
    orbits = np.array([apsides(s[:3], s[3:6], mu, radius) for s in states])
    return dict(position_m=states[:, :3], height_m=heights, speed_m_s=speed, speed_air_m_s=air_speed,
                peri_m=orbits[:, 0], apo_m=orbits[:, 1], dv_m_s=states[:, 6],
                path_m=states[:, 7], events=events)


