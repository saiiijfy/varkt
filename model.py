"""Numerical routines for the classroom KSP case study. All dynamics use SI."""
from math import ceil
import numpy as np

KERBIN_MU = 3.5316e12
KERBIN_RADIUS = 600_000.0
G0 = 9.80665


# Интегрирует систему методом Рунге — Кутты 4-го порядка от t0 до t1.
def rk4(rhs, t0, state, t1, max_step):
    """Advance with fixed steps, landing exactly on the observation boundary."""
    count = max(1, ceil((t1 - t0) / max_step))
    dt = (t1 - t0) / count
    for index in range(count):
        t = t0 + index * dt
        # Оцениваем производную в начале, дважды в середине и в конце шага.
        k1 = rhs(t, state)
        k2 = rhs(t + dt / 2, state + dt * k1 / 2)
        k3 = rhs(t + dt / 2, state + dt * k2 / 2)
        k4 = rhs(t + dt, state + dt * k3)
        state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return state


# Считает контрольный вертикальный подъём с переменной массой.
def vertical(times, p, drag_area, max_step=0.25):
    """Vertical increment, speed, carried mass, integrated thrust increment."""
    # Вычисляет тягу, тяготение, сопротивление и центробежную поправку.
    def forces(state):
        z, speed, mass, _ = state
        radius = KERBIN_RADIUS + p['z_reference_m'] + z
        gravity = KERBIN_MU / radius**2
        pressure = p['p_start_pa'] * np.exp(-z / p['scale_height_m'])
        density = pressure / (p['gas_constant_j_kg_k'] * p['temperature_k'])
        thrust = p['thrust_vac_n'] - p['pressure_area_m2'] * pressure
        drag = 0.5 * density * drag_area * abs(speed) * speed
        centrifugal = p.get('omega_rad_s', 0.)**2 * radius
        return thrust, gravity, drag, centrifugal

    # Возвращает производные высоты, скорости, массы и тяговой Δv.
    def rhs(_, state):
        _, speed, mass, _ = state
        if mass <= 0:
            raise ValueError('Модель активного участка исчерпала допустимую массу')
        thrust, gravity, drag, centrifugal = forces(state)
        return np.array([speed, (thrust - drag) / mass - gravity + centrifugal,
                         -p['flow_kg_s'], thrust / mass])

    state = np.array([0., p['velocity_initial_m_s'], p['mass_initial_kg'], 0.])
    states = [state]
    for start, end in zip(times[:-1], times[1:]):
        state = rk4(rhs, start, state, end, max_step)
        states.append(state)
    states = np.array(states)
    thrust, gravity, drag, centrifugal = forces(states.T)
    z, speed, mass, dv = states.T
    return dict(height_m=z, speed_m_s=speed, mass_kg=mass,
                acceleration_m_s2=(thrust - drag) / mass - gravity + centrifugal,
                thrust_n=thrust, twr=thrust / (mass * gravity),
                flow_kg_s=np.full(len(z), p['flow_kg_s']),
                dv_m_s=dv, kinetic_j=0.5 * mass * speed**2, drag_n=drag)


# Находит высоты перицентра и апоцентра по положению и скорости.
def apsides(position, velocity, mu, radius):
    """Osculating heights, including negative periapsis and unbound apoapsis."""
    distance = np.linalg.norm(position)
    momentum2 = np.linalg.norm(np.cross(position, velocity))**2
    energy = np.dot(velocity, velocity) / 2 - mu / distance
    # Под корнем — выражение через удельную энергию и квадрат момента импульса.
    eccentricity = np.sqrt(max(0, 1 + 2 * energy * momentum2 / mu**2))
    parameter = momentum2 / mu
    peri = parameter / (1 + eccentricity) - radius
    apo = parameter / (1 - eccentricity) - radius if eccentricity < 1 else np.nan
    return peri, apo
