"""Flight script for the H-IIA F26 replica in the KSP 1 game."""
from pathlib import Path
import argparse
import json
import math
import time

import krpc
from krpc.ksp.spacecenter import CameraMode, VesselSituation
from krpc.services.krpc import GameScene

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('out', type=Path)
parser.add_argument('--turn-end', type=float, default=48000.)
options = parser.parse_args()
out = options.out.resolve()
out.mkdir(parents=True, exist_ok=True)

# Подключаемся к KSP и проверяем аппарат, небесное тело и стартовую стадию.
with krpc.connect(name='Hayabusa2 KSP-only flight control', address='127.0.0.1') as connection:
    sc = connection.space_center
    vessel = sc.active_vessel
    if (connection.krpc.game_scene != GameScene.flight
        or vessel.name != 'H-IIA F26 Hayabusa2'
        or vessel.orbit.body.name != 'Kerbin'
        or vessel.control.current_stage != 5):
        raise SystemExit('Ожидалась H-IIA F26 Hayabusa2 на площадке Кербина с пятью стадиями')
    body = vessel.orbit.body
    orbit = vessel.orbit
    control = vessel.control
    attitude = vessel.auto_pilot
    flight = vessel.flight()
    altitude = connection.add_stream(getattr, flight, 'mean_altitude')
    pitch_actual = connection.add_stream(getattr, flight, 'pitch')
    clock = connection.add_stream(getattr, sc, 'ut')
    apo = connection.add_stream(getattr, orbit, 'apoapsis_altitude')
    peri = connection.add_stream(getattr, orbit, 'periapsis_altitude')
    time_to_apo = connection.add_stream(getattr, orbit, 'time_to_apoapsis')
    boosters = [e for e in vessel.parts.engines if e.part.name == 'solidBooster1-1']
    launch_engines = [e for e in vessel.parts.engines if e.part.stage == 4 and e not in boosters]
    vacuum_engines = [e for e in vessel.parts.engines if e.part.stage == 1]
    if (len(boosters), len(launch_engines), len(vacuum_engines)) != (2, 1, 1):
        raise SystemExit('Ожидались два ускорителя и по одному двигателю на каждой ступени')
    sc.camera.distance = 48.
    sc.camera.heading = 45.
    sc.camera.pitch = 3.
    control.sas = False
    # Задаём наклон и курс в местной системе, связанной с поверхностью.
    attitude.reference_frame = vessel.surface_reference_frame
    attitude.target_pitch_and_heading(90., 90.)
    attitude.engaged = True
    time.sleep(2)
    if abs(pitch_actual() - 90) > 10:
        raise RuntimeError(f'На площадке наклон {pitch_actual():.1f}°')
    sc.screenshot(str(out / '02_pad.png'))
    time.sleep(2)
    control.throttle = .58
    control.activate_next_stage()
    start = clock()
    print('LIFTOFF',start, 'mass',vessel.mass,flush=True)
    still_deadline = time.monotonic() + 430
    staged = False
    boosters_separated = False
    dumped_fairing = False
    coast = False
    orbit_burn = False
    outcome = 'time_limit'
    thumb = set()
    log = []
    last_print = -10
    last_pitch = 90.
    last_throttle = .58
    events = [{'name':'Старт', 't_s':0., 'stage':4}]
    try:
        while time.monotonic() < still_deadline:
            met = clock() - start
            h = altitude()
            a, p, eta = apo(), peri(), time_to_apo()
            if met - last_print >= 5:
                last_print = met
                row = dict(t=round(met,2), alt=round(h), apo=round(a) if math.isfinite(a) else None,
                           peri=round(p) if math.isfinite(p) else None, tta=round(eta,1),
                           actual_pitch=round(pitch_actual(),1), target_pitch=round(last_pitch,1),
                           throttle=round(last_throttle,2), stage=control.current_stage)
                log.append(row)
                print(row, flush=True)
            if met > 5 and 'liftoff' not in thumb:
                sc.screenshot(str(out / '03_liftoff.png'))
                thumb.add('liftoff')
            if h > 18000 and 'climb' not in thumb:
                sc.screenshot(str(out / '04_climb.png'))
                thumb.add('climb')
            if met > 10 and (h < 28 or vessel.situation == VesselSituation.splashed):
                outcome = 'ended_at_surface'
                break
            # Сбрасываем ускорители после выработки их топлива.
            if met > 10 and not boosters_separated and not any(e.has_fuel for e in boosters):
                control.activate_next_stage()
                boosters_separated = True
                events.append({'name':'Сброс ускорителей', 't_s':met, 'stage':3})
                print('BOOSTERS JETTISON', met, flush=True)
                time.sleep(.65)
                sc.screenshot(str(out / '04a_booster_drop.png'))
            # Следим за высотой для сброса обтекателя.
            if boosters_separated and not dumped_fairing and h > 46500:
                control.activate_next_stage()
                dumped_fairing = True
                events.append({'name':'Сброс обтекателя','t_s':met,'stage':2})
                time.sleep(1.0)
                sc.screenshot(str(out / '05_fairing.png'))
            # После выработки топлива отделяем первую ступень и запускаем вторую.
            if dumped_fairing and not staged and not any(e.has_fuel for e in launch_engines):
                control.activate_next_stage()
                staged = True
                events.append({'name':'Разделение ступеней и запуск второй ступени','t_s':met,'stage':1})
                time.sleep(.65)
                sc.screenshot(str(out / '06_separation.png'))
                print('SECOND STAGE',met, flush=True)
            if staged and not any(e.has_fuel for e in vacuum_engines):
                outcome = 'fuel_exhausted'
                break
            # После подъёма апоцентра переходим к полёту с выключенной тягой.
            if staged and a >= 88000 and not coast:
                coast = True
                sc.screenshot(str(out / '07_coast.png'))
            if coast and not orbit_burn and (eta < 42 or (eta > 900 and h > 67000)):
                orbit_burn = True
                events.append({'name':'Повторное включение второй ступени','t_s':met,'stage':1})
                print('CIRCULARIZATION',met, flush=True)
            # У апоцентра вторым включением двигателя поднимаем перицентр.
            if orbit_burn:
                pitch = min(16., max(-9., (30 - eta) * .75))
                throttle = min(1., max(.08, (83000.-p)/19000.))
                if p >= 75500 and h > 69500:
                    outcome = 'orbit_above_atmosphere'
                    break
            elif coast:
                pitch, throttle = 0., 0.
            else:
                # При подъёме уменьшаем угол наклона по мере роста высоты.
                fraction = max(0., min(1., (h-160.)/(options.turn_end-160.)))
                pitch = 90. - 86.*fraction**.75
                if not boosters_separated:
                    pitch=max(pitch,77.)
                if eta < 14 and h > 11000:
                    pitch = max(pitch, 19.)
                throttle = .58 if not boosters_separated else 1.
            if abs(last_pitch-pitch) > .3:
                attitude.target_pitch_and_heading(pitch,90.)
                last_pitch = pitch
            if abs(last_throttle-throttle) > .025:
                control.throttle = throttle
                last_throttle = throttle
            time.sleep(.2)
    finally:
        try:
            control.throttle = 0.
            attitude.engaged = False
        finally:
            (out / 'flight_events.json').write_text(json.dumps({
                'source':'flight on stock Kerbin in KSP 1.12.5 with kRPC 0.8.0',
                'outcome':outcome,'liftoff_ut_s':start,'events':events,'last_statuses':log},
                indent=2, allow_nan=False))
    time.sleep(1)
    sc.screenshot(str(out / '08_end_flight.png'))
    # После выхода на орбиту отделяем зонд и раскрываем солнечные панели.
    if outcome == 'orbit_above_atmosphere':
        sc.save('H-IIA_F26_Orbit')
        control.activate_next_stage()
        events.append({'name':'Отделение зонда','t_s':clock()-start,'stage':0})
        event_path=out / 'flight_events.json'
        result=json.loads(event_path.read_text())
        result['events']=events
        event_path.write_text(json.dumps(result,ensure_ascii=False,indent=2))
        time.sleep(2)
        for panel in vessel.parts.solar_panels:
            panel.deployed = True
        time.sleep(4)
        sc.screenshot(str(out / '08a_probe.png'))
    sc.camera.mode = CameraMode.map
    time.sleep(1)
    sc.screenshot(str(out / '09_map.png'))
    try:
        sc.save('H-IIA_F26_Hayabusa2_Flight')
    except Exception as error:
        print('Save:', error)
    print('OUTCOME',outcome,'Ap',apo(),'Pe',peri(),flush=True)
    time.sleep(5)
