"""Tests for the independent forecast, measurement handling and F26 evidence."""
import json
from pathlib import Path
import unittest

import numpy as np
from explain_replay import drag_components
from flight_loads import centered_derivative, integrate_trapezoid
from predict_ascent import integrate

DATA = Path(__file__).resolve().parent/'data'
CSV = DATA/'flight/flight.csv'


class F26Tests(unittest.TestCase):
    # Один раз загружает исходные данные и рассчитывает базовую траекторию.
    @classmethod
    def setUpClass(cls):
        cls.launch = json.loads((DATA/'f26_launch_inputs.json').read_text(encoding='utf-8'))
        cls.body = json.loads(CSV.with_suffix('.json').read_text(encoding='utf-8'))
        cls.atmosphere = np.genfromtxt(DATA/'kerbin_atmosphere.csv', names=True, delimiter=',')
        cls.rows = np.genfromtxt(CSV, names=True, delimiter=',', dtype=None, encoding='utf-8')
        cls.pad = cls.rows[(cls.rows['situation']=='pre_launch') & (cls.rows['thrust_n']<1.)][-1:]
        cls.times = np.linspace(0,30,61)
        cls.result = integrate(cls.times,cls.launch,cls.body,cls.atmosphere,cls.pad)

    # Проверяет равномерный расход и интеграл тяги.
    def test_constant_flow_and_impulse(self):
        mass = self.result['mass_kg']
        steps = np.diff(mass)
        np.testing.assert_allclose(steps, steps[0], rtol=1e-10)
        self.assertAlmostEqual(mass[0],self.pad['mass_kg'][0])
        estimate = integrate_trapezoid(self.times,self.result['thrust_n'])[-1]
        self.assertLess(abs(estimate/self.result['impulse_ns'][-1]-1.), 2e-6)

    # Проверяет снижение высоты и скорости при увеличении сопротивления.
    def test_drag_reduces_predicted_height_and_speed(self):
        higher_drag = integrate(self.times,self.launch,self.body,self.atmosphere,self.pad,drag_area=13.)
        for field in ('height_m','speed_m_s'):
            self.assertLess(higher_drag[field][-1],self.result[field][-1])

    # Проверяет устойчивость высоты и скорости при уменьшении шага.
    def test_ascent_converges_on_step_halving(self):
        finer = integrate(self.times,{**self.launch,'step_s':.05},self.body,self.atmosphere,self.pad)
        self.assertLess(abs(finer['height_m'][-1]-self.result['height_m'][-1]),.02)
        self.assertLess(abs(finer['speed_m_s'][-1]-self.result['speed_m_s'][-1]),.002)

    # Проверяет восстановление полной силы из двух проекций.
    def test_projection_preserves_aerodynamic_vector(self):
        force = np.array([[-3.,4.,0.],[1.,2.,3.]])
        air = np.array([[30.,0.,0.],[0.,0.,0.]])
        parallel,transverse,drag = drag_components(force,air)
        np.testing.assert_allclose(parallel+transverse,force)
        np.testing.assert_allclose(np.sum(transverse*air,axis=1),0.)
        np.testing.assert_allclose(drag,[3.,0.])

    # Проверяет производную линейной функции на неравномерной сетке.
    def test_derivative_with_irregular_sampling(self):
        times = np.array([0.,.26,.51,.73,1.05,1.2])
        np.testing.assert_allclose(centered_derivative(times,7.+4.*times),4.)

    # Проверяет последовательность стадий, орбиту и раскрытие панелей по данным KSP.
    def test_game_record_reaches_orbit_and_releases_probe(self):
        rows=self.rows
        self.assertTrue(np.all(np.diff(rows['ut_s'])>0))
        self.assertEqual(list(dict.fromkeys(rows['stage'])),[5,4,3,2,1,0])
        self.assertGreater(rows['peri_m'][-1],70000.)
        self.assertEqual(rows['situation'][-1],'orbiting')
        state=json.loads((CSV.parent/'probe_state.json').read_text(encoding='utf-8'))
        self.assertEqual(state['panels_deployed'],[True,True])
