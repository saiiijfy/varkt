import unittest

import numpy as np

from model import KERBIN_MU, KERBIN_RADIUS, apsides, rk4, vertical
from record_krpc import FIELDS
from replay import calculate

class ModelTests(unittest.TestCase):
    # Проверяет порядок сходимости RK4 на уравнении с точным решением.
    def test_rk4_converges(self):
        rhs = lambda _, y: y
        target = np.e
        initial = np.array([1.])
        errors = [abs(rk4(rhs, 0, initial, 1, step)[0] - target) for step in (.25, .125, .0625)]
        self.assertTrue(all(a / b > 13 for a, b in zip(errors, errors[1:])))

    # Сверяет массу и тяговую Δv с аналитическим расчётом.
    def test_vertical_mass_and_thrust_integral(self):
        params = {
            'p_start_pa': 101325., 'scale_height_m': 7000.,
            'thrust_vac_n': 200_000., 'pressure_area_m2': 0.,
            'flow_kg_s': 70., 'z_reference_m': 0., 'mass_initial_kg': 10_000.,
            'velocity_initial_m_s': 0., 'temperature_k': 288.,
            'gas_constant_j_kg_k': 287.,
        }
        duration = 30
        result = vertical([0, duration], params, 0)
        flow = params['flow_kg_s']
        m0 = params['mass_initial_kg']
        m1 = m0 - duration * flow
        self.assertAlmostEqual(result['mass_kg'][-1], m1, places=7)
        expected = params['thrust_vac_n'] / flow * np.log(m0 / m1)
        self.assertAlmostEqual(result['dv_m_s'][-1], expected, places=7)
        with_drag = vertical([0, duration], params, 10)
        self.assertLess(with_drag['speed_m_s'][-1], result['speed_m_s'][-1])
        self.assertGreater(with_drag['height_m'][-1], 0)

    # Проверяет совпадение обеих высот апсид на круговой орбите.
    def test_apsides_circular(self):
        r = KERBIN_RADIUS + 80_000
        v = (KERBIN_MU / r)**.5
        np.testing.assert_allclose(apsides([r,0,0],[0,v,0],KERBIN_MU,KERBIN_RADIUS),
                                   [80_000,80_000], atol=.05)

    # Проверяет орбиту при сбросе массы без тяги в тестовой модели.
    def test_replay_preserves_circular_orbit_across_unpowered_separation(self):
        r = KERBIN_RADIUS + 80_000.
        v = (KERBIN_MU / r)**.5
        rows = np.zeros(13, dtype=[(name, 'f8') for name in FIELDS if name != 'situation'])
        rows['ut_s'] = np.arange(13)
        rows['mass_kg'] = 100
        rows['mass_kg'][6:] = 80
        rows['stage'][6:] = 1
        rows['r_x'][0] = r
        rows['v_y'][0] = v
        meta = {'mu_m3_s2': KERBIN_MU, 'radius_m': KERBIN_RADIUS, 'omega_rad_s': [0,0,0]}
        result = calculate(rows, meta, area=0)
        self.assertEqual(len(result['events']), 1)
        self.assertEqual(result['events'][0]['mass_delta_kg'], -20.)
        np.testing.assert_allclose(result['height_m'], 80_000, atol=1e-5)
        np.testing.assert_allclose(result['dv_m_s'], 0.)


if __name__ == '__main__':
    unittest.main()
