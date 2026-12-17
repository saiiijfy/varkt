"""Reproduce the F26 calculations using the packaged telemetry, without KSP."""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=ROOT/'results/reproduced')
args=parser.parse_args()
out=args.output.resolve()
out.mkdir(parents=True,exist_ok=True)
flight=Path('data/flight/flight.csv')
events=flight.with_name('flight_events.json')

# Выполняет скрипт анализа тем же Python и останавливается при ошибке.
def run(*items):
    subprocess.run([sys.executable,*map(str,items)],check=True,cwd=ROOT)

# Сначала проверяем тесты, затем строим графики из сохранённого журнала.
with (out/'tests.txt').open('w',encoding='utf-8') as tests:
    subprocess.run([sys.executable,'-m','unittest','-v'],cwd=ROOT,
                   stdout=tests,stderr=subprocess.STDOUT,check=True)
run('flight_analysis.py',flight,'--output',out)
run('flight_loads.py',flight,events,'--output',out)
run('trajectory.py',flight,'--output',out)
run('predict_ascent.py',flight,'--output',out)
run('explain_replay.py',flight,'--output',out)
print(f'Графики, метрики и журнал тестов: {out}')
