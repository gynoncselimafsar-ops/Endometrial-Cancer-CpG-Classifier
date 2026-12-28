"""Run a pipeline stage with live console output and a persistent error log."""
import os
import pathlib
import subprocess
import sys
from datetime import datetime

stage = pathlib.Path(sys.argv[1]).resolve()
log = stage.with_suffix('.log')
env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
with log.open('a', encoding='utf-8') as f:
    f.write(f'\n--- {datetime.now().isoformat()} ---\n')
    f.flush()
    with subprocess.Popen([sys.executable, '-u', str(stage), *sys.argv[2:]],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding='utf-8', errors='replace', env=env) as p:
        for line in p.stdout:
            f.write(line)
            f.flush()
            print(line, end='', flush=True)
        code = p.wait()
    f.write(f'\nStage exit code: {code}\n')
print(f'Stage exit code: {code}; log: {log.name}', flush=True)
sys.exit(code)
