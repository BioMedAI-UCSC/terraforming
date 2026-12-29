"""The audit must identify an explicit independent reference."""
from pathlib import Path
import subprocess
import sys


def test_missing_reference_is_a_cli_error(tmp_path):
    script=Path(__file__).resolve().parents[3]/'scripts/audit_ghg_coefficients.py'
    result=subprocess.run([sys.executable,str(script),'--output',str(tmp_path/'audit.json')],
        capture_output=True,text=True)
    assert result.returncode==2
    assert '--reference' in result.stderr
    assert 'Traceback' not in result.stderr
    assert not (tmp_path/'audit.json').exists()
