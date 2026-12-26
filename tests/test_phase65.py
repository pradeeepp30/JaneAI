"""Run the instrumented ASGI stack in a separate interpreter from the frozen baseline."""
import subprocess
import sys
import os


def test_operational_integration(tmp_path):
    env=dict(os.environ,JANE_CASE_DB=str(tmp_path/"control.sqlite3"),JANE_VAULT_DIR=str(tmp_path/"vault"))
    subprocess.run([sys.executable,"-m","scripts.check_phase65"],check=True,env=env,timeout=150)


def test_pressure_and_disk(tmp_path,monkeypatch):
    from deploy import telemetry
    from types import SimpleNamespace
    for key,value in {"memory.current":"95","memory.max":"100","memory.events":"high 3\noom_kill 1"}.items():
        (tmp_path/key).write_text(value)
    reading=telemetry.pressure(tmp_path)
    assert reading["oom_kill"]==1 and reading["memory.peak"] is None
    monkeypatch.setattr(telemetry,"pressure",lambda:reading)
    monkeypatch.setattr(telemetry,"gpu",lambda:[None]*4)
    monkeypatch.setattr(telemetry.shutil,"disk_usage",lambda _:SimpleNamespace(total=100,free=1))
    telemetry.sample(tmp_path)
    row=telemetry.snapshot()["resources"]
    assert row["gpu"] is None and len(row["warnings"])==2
