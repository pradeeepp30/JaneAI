"""Local guard for the isolated 6.4.3 benchmark."""
import subprocess, time, uuid

def temperature():
    t=subprocess.check_output(["nvidia-smi","--query-gpu=temperature.gpu","--format=csv,noheader,nounits","-i","0"],timeout=5)
    return float(t.strip())

def guarded(cmd):
    for _ in range(30):
        if temperature()<=77:break
        time.sleep(3)
    else:raise RuntimeError("GPU not cool enough for another probe")
    name="jane643-"+uuid.uuid4().hex
    container=cmd[:2]==["docker","run"]
    if container:cmd=cmd[:2]+["--name",name]+cmd[2:]
    proc=subprocess.Popen(cmd)
    try:
        while proc.poll() is None:
            if temperature()>=86:raise RuntimeError("Thermal guard")
            time.sleep(2)
        if proc.returncode:raise subprocess.CalledProcessError(proc.returncode,cmd)
    finally:
        if proc.poll() is None:
            if container:subprocess.run(["docker","stop","-t","2",name],check=False)
            proc.terminate()
            proc.wait()
