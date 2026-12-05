"""Optional laptop GPU overheating guard. Off by default; enable with environment variable THERMAL_GUARD=1.
guard() is called every epoch: pauses while the GPU is at or above HOT degrees C, resumes below COOL."""
import os, subprocess, time
HOT, COOL = 72, 58
ON = os.environ.get("THERMAL_GUARD") == "1"


def temp():
    try:
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], text=True).split()[0])
    except Exception:
        return 0


def guard():
    if ON and temp() >= HOT:
        print(f"  [thermal] {temp()}C -> pausing", flush=True)
        while temp() > COOL: time.sleep(15)
