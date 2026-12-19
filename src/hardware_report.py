import platform, os, shutil, subprocess, sys
import torch
lines=[f"OS: {platform.platform()}", f"Python: {sys.version}", f"CPU: {platform.processor()}", f"CPU logical cores: {os.cpu_count()}"]
try:
    out=subprocess.run(["powershell","-Command","(Get-CimInstance Win32_Processor).Name; [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,2)"],capture_output=True,text=True).stdout.split()
    lines.append("CPU/RAM raw (PowerShell): "+" | ".join(out))
except Exception as e: lines.append(f"PowerShell query failed: {e}")
lines.append(f"Free disk GB (C:): {shutil.disk_usage('C:/').free/1e9:.2f}")
lines.append(f"torch {torch.__version__}; torch.cuda.is_available(): {torch.cuda.is_available()}")
lines.append("nvidia-smi: "+("found" if shutil.which("nvidia-smi") else "NOT found"))
open("results/phase1/hardware.txt","w").write("\n".join(lines)+"\n")
print("\n".join(lines))
