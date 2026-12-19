"""Scheduled runner for macOS launchd (LaunchAgent) + crontab helper.

Supports:
- Weekly Sunday run (default: Weekday=0, Sunday 09:00) so Gemini-powered research cycles
  never compete with weekday trading systems (e.g. ibG) for Gemini quota.
- Optional weekday post-close data-only ingest (`--cadence weekdays --mode ingest`).
"""
import plistlib, subprocess, sys
from pathlib import Path

LABEL = "com.fi-agentos.weekly-sunday"
ROOT = Path(__file__).resolve().parent.parent


def build_plist(hour=9, minute=0, python_bin=None, only=None, cadence="sunday", mode="cycle", submissions=3, pod=True):
    """Build a macOS launchd plist dict.

    cadence: 'sunday' (Weekday=0, once a week on Sunday) or 'weekdays' (Mon-Fri, Weekday=1..5).
    mode:    'cycle' (full ingest + agent cycle) or 'ingest' (data ingestion only, zero LLM calls).
    """
    py = str(python_bin or sys.executable)
    if mode == "cycle":
        args = [py, "-m", "agentos", "cycle", "--submissions", str(int(submissions))] + (["--pod"] if pod else [])
        log = str(ROOT / "data" / "weekly_cycle.log")
    else:
        args = [py, "-m", "agentos", "ingest"] + (["--only", only] if only else [])
        log = str(ROOT / "data" / "daily_ingest.log")
    days = [0] if cadence == "sunday" else list(range(1, 6))
    return {
        "Label": LABEL,
        "ProgramArguments": args,
        "WorkingDirectory": str(ROOT),
        "StartCalendarInterval": [{"Weekday": d, "Hour": int(hour), "Minute": int(minute)} for d in days],
        "StandardOutPath": log,
        "StandardErrorPath": log,
        "EnvironmentVariables": {"PATH": "/usr/local/bin:/usr/bin:/bin:/opt/homebrew/bin"},
        "RunAtLoad": False,
    }


def plist_bytes(hour=9, minute=0, python_bin=None, only=None, cadence="sunday", mode="cycle", submissions=3, pod=True):
    return plistlib.dumps(build_plist(hour, minute, python_bin, only, cadence, mode, submissions, pod))


def cron_line(hour=9, minute=0, python_bin=None, only=None, cadence="sunday", mode="cycle", submissions=3, pod=True):
    py = str(python_bin or sys.executable)
    dow = "0" if cadence == "sunday" else "1-5"
    if mode == "cycle":
        cmd = f"cd {ROOT} && {py} -m agentos cycle --submissions {int(submissions)}" + (" --pod" if pod else "")
        log = ROOT / "data" / "weekly_cycle.log"
    else:
        cmd = f"cd {ROOT} && {py} -m agentos ingest" + (f" --only {only}" if only else "")
        log = ROOT / "data" / "daily_ingest.log"
    return f"{int(minute)} {int(hour)} * * {dow} {cmd} >> {log} 2>&1"


def default_plist_path():
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def status():
    p = default_plist_path()
    installed = p.exists()
    loaded = False
    if installed:
        r = subprocess.run(["launchctl", "list", LABEL], capture_output=True, text=True)
        loaded = r.returncode == 0
    return {"label": LABEL, "plist_path": str(p), "installed": installed, "loaded": loaded,
            "cron_equivalent": cron_line()}


def install(hour=9, minute=0, only=None, cadence="sunday", mode="cycle", submissions=3, pod=True):
    p = default_plist_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(plist_bytes(hour, minute, only=only, cadence=cadence, mode=mode, submissions=submissions, pod=pod))
    subprocess.run(["launchctl", "unload", str(p)], capture_output=True)
    r = subprocess.run(["launchctl", "load", str(p)], capture_output=True, text=True)
    return {"installed": True, "plist_path": str(p), "cadence": cadence, "mode": mode,
            "time": f"{int(hour):02d}:{int(minute):02d}", "loaded": r.returncode == 0,
            "stderr": r.stderr.strip() or None}


def uninstall():
    p = default_plist_path()
    if p.exists():
        subprocess.run(["launchctl", "unload", str(p)], capture_output=True)
        p.unlink()
        return {"uninstalled": True, "plist_path": str(p)}
    return {"uninstalled": False, "note": "not installed"}
