"""
Handles the interaction with the FOTELP-VOX Docker container:
  - writing the environment JSON for each simulation run
  - building and executing the docker command
  - polling for output files
"""

import os
import json
import shutil
import subprocess
import time

from config import DOCKER_IMAGE, ENV_TEMPLATE, SIM_ROOT


# ── Paths ──────────────────────────────────────────────────────────────

def sim_path(output_dir, group_prefix, group_idx, sim_idx):
    """Return the directory that Docker will mount as /simulation."""
    return os.path.join(SIM_ROOT, f"{group_prefix}_{group_idx:02d}", f"sim_{sim_idx:02d}")


def write_env_json(output_dir, group_idx, sim_idx, angles, prefix="user"):
    """
    Read the template JSON, plug in the given Euler + beam angles,
    and write a per-run env file.  Returns the path to the new file.
    """
    os.makedirs(output_dir, exist_ok=True)

    with open(ENV_TEMPLATE, "r", encoding="utf-8") as f:
        payload = json.load(f)

    euler = [str(int(round(a)) % 360) for a in angles[:3]]
    beam = [str(int(round(a)) % 360) for a in angles[3:5]]

    payload["FOTELP_SETTINGS"]["settings"]["euler"] = " ".join(euler)
    payload["FOTELP_SETTINGS"]["settings"]["beamDirection"] = " ".join(beam)

    out = os.path.join(output_dir, f"{prefix}_g{group_idx:02d}_s{sim_idx:02d}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out


# ── Docker ─────────────────────────────────────────────────────────────

def _flatten_env(path):
    """Load env JSON and flatten to a dict of KEY=VALUE strings."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    env = {}
    for k, v in raw.items():
        if isinstance(v, (dict, list)):
            env[k] = json.dumps(v, separators=(",", ":"), ensure_ascii=False)
        elif v is None:
            env[k] = ""
        else:
            env[k] = str(v)
    return env


def run_docker(sim_dir, env_path):
    """
    Run the FOTELP-VOX container with the given simulation directory
    and environment file.  Returns the process exit code (0 = success).
    """
    sim_dir = os.path.abspath(sim_dir)
    os.makedirs(sim_dir, exist_ok=True)

    env_map = _flatten_env(env_path)

    docker_exe = shutil.which("docker") or r"C:\Program Files\Docker\Docker\resources\bin\docker.exe"
    cmd = [docker_exe, "run", "--rm", "-v", f"{sim_dir}:/simulation:rw"]
    for k, v in env_map.items():
        cmd += ["-e", f"{k}={v}"]
    cmd.append(DOCKER_IMAGE)

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[docker] stderr: {proc.stderr or '(empty)'}")
        return proc.returncode
    except FileNotFoundError:
        print("[docker] Docker executable not found — check your PATH.")
        return 1
    except Exception as e:
        print(f"[docker] unexpected error: {e}")
        return 1


def wait_for_file(path, timeout_s=300, poll_s=2):
    """Block until *path* exists and is non-empty, or until timeout."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return True
        time.sleep(poll_s)
    return False