"""Time every option on every network and write the results to a JSON file.

    uv run --group experiment python kernel_experiment/run_benchmark.py results.json

The same command runs on CPU and GPU: PyTorch and JAX use the GPU when they
find one. Each (network, option) pair runs in its own process, so that its
peak memory is its own and a crash or timeout does not stop the benchmark.
Options: --dense stores the full matrix, --large adds the large networks,
--chunk-bytes sets the memory of one block of rows (try 2**27 on a GPU),
--model configuration fits one parameter per degree instead of a single delta
and adds NEMtropy, which only fits, with two of its solvers.
"""

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time

import common
import networks
from common import fit, fit_degrees

OPTIONS = ["ref_numpy", "opt_numba", "opt_torch", "opt_jax"]
NEMTROPY = ["ref_nemtropy:newton", "ref_nemtropy:fixed-point"]


def timed(function, *args):
    """Result of a call and the seconds it took.

    The first call may include compilation (Numba once, JAX for every new
    array size, up to a minute), which is not what we want to compare. Calls
    under two minutes are therefore repeated once and the faster time is kept.
    """
    start = time.perf_counter()
    result = function(*args)
    seconds = time.perf_counter() - start
    if seconds < 120:
        start = time.perf_counter()
        result = function(*args)
        seconds = min(seconds, time.perf_counter() - start)
    return result, seconds


def peak_memory_gb():
    """Largest amount of memory this process has held (Linux only)."""
    line = next(line for line in open("/proc/self/status") if line.startswith("VmHWM"))
    return int(line.split()[1]) / 2**20


def run_one(option_name, network, model):
    """Time the three operations of one option on one network."""
    module_name, _, method = option_name.partition(":")
    option = importlib.import_module(module_name)
    x, y, num_edges = networks.load(network)
    result = {"network": network, "option": option_name, "num_nodes": len(x)}
    if method:  # NEMtropy: the fit only, with the largest error on a degree
        fitted, result["fit_seconds"] = timed(option.fit_degrees, x, y, method)
        result["degree_error"] = fitted[2]
        result["peak_memory_gb"] = peak_memory_gb()
        return result
    if model == "fitness":
        delta, result["fit_seconds"] = timed(
            fit, option.expected_edges, x, y, num_edges
        )
    else:  # the degrees are replaced by the parameters that reproduce them
        fitted, result["fit_seconds"] = timed(
            fit_degrees, option.expected_degrees, x, y
        )
        delta, (x, y, result["fit_iterations"]) = 1.0, fitted
    _, result["degrees_seconds"] = timed(option.expected_degrees, delta, x, y)
    _, result["sample_seconds"] = timed(option.sample, delta, x, y, 0)
    result["peak_memory_gb"] = peak_memory_gb()
    if option_name == "opt_torch" and option.DEVICE.startswith("cuda"):
        result["peak_gpu_memory_gb"] = option.torch.cuda.max_memory_allocated() / 2**30
    return result


def environment():
    """Hardware, library versions and commit, to make results comparable."""
    import jax
    import numba
    import numpy
    import torch

    cpu = next(
        line.split(":")[1].strip()
        for line in open("/proc/cpuinfo")
        if "model name" in line
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return {
        "cpu": cpu,
        "cpu_threads": os.cpu_count(),
        "memory_gb": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "jax_devices": [str(d) for d in jax.devices()],
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "numba": numba.__version__,
        "torch": torch.__version__,
        "jax": jax.__version__,
        "nemtropy": importlib.metadata.version("nemtropy"),
        "commit": commit.stdout.strip(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", nargs="?", default="results.json")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--large", action="store_true")
    parser.add_argument(
        "--model", choices=["fitness", "configuration"], default="fitness"
    )
    parser.add_argument("--options", nargs="+")
    parser.add_argument("--chunk-bytes", type=int, default=common.CHUNK_BYTES)
    parser.add_argument("--timeout", type=float, default=1800, help="seconds per pair")
    parser.add_argument("--one", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.one:
        print(json.dumps(run_one(*args.one)))
        return

    names = networks.NETWORKS + (networks.LARGE_NETWORKS if args.large else [])
    # Numba never stores the matrix, so it has no dense variant.
    default = OPTIONS + (NEMTROPY if args.model == "configuration" else [])
    options = args.options or default
    options = [o for o in options if not (args.dense and o == "opt_numba")]
    env = dict(
        os.environ,
        KERNEL_DENSE="1" if args.dense else "0",
        KERNEL_CHUNK_BYTES=str(args.chunk_bytes),
    )
    output = {
        "model": args.model,
        "dense": args.dense,
        "chunk_bytes": args.chunk_bytes,
        "environment": environment(),
        "results": [],
    }
    for option in options:
        for name in names:  # ordered by size: stop an option at its first failure
            command = [sys.executable, __file__, "--one", option, name, args.model]
            try:
                done = subprocess.run(
                    command,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=args.timeout,
                )
            except subprocess.TimeoutExpired:
                print(f"{option} {name}: stopped after {args.timeout:.0f} s")
                break
            if done.returncode != 0:
                reason = (
                    done.stderr.strip().splitlines() or ["killed, out of memory?"]
                )[-1]
                print(f"{option} {name}: failed: {reason}")
                break
            output["results"].append(json.loads(done.stdout.splitlines()[-1]))
            print(output["results"][-1], flush=True)
            with open(args.output, "w") as file:
                json.dump(output, file, indent=1)


if __name__ == "__main__":
    main()
