#!/usr/bin/env python3
"""Build the GPU staggered spectrum (alphasspec) and its tests from this QEX checkout.

  GPU=hip|cuda [GPU_ARCH=...] python3 src/alphas/spec/build.py [target ...] [-- extra Nim options]

targets   alphasspec   the spectrum program (src/alphas/alphasspec.nim)
          tspecgpu     GPU-against-QEX checks of the operator, solver, eigensolver and contractions
          tgfix        GPU-against-QEX checks of Coulomb and Landau gauge fixing
          (default: all three)

QEX is configured from the checkout this script sits in, in $BUILD_DIR (default
<qex>/specbuild/<GPU>, ignored by git), and reconfigured only when the options change. The MPI wrapper ($MPICXX, default mpicxx)
drives the GPU compiler (OMPI_CXX / MPICH_CXX are set to it):
  GPU=hip   hipcc ($HIPCC); GPU_ARCH = --offload-arch, default: what amdgpu-arch reports.
  GPU=cuda  nvcc ($NVCC) through nvcc-wrap (next to this script), which hands host-only options to
            the host compiler ($CUDA_HOST_CXX, default g++); GPU_ARCH = -arch, default sm_80 (A100).
Environment: NIM; QMPDIR and QIODIR (QMP and QIO built with the same MPI; required); CPU_ARCH
(-march target, default native: set it when the build machine is not the compute nodes);
JOBS. Binaries go to $BUILD_DIR/bin, with BUILDINFO.
"""

import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent          # <qex>/src/alphas/spec
QEX = HERE.parents[2]
TARGETS = ["alphasspec", "tspecgpu", "tgfix"]
GPU = os.environ.get("GPU", "")
if GPU not in ("hip", "cuda"):
    sys.exit("set GPU=hip or GPU=cuda")
BUILD = Path(os.environ.get("BUILD_DIR", QEX / "specbuild" / GPU)).expanduser().resolve()


def say(text):
    print(text, flush=True)


def run(command, cwd=None, env=None):
    say("$ " + " ".join(shlex.quote(str(a)) for a in command))
    subprocess.run([str(a) for a in command], cwd=None if cwd is None else str(cwd),
                   env={**os.environ, **(env or {})}, check=True)


def output(command):
    out = subprocess.run([str(a) for a in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         universal_newlines=True)
    return out.returncode, out.stdout


def tool(name, variable):
    path = shutil.which(os.environ.get(variable, name))
    if path is None:
        sys.exit(f"cannot find {os.environ.get(variable, name)}; load your compiler/MPI modules or set {variable}")
    return path


def gpu_arch():
    if os.environ.get("GPU_ARCH"):
        return os.environ["GPU_ARCH"]
    if GPU == "cuda":
        return "sm_80"
    for probe in ("amdgpu-arch", "/opt/rocm/llvm/bin/amdgpu-arch", "offload-arch", "/opt/rocm/bin/offload-arch"):
        path = shutil.which(probe)
        if path:
            arch = output([path])[1].split()
            if arch and arch[0].startswith("gfx"):
                return arch[0]
    sys.exit("set GPU_ARCH (e.g. gfx1201 or gfx90a): amdgpu-arch found no GPU")


def gpu_env():
    cxx = tool("hipcc", "HIPCC") if GPU == "hip" else str(HERE / "nvcc-wrap")
    return {"OMPI_CXX": cxx, "MPICH_CXX": cxx, "PF_GPU_ARCH": gpu_arch()}


def libraries():
    qmp, qio = os.environ.get("QMPDIR"), os.environ.get("QIODIR")
    if not (qmp and qio):
        sys.exit("set QMPDIR and QIODIR (QMP and QIO installations built with the loaded MPI)")
    return Path(qmp).expanduser().resolve(), Path(qio).expanduser().resolve()


def configure_options(qmp, qio, mpicxx):
    jobs = os.environ.get("JOBS", str(os.cpu_count() or 2))
    nimargs = [f"--parallelBuild:{jobs}", "-d:defPrec=D", f"-d:gpu={GPU}"]
    speed = f"-O3 -march={os.environ.get('CPU_ARCH', 'native')}"
    if GPU == "hip":
        speed += f" --offload-arch={gpu_arch()}"
    return ["ccDef:cpp", f"cpp:{mpicxx}", f"ldpp:{mpicxx}", "cppflagsAlways:-g",
            f"ldppflags:-g -ldl -Wl,-rpath,{qio}/lib", "simd:auto", f"cppflagsSpeed:{speed}",
            f"qmpDir:{qmp}", f"qioDir:{qio}", "nimargs:@" + json.dumps(nimargs)]


def configure(nim, options):
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD.parent / ".gitignore").write_text("*\n")
    stamp = BUILD / "configure-options.json"
    record = {"qex": str(QEX), "nim": nim, "options": options, "env": gpu_env()}
    if (BUILD / "qexconfig.nims").exists() and stamp.exists() and json.loads(stamp.read_text()) == record:
        return
    run([QEX / "configure", *options], cwd=BUILD, env={"NIM": nim, **gpu_env()})
    stamp.write_text(json.dumps(record, indent=1) + "\n")


def main():
    args = sys.argv[1:]
    extra = []
    if "--" in args:
        i = args.index("--")
        args, extra = args[:i], args[i + 1:]
    if any(a in ("help", "-h", "--help") for a in args):
        say(__doc__)
        return
    targets = [a for a in args if a in TARGETS] or TARGETS
    unknown = [a for a in args if a not in TARGETS]
    if unknown:
        sys.exit(f"unknown targets {unknown}\n{__doc__}")
    nim = os.environ.get("NIM") or tool("nim", "NIM")
    qmp, qio = libraries()
    mpicxx = tool("mpicxx", "MPICXX")
    options = configure_options(qmp, qio, mpicxx)
    configure(nim, options)
    env = {"ARGS": " ".join(shlex.quote(a) for a in extra)} if extra else {}
    env.update(gpu_env())
    for t in targets:
        say(f"building {t} -> {BUILD / 'bin' / t}")
        run(["make", t], cwd=BUILD, env=env)
    code, commit = output(["git", "-C", QEX, "rev-parse", "--short", "HEAD"])
    dirty = output(["git", "-C", QEX, "diff", "--quiet"])[0] != 0
    lines = [f"built {time.strftime('%F %T')} on {socket.gethostname()}",
             f"compiler {output([nim, '--version'])[1].splitlines()[0]}",
             f"qex {QEX} {commit.strip() if code == 0 else 'unknown'}{' (with local changes)' if dirty else ''}",
             f"qmp {qmp}", f"qio {qio}", "configure " + " ".join(shlex.quote(o) for o in options),
             f"gpu {GPU} {gpu_env()['PF_GPU_ARCH']} compiler {gpu_env()['OMPI_CXX']}"]
    if extra:
        lines.append("extra Nim options " + " ".join(extra))
    (BUILD / "bin" / "BUILDINFO").write_text("\n".join(lines) + "\n")
    say("done")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(f"failed: {error}")
