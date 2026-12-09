#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=spec-gpu-%j.out

# GPU staggered spectrum (alphasspec) over a list of configurations, one MPI rank per GPU.
#   sbatch -A ACCOUNT -p PARTITION [--nodes=N] spec-gpu.sbatch spec.json OUTDIR CONFIG...
# Every rank sees all GPUs of its node (--gpu-bind=none): alphasspec groups ranks into nodes by
# host name and rank r of a node drives GPU r, so --ntasks-per-node must not exceed the GPUs per
# node. The ranks of a node exchange halos through GPU memory (IPC), nodes through MPI. One JSON
# file per configuration: OUTDIR/spec_<configuration name>.json.
# Environment: SPEC_BIN (required: the alphasspec binary from build.py), SPEC_MODULES (modules
# to load: those of the build), SPEC_MPI (srun MPI type, default pmix), GPU_AWARE_MPI=1 to hand
# device memory to MPI between nodes.
set -euo pipefail
if [[ $# -lt 3 ]]; then
    echo "Usage: sbatch [options] $0 spec.json OUTDIR CONFIG..." >&2
    exit 2
fi
json=$1
outdir=$2
shift 2
configs=$(IFS=,; echo "$*")

if [[ -n "${SPEC_MODULES:-}" ]]; then
    # shellcheck disable=SC2086
    module load $SPEC_MODULES
fi
bin=${SPEC_BIN:?set SPEC_BIN to the alphasspec binary}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p "$outdir"
extra=()
if [[ "${GPU_AWARE_MPI:-0}" == 1 ]]; then extra+=(--gpu-aware-mpi=1); fi

echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST: $SLURM_NNODES nodes, $SLURM_NTASKS ranks, $OMP_NUM_THREADS threads per rank"
command -v nvidia-smi > /dev/null && nvidia-smi -L || true
start=$(date +%s)
srun --mpi="${SPEC_MPI:-pmix}" --ntasks="$SLURM_NTASKS" --cpus-per-task="$OMP_NUM_THREADS" \
    --cpu-bind=cores --gpu-bind=none --kill-on-bad-exit=1 \
    "$bin" --json="$json" --configuration="$configs" --output="$outdir/" "${extra[@]}"
echo "total seconds: $(( $(date +%s) - start ))"
