#!/bin/sh
# Entry point, inside the container (docker run) or as the HTCondor executable.
# Runs in the current directory: under HTCondor that is the job's scratch dir, holding the transferred
# .py/.npz files, so edits to params.py take effect without rebuilding the image.
set -e
cd "$(dirname "$0")"
# Aer and BLAS use one thread per requested core (HTCondor sets OMP_NUM_THREADS from request_cpus)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc)}"
echo "host $(hostname)  cpus $OMP_NUM_THREADS  start $(date -Is)"
python run.py
echo "end $(date -Is)"
