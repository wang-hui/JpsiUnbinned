#!/bin/bash
# Set up the enclosing release on a worker, independent of the submitter's shell.
set -e
source /cvmfs/cms.cern.ch/cmsset_default.sh
export SCRAM_ARCH=el9_amd64_gcc12
runtime=$(scramv1 runtime -sh)
eval "$runtime"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
