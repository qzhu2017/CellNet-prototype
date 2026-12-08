#!/bin/bash
#SBATCH --cpus-per-task=24
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --job-name=fixE
#SBATCH --output=rescore_%j.out
# Signed, corrected Sage energies of the search structures (see cellnet/cif_energy.py). Run it on finished
# runs before quoting any Sage energy or rank:
#   1. EM/fix_energies.py: generation-0 QRS structures stored with k = 2x their energy -> energy_fix.json
#      and later-generation structures of Z'=2 one-at-a-time QRS boxes stored with 4/3x (found 2026-12-07)
#   2. EM/rematch.py --energies-only: rebuild every rematch_* folder (summary ranks, all_mapped.csv,
#      matched.cif order) from its own all_mapped.csv; no matching again.
# Each box is checked with its own CHARMM force field files, so any campaign / Sage variant works.
# usage (from the repository root): sbatch EM/rescore_energies.sh RUN [RUN ...]
#        RUN = a molecule or campaign folder (blind84/BENZEN, blind84, EM_blind). Incremental: rerun it freely.
set -eo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate cellnet
export PATH="$HOME/CHARMM/bin:$PATH" OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-.}"  # the repository root
export PYTHONPATH="$PWD/runtime${PYTHONPATH:+:$PYTHONPATH}"
python EM/fix_energies.py "$@" --nproc "${SLURM_CPUS_PER_TASK:-24}" --rebuild-rematch
