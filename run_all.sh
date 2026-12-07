#!/usr/bin/env bash
# Reproduces every number in the paper. Run from this folder: bash run_all.sh
# Total time on a 2-core machine: roughly 1.5-2 hours. Each line is independent.
set -e
mkdir -p results figures
# (the independent re-implementation check runs after 02, see below)
python3 experiments/01_pilot.py
python3 experiments/02_exhaustive_2x2.py
python3 experiments/03_small_rules.py
python3 experiments/04_random_scenes.py
python3 experiments/05_splits_and_horizon.py
python3 experiments/06_bigger_and_nonlinear_observers.py 3x3
python3 experiments/06_bigger_and_nonlinear_observers.py nonlinear
python3 experiments/07_large_grids.py 4
python3 experiments/07_large_grids.py 8
python3 experiments/07b_large_grids_more_scenes.py 4 "Life B3/S23,HighLife B36/S23,DayNight B3678/S34678,Morley B368/S245"
python3 experiments/07b_large_grids_more_scenes.py 4 "Pedestrian B38/S23,2x2 B36/S125,LongLife B345/S5"
python3 experiments/08_strength_and_consensus.py
python3 experiments/08_strength_and_consensus.py "Morley B368/S245,2x2 B36/S125" 4 2
python3 experiments/09_reversible.py
python3 experiments/10_quantum.py
python3 verify/independent.py results/scan_results.json
for a in A B C D E; do python3 verify/attacks.py $a; done
python3 verify/necessity_tally.py
python3 figures/make_figure1.py
