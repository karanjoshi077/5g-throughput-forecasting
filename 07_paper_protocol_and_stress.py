"""STEP 7 - (A) comparison with a Prognos-style correction on the SIGCOMM'22 evaluation protocol (16K VoD,
60 x 2 s chunks, 240 s sessions, RB / fastMPC / robustMPC) and (C) handover stress test (1x / 2x / 4x injected handovers
drawn from the paper's 43,693 measured handover durations).   usage: python 07_paper_protocol_and_stress.py   (~5 min)

Needs steps 3, 5 and 6.  Output: outputs/T7*.csv, outputs/T8_ho_stress.csv, sections T7/T8 appended to outputs/REPORT.md
"""
from _launch import run

run("paper_protocol.py")
