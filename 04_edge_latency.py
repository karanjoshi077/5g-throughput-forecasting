"""STEP 4 - edge-device latency: params, FLOPs, size, CPU latency (1 thread, batch 1) in PyTorch / TorchScript /
ONNX Runtime / int8, plus Chronos-2 and Granite TTM-r2 for contrast.   usage: python 04_edge_latency.py   (~3 min)

Needs step 3 (SwiftWave checkpoints) and `onnx`, `onnxruntime`.  Output: outputs/T4_edge_*.csv
Tip: close other programs while it runs; latencies are timing measurements.
"""
from _launch import run

run("edge_bench.py")
