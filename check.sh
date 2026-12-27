#!/bin/bash
set -e
cd "$(dirname "$0")"
python3 -B -m unittest test_workflow
g++ -std=c++17 -O3 -fopenmp -fPIC -shared -fno-math-errno -march=x86-64-v2 density.cpp -o density.so
source environment.sh
python3 -u preflight.py
