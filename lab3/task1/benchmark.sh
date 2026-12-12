#!/bin/bash

set -e

mkdir -p results

echo "method,n,processes,time,error" > results/benchmark_new.csv

for n in 512 1000 2000 4000 8000; do
    for p in 1 2 4 8; do
        for method in rows cols blocks; do

            echo "Running: N=$n, processes=$p, method=$method"

            mpirun -np "$p" ./final "$n" "$method" 5 \
                >> results/benchmark_new.csv

        done
    done
done

echo "All experiments completed."
echo "Results saved to results/benchmark_new.csv"