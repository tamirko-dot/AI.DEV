#!/usr/bin/env python3
"""
Main Runner — Data Collection + Benchmark Pipeline
===================================================

Usage:
  python run_all.py              # Full pipeline: collect data + run benchmark
  python run_all.py --collect    # Step 1 only: collect datasets
  python run_all.py --benchmark  # Step 2 only: run benchmark (requires existing data)

Prerequisites:
  1. pip install requests numpy
  2. Ollama running: ollama serve
  3. Embedding models installed:
       ollama pull nomic-embed-text
       ollama pull mxbai-embed-large
       ollama pull all-minilm
"""

import sys


def main():
    args = set(sys.argv[1:])

    run_collect = "--collect" in args or not args
    run_bench = "--benchmark" in args or not args

    if run_collect:
        print("=" * 60)
        print("📥 Step 1: Collecting Datasets")
        print("=" * 60)
        from collect_data import main as collect_main
        collect_main()

    if run_bench:
        print("\n")
        print("=" * 60)
        print("🧪 Step 2: Running Benchmark")
        print("=" * 60)
        from benchmark import main as bench_main
        bench_main()

    print("\n✅ Done!")


if __name__ == "__main__":
    main()
