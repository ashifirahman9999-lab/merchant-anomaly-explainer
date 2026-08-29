#!/usr/bin/env bash
set -e
echo "==> generating data";   python data/generate_data.py
echo "==> training model";    python model/train.py
echo "==> test suite";        python evaluation/test_suite.py
echo "==> drift monitor";     python monitoring/drift.py
echo "==> demo (4 orders)";   python app/demo_cli.py --no-llm
echo
echo "All checks passed. Web UI:  python app/server.py"
