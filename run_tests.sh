#!/bin/sh
# Run every project's tests. Each project is its own Python root.
set -e
root=$(cd "$(dirname "$0")" && pwd)
for project in pathology-qa-lora document-qa-rag hallucination-classifier/classifier conditional-diffusion; do
    echo "== $project"
    (cd "$root/$project" && python -m pytest -q)
done
