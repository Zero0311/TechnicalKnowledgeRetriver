#!/usr/bin/env bash
# Reproducible public corpus: Kubernetes documentation (Markdown, 1000+ files).
set -e
mkdir -p data/raw && cd data/raw
git clone --depth 1 --filter=blob:none --sparse https://github.com/kubernetes/website k8s-website
cd k8s-website && git sparse-checkout set content/en/docs/concepts content/en/docs/tasks
echo "Docs fetched: $(find content -name '*.md' | wc -l) markdown files"
