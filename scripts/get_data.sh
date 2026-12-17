#!/usr/bin/env bash
# Download the three public datasets into data/raw/ (they are not stored in this repo; AraStance alone is ~115 MB).
set -e
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
git clone --depth 1 https://github.com/Tariq60/arastance.git "$tmp/arastance"
git clone --depth 1 https://github.com/latynt/ans.git "$tmp/ans"
git clone --depth 1 https://github.com/mahmoudnabil/ASTD.git "$tmp/astd"
mkdir -p data/raw
rm -rf data/raw/arastance data/raw/ans
cp -r "$tmp/arastance/data" data/raw/arastance
cp -r "$tmp/ans/data" data/raw/ans
cp "$tmp/astd/data/Tweets.txt" data/raw/astd_tweets.txt
rm -rf "$tmp"
echo "datasets ready in data/raw/"
