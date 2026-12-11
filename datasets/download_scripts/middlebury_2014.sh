#!/usr/bin/env bash
# Download a few Middlebury 2014 stereo pairs (quarter resolution) into datasets/middlebury/.
set -euo pipefail
DEST="$(dirname "$0")/../middlebury"
mkdir -p "$DEST"
for scene in Adirondack Motorcycle Piano Playtable; do
  url="https://vision.middlebury.edu/stereo/data/scenes2014/zip/${scene}-perfect.zip"
  echo "Fetching $url"
  curl -L --fail -o "$DEST/${scene}.zip" "$url"
  unzip -q -o "$DEST/${scene}.zip" -d "$DEST"
done
