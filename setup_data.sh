#!/bin/bash
set -e  # exit immediately if any command fails

cd data
unzip -o game_dataset.zip
mv games_march2025_cleaned.csv games.csv
cd ..

echo "Setup complete — games.csv is ready in data/"