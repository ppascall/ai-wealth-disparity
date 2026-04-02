#!/bin/bash
# Run the Migrant Perception Prediction GUI

cd "$(dirname "$0")"
source venv/bin/activate
python gui_app.py
