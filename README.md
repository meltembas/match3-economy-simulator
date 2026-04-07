# Match-3 Economy Simulator & Churn Prediction

## Overview
This repository contains a purely Data-Driven Product Management study. It bridges the gap between game economy design and Machine Learning by utilizing a Monte Carlo simulation paired with a Random Forest Classifier to scientifically analyze player churn.

## Architecture
1. **The Data Generator (`economy_simulator.py`)**: 
   Simulates 5,000 players progressing through 50 Match-3 levels. It utilizes statistical probabilities (win rates) and an economy system (starting coins, reward coins, continuation costs). It extracts tracking events (e.g., failing an early level vs. failing a late level) into a granular `player_data.csv`.
2. **The Machine Learning Model (`churn_prediction.py`)**: 
   Loads the generated player dataset and trains a scikit-learn `RandomForestClassifier`. The model not only evaluates churn prediction accuracy but extracts **Feature Importances** to reveal the strongest churn catalysts.

## Key Insights
After balancing the economy, the simulation yielded a **61% churn rate** (realistic for casual mobile titles). Training the model successfully predicted churn with **96.4% Accuracy**. 

**Feature Importance Breakdown:**
1. `fails_late` (Levels 31-50): **36.8%**
2. `fails_mid` (Levels 11-30): **31.7%**
3. `continues_used` (Coin sinks): **27.3%**
4. `fails_early` (Levels 1-10): **4.1%**

**Product Takeaway**: Failing early levels (1-10) does practically nothing to deter players. Instead of making early levels excessively easy, the data suggests that PMs should address the late-game difficulty spike (Levels 31-50) or inject more coin rewards in mid-game segments to mitigate the 36.8% churn vector.

For a full breakdown of the Product Management strategy, read `REPORT.md`.

## How to Run
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 1. Generate player_data.csv
python economy_simulator.py

# 2. Extract Feature Importances
python churn_prediction.py
```
