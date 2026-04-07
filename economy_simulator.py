import random
import pandas as pd

# --- GAME CONSTANTS ---
NUM_PLAYERS = 5000  # Number of players to simulate
TOTAL_LEVELS = 50
START_COINS = 3500    # INCREASED: Give players more runway
START_LIVES = 5
COIN_REWARD = 100     # INCREASED: Reward winning more
CONTINUE_COST = 900

def get_level_win_rate(level):
    """Returns the probability of winning a given level."""
    # INCREASED: Softened the difficulty curve so some complete level 50
    if level <= 10: return 0.95
    elif level <= 30: return 0.80
    elif level <= 45: return 0.65
    else: return 0.45

def simulate_player(pid):
    """Simulates a single player's journey and tracks their behavior metrics."""
    coins = START_COINS
    lives = START_LIVES
    
    player_stats = {
        'player_id': pid,
        'fails_early': 0, # fails in levels 1-10
        'fails_mid': 0,   # fails in levels 11-30
        'fails_late': 0,  # fails in levels 31-50
        'continues_used': 0,
    }
    
    for level in range(1, TOTAL_LEVELS + 1):
        win_rate = get_level_win_rate(level)
        while True:
            if lives <= 0:
                player_stats['churned'] = 1
                player_stats['max_level_reached'] = level
                player_stats['final_coins'] = coins
                return player_stats
                
            if random.random() <= win_rate:
                coins += COIN_REWARD
                break
            else:
                # Log where they failed feature extraction
                if level <= 10: player_stats['fails_early'] += 1
                elif level <= 30: player_stats['fails_mid'] += 1
                else: player_stats['fails_late'] += 1
                
                if coins >= CONTINUE_COST:
                    coins -= CONTINUE_COST
                    player_stats['continues_used'] += 1
                    coins += COIN_REWARD
                    break
                else:
                    lives -= 1
                    
    player_stats['churned'] = 0
    player_stats['max_level_reached'] = TOTAL_LEVELS
    player_stats['final_coins'] = coins
    return player_stats

def run_simulation():
    print(f"Generating synthetic dataset for {NUM_PLAYERS} players...")
    results = [simulate_player(i) for i in range(NUM_PLAYERS)]
    df = pd.DataFrame(results)
    
    # Save the generated data to a CSV for scikit-learn
    df.to_csv("player_data.csv", index=False)
    print("Dataset saved to player_data.csv. Ready for machine learning analysis!")

if __name__ == "__main__":
    run_simulation()
