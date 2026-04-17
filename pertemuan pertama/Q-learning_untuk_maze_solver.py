import numpy as np

# ======================
# 1. Definisi environment (maze 3x3)
# ======================
# 0 = jalan, 1 = tembok, 2 = goal
maze = np.array([
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 2]
])

# ======================
# 2. Fungsi bantu
# ======================
def state_to_pos(state):
    return state // 3, state % 3

def pos_to_state(row, col):
    return row * 3 + col

def take_action(state, action, maze):
    row, col = state_to_pos(state)

    # 0=up, 1=down, 2=left, 3=right
    if action == 0:    # up
        new_row, new_col = row - 1, col
    elif action == 1:  # down
        new_row, new_col = row + 1, col
    elif action == 2:  # left
        new_row, new_col = row, col - 1
    else:              # right
        new_row, new_col = row, col + 1

    # Cek batas dan tembok
    if (0 <= new_row < 3 and 0 <= new_col < 3 and maze[new_row, new_col] != 1):
        row, col = new_row, new_col

    # Reward
    if maze[row, col] == 2:
        return pos_to_state(row, col), 10, True  # goal
    else:
        return pos_to_state(row, col), -1, False  # step biasa

# ======================
# 3. Inisialisasi Q-table
# ======================
q_table = np.zeros((9, 4))

# ======================
# 4. Hyperparameters
# ======================
alpha = 0.1
gamma = 0.9
epsilon = 0.1

# ======================
# 5. Training
# ======================
for episode in range(1000):
    state = 0  # start di (0,0)
    done = False

    while not done:
        # Epsilon-greedy
        if np.random.uniform(0, 1) < epsilon:
            action = np.random.randint(0, 4)
        else:
            action = np.argmax(q_table[state])

        next_state, reward, done = take_action(state, action, maze)

        # Update Q-table
        q_table[state, action] += alpha * (
            reward + gamma * np.max(q_table[next_state]) - q_table[state, action]
        )

        state = next_state

# ======================
# 6. Hasil
# ======================
print("Q-Table:")
print(q_table)

# ======================
# 7. Tes jalur terbaik
# ======================
state = 0
path = [state]

while True:
    action = np.argmax(q_table[state])
    next_state, _, done = take_action(state, action, maze)
    path.append(next_state)
    state = next_state
    if done:
        break

print("\nJalur terbaik (state):", path)