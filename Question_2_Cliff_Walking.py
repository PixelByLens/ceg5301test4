import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

# Grid world configuration
WORLD_HEIGHT = 4
WORLD_WIDTH = 6
START = [WORLD_HEIGHT - 1, 0]
GOAL = [WORLD_HEIGHT - 1, WORLD_WIDTH - 1]

# Learning setup
EPSILON = 0.1
ALPHA = 0.1
GAMMA = 1
TRAIN_EPISODES = 500
EVAL_EPISODES = 200
RUNS = 100
MAX_STEPS_PER_EPISODE = 1000

# Actions
ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3
ACTIONS = [ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT]


def step(state, action):
    """Apply one environment transition."""
    i, j = state
    if action == ACTION_UP:
        next_state = [max(i - 1, 0), j]
    elif action == ACTION_DOWN:
        next_state = [min(i + 1, WORLD_HEIGHT - 1), j]
    elif action == ACTION_LEFT:
        next_state = [i, max(j - 1, 0)]
    elif action == ACTION_RIGHT:
        next_state = [i, min(j + 1, WORLD_WIDTH - 1)]
    else:
        raise ValueError(f'Unknown action: {action}')

    reward = -1
    if (action == ACTION_DOWN and i == WORLD_HEIGHT - 2 and 1 <= j <= WORLD_WIDTH - 2) or (
        action == ACTION_RIGHT and state == START
    ):
        reward = -300
        next_state = START.copy()

    return next_state, reward


def choose_action(state, q_value, epsilon=EPSILON, deterministic=False):
    """Choose an action using epsilon-greedy exploration."""
    if not deterministic and np.random.binomial(1, epsilon) == 1:
        return np.random.choice(ACTIONS)

    values = q_value[state[0], state[1], :]
    if deterministic:
        return int(np.argmax(values))

    greedy_actions = [action for action, value in enumerate(values) if value == np.max(values)]
    return np.random.choice(greedy_actions)


def sarsa(q_value, episode=None, step_size=ALPHA, max_steps=MAX_STEPS_PER_EPISODE):
    """Run one SARSA episode and return the episode reward."""
    epsilon = EPSILON if episode is None else 1 / (10 * episode + 1)
    state = START.copy()
    action = choose_action(state, q_value, epsilon=epsilon)
    rewards = 0.0

    for _ in range(max_steps):
        if state == GOAL:
            break

        next_state, reward = step(state, action)
        rewards += reward

        if next_state == GOAL:
            target = reward
            next_action = None
        else:
            next_action = choose_action(next_state, q_value, epsilon=epsilon)
            target = reward + GAMMA * q_value[next_state[0], next_state[1], next_action]

        q_value[state[0], state[1], action] += step_size * (
            target - q_value[state[0], state[1], action]
        )

        state = next_state
        if next_action is not None:
            action = next_action

    return rewards


def q_learning(q_value, step_size=ALPHA, max_steps=MAX_STEPS_PER_EPISODE):
    """Run one Q-learning episode and return the episode reward."""
    state = START.copy()
    rewards = 0.0

    for _ in range(max_steps):
        if state == GOAL:
            break

        action = choose_action(state, q_value, epsilon=EPSILON)
        next_state, reward = step(state, action)
        rewards += reward

        if next_state == GOAL:
            target = reward
        else:
            target = reward + GAMMA * np.max(q_value[next_state[0], next_state[1], :])

        q_value[state[0], state[1], action] += step_size * (
            target - q_value[state[0], state[1], action]
        )
        state = next_state

    return rewards


def deploy_learned_policy(q_value, max_steps=MAX_STEPS_PER_EPISODE):
    """Evaluate the deterministic greedy policy derived from a learned Q-table."""
    state = START.copy()
    rewards = 0.0

    for _ in range(max_steps):
        if state == GOAL:
            break

        action = choose_action(state, q_value, epsilon=0, deterministic=True)
        next_state, reward = step(state, action)
        rewards += reward
        state = next_state

    return rewards


def display_optimal_policy(q_value):
    optimal_policy = []
    for i in range(WORLD_HEIGHT):
        row = []
        for j in range(WORLD_WIDTH):
            if [i, j] == GOAL:
                row.append('G')
                continue
            if [i, j] == START:
                row.append('S')
                continue

            best_action = int(np.argmax(q_value[i, j, :]))
            if best_action == ACTION_UP:
                row.append('U')
            elif best_action == ACTION_DOWN:
                row.append('D')
            elif best_action == ACTION_LEFT:
                row.append('L')
            else:
                row.append('R')
        optimal_policy.append(row)

    for row in optimal_policy:
        print(row)


def plot_policy(q_value, title, filename):
    policy = np.argmax(q_value, axis=2)
    arrows = {
        ACTION_UP: '↑',
        ACTION_DOWN: '↓',
        ACTION_LEFT: '←',
        ACTION_RIGHT: '→',
    }

    fig, ax = plt.subplots()
    ax.set_title(title)

    for i in range(WORLD_HEIGHT):
        for j in range(WORLD_WIDTH):
            if [i, j] == GOAL:
                label = 'G'
            elif [i, j] == START:
                label = 'S'
            elif i == WORLD_HEIGHT - 1 and 1 <= j <= WORLD_WIDTH - 2:
                label = 'Cliff'
            else:
                label = arrows[policy[i, j]]
            ax.text(j, i, label, ha='center', va='center', fontsize=14)

    ax.set_xlim(-0.5, WORLD_WIDTH - 0.5)
    ax.set_ylim(WORLD_HEIGHT - 0.5, -0.5)
    ax.set_xticks(range(WORLD_WIDTH))
    ax.set_yticks(range(WORLD_HEIGHT))
    ax.grid()
    plt.savefig(filename)
    plt.close()


def train_for_part1():
    """Average training rewards over multiple independent runs."""
    rewards_sarsa = np.zeros(TRAIN_EPISODES)
    rewards_q_learning = np.zeros(TRAIN_EPISODES)

    for _ in tqdm(range(RUNS)):
        q_sarsa = np.zeros((WORLD_HEIGHT, WORLD_WIDTH, len(ACTIONS)))
        q_q_learning = np.zeros_like(q_sarsa)

        for episode in range(TRAIN_EPISODES):
            rewards_sarsa[episode] += sarsa(q_sarsa)
            rewards_q_learning[episode] += q_learning(q_q_learning)

    rewards_sarsa /= RUNS
    rewards_q_learning /= RUNS
    return rewards_sarsa, rewards_q_learning


def train_policy(use_decaying_sarsa=False):
    """Train one SARSA agent and one Q-learning agent for 500 episodes."""
    q_sarsa = np.zeros((WORLD_HEIGHT, WORLD_WIDTH, len(ACTIONS)))
    q_q_learning = np.zeros_like(q_sarsa)

    for episode in range(TRAIN_EPISODES):
        sarsa_episode = episode if use_decaying_sarsa else None
        sarsa(q_sarsa, episode=sarsa_episode)
        q_learning(q_q_learning)

    return q_sarsa, q_q_learning


def evaluate_policy(q_value, episodes=EVAL_EPISODES):
    rewards = [deploy_learned_policy(q_value) for _ in range(episodes)]
    return np.cumsum(rewards)


def plot_training_curve(rewards_sarsa, rewards_q_learning):
    plt.plot(rewards_sarsa, label='SARSA')
    plt.plot(rewards_q_learning, label='Q-Learning', linestyle='dashed')
    plt.xlabel('Episodes')
    plt.ylabel('Sum of rewards during episode')
    plt.title('Question 2.1: Sum of Rewards During Episode')
    plt.ylim([-320, 10])
    plt.legend(loc='upper left')
    plt.grid()
    plt.savefig('Online_Performance_Comparison.png')
    plt.close()


def plot_cumulative_rewards(sarsa_cum, q_cum, title, filename, sarsa_label):
    plt.plot(sarsa_cum, label=sarsa_label)
    plt.plot(q_cum, label='Q-learning')
    plt.xlabel('Episode')
    plt.ylabel('Cumulative Reward')
    plt.title(title)
    plt.legend()
    plt.grid()
    plt.savefig(filename)
    plt.close()


def run_question_2():
    rewards_sarsa, rewards_q_learning = train_for_part1()
    plot_training_curve(rewards_sarsa, rewards_q_learning)

    q_sarsa_part1, q_q_learning_part1 = train_policy(use_decaying_sarsa=False)
    print('Part 1 - SARSA Optimal Policy:')
    display_optimal_policy(q_sarsa_part1)
    print('Part 1 - Q-Learning Optimal Policy:')
    display_optimal_policy(q_q_learning_part1)
    plot_policy(q_sarsa_part1, 'Part 1 SARSA Policy', 'Q_sarsa_part1_policy.png')
    plot_policy(q_q_learning_part1, 'Part 1 Q-Learning Policy', 'Q_q_learning_part1_policy.png')

    q_sarsa_part2, q_q_learning_part2 = train_policy(use_decaying_sarsa=False)
    sarsa_cum_part2 = evaluate_policy(q_sarsa_part2)
    q_cum_part2 = evaluate_policy(q_q_learning_part2)
    plot_cumulative_rewards(
        sarsa_cum_part2,
        q_cum_part2,
        title='Question 2.2: Greedy Policy Performance',
        filename='task2_cumulative_reward.png',
        sarsa_label='SARSA',
    )

    q_sarsa_part3, q_q_learning_part3 = train_policy(use_decaying_sarsa=True)
    sarsa_cum_part3 = evaluate_policy(q_sarsa_part3)
    q_cum_part3 = evaluate_policy(q_q_learning_part3)
    plot_cumulative_rewards(
        sarsa_cum_part3,
        q_cum_part3,
        title='Question 2.3: Decaying Epsilon for SARSA',
        filename='task3_cumulative_reward.png',
        sarsa_label='SARSA-decay',
    )

    print('Part 2 - SARSA Optimal Policy:')
    display_optimal_policy(q_sarsa_part2)
    print('Part 2 - Q-Learning Optimal Policy:')
    display_optimal_policy(q_q_learning_part2)
    print('Part 3 - SARSA Optimal Policy (decaying epsilon):')
    display_optimal_policy(q_sarsa_part3)
    print('Part 3 - Q-Learning Optimal Policy:')
    display_optimal_policy(q_q_learning_part3)

    plot_policy(q_sarsa_part2, 'Part 2 SARSA Policy', 'Q_sarsa_part2_policy.png')
    plot_policy(q_q_learning_part2, 'Part 2 Q-Learning Policy', 'Q_q_learning_part2_policy.png')
    plot_policy(q_sarsa_part3, 'Part 3 SARSA Policy (decaying epsilon)', 'Q_sarsa_part3_policy.png')
    plot_policy(q_q_learning_part3, 'Part 3 Q-Learning Policy', 'Q_q_learning_part3_policy.png')


if __name__ == '__main__':
    run_question_2()
