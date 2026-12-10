import argparse
import gymnasium as gym
import minigrid

def evaluate(episodes=100, seed=42):
    env = gym.make("BabyAI-GoToRedBall-v0")
    successes, total_return = 0, 0.0
    env.action_space.seed(seed)
    try:
        for i in range(episodes):
            obs, info = env.reset(seed=seed + i)
            done, episode_return = False, 0.0
            while not done:
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                episode_return += float(reward)
                done = terminated or truncated
            successes += int(episode_return > 0)
            total_return += episode_return
    finally:
        env.close()
    print(f"Episodes: {episodes}")
    print(f"Success rate: {successes / episodes:.2%}")
    print(f"Mean return: {total_return / episodes:.6f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    evaluate(args.episodes, args.seed)
