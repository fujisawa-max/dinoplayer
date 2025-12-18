import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from env import ChromeDinoEnv


class DQN(nn.Module):
    def __init__(self, input_shape, n_actions):
        super().__init__()
        c, h, w = input_shape
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c * h * w, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )

    def forward(self, x):
        return self.net(x)


def preprocess(obs):
    arr = np.array(obs, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0)  # channel dim -> (1,H,W)
    return tensor


def main():
    env = ChromeDinoEnv(headless=False)
    n_actions = 2
    input_shape = (1, 84, 84)
    net = DQN(input_shape, n_actions)
    opt = optim.Adam(net.parameters(), lr=1e-3)

    buffer = deque(maxlen=5000)

    eps = 1.0
    for episode in range(100):
        obs = env.reset()
        total = 0.0
        done = False
        step_count = 0
        losses = []

        while not done:
            state = preprocess(obs).unsqueeze(0)  # (1,1,84,84)
            if random.random() < eps:
                action = random.randrange(n_actions)
            else:
                with torch.no_grad():
                    q = net(state)
                    action = int(q.argmax().item())

            next_obs, reward, done, _ = env.step(action)
            buffer.append((obs, action, reward, next_obs, done))
            obs = next_obs
            total += reward
            step_count += 1

            if len(buffer) >= 32:
                batch = random.sample(buffer, 32)
                states = torch.stack([preprocess(b[0]) for b in batch])
                actions = torch.tensor([b[1] for b in batch])
                rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32)
                next_states = torch.stack([preprocess(b[3]) for b in batch])
                dones = torch.tensor([b[4] for b in batch], dtype=torch.float32)

                q_vals = net(states)
                q_val = q_vals.gather(1, actions.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    q_next = net(next_states).max(1)[0]
                    q_target = rewards + 0.99 * q_next * (1 - dones)

                loss = nn.functional.mse_loss(q_val, q_target)
                losses.append(loss.item())
                opt.zero_grad()
                loss.backward()
                opt.step()

        eps = max(0.05, eps * 0.95)
        avg_loss = np.mean(losses) if losses else 0.0
        print(f'Episode {episode+1:3d} | Steps: {step_count:3d} | Total Reward: {total:5.2f} | Avg Loss: {avg_loss:.4f} | Epsilon: {eps:.3f}')

    env.close()


if __name__ == '__main__':
    main()
