import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

# state --> current velocity, current direction relative to occupational grid, large occupancy grid, arrow + distance to goal, simplified lidar data
# action: velocity + angular velocity
# assumptions: it is a maze like surroundings, meaning that there is 

#using DDPG algorithm, to output my velocity and angular velocity

class ReplayBuffer:
    def __init__(self, state_dim, action_dim, capacity):
        self.capacity = capacity
        self.ptr = 0 # your current empty slot / slot to be replaced
        self.size = 0

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.terminateds = np.zeros((capacity, 1), dtype=np.float32)
        

    def add(self, state, action, next_state, reward, is_terminated):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.next_states[self.ptr] = next_state
        self.rewards[self.ptr] = reward
        self.terminateds[self.ptr] = is_terminated

        self.size = min(self.size + 1, self.capacity)
        self.ptr = (self.ptr + 1) % self.capacity


    def sample(self, batch_size, device):
        indices = np.random.randint(0, self.size, size=batch_size)

        states = torch.tensor(self.states[indices], device=device)
        actions = torch.tensor(self.actions[indices], device=device)
        next_states = torch.tensor(self.next_states[indices], device=device)
        rewards = torch.tensor(self.rewards[indices], device=device)
        terminateds = torch.tensor(self.terminateds[indices], device=device)

        return states, actions, rewards, next_states, terminateds

    def __len__(self):
        return self.size


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()
        )

    def forward(self, state):
        return self.network(state)

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        return self.network(x)

class TD3:
    def __init__(self, state_dim, hidden_dim, action_dim=2,
                 lr_actor=1e-4, lr_critic=1e-3, gamma=0.99, tau=0.005,
                 policy_noise=0.2, noise_clip=0.5, policy_delay=2, device="cpu"):
        self.device = torch.device(device)

        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay
        self.total_it = 0

        # main networks
        self.actor = Actor(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic1 = Critic(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic2 = Critic(state_dim, action_dim, hidden_dim).to(self.device)

        # target networks
        self.target_actor = Actor(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_critic1 = Critic(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_critic2 = Critic(state_dim, action_dim, hidden_dim).to(self.device)

        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        # optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = torch.optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=lr_critic
        )

    def select_action(self, state, tra_noise_std=0.0, ang_noise_std=0.0, angular_bias=0.0):
        state = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            action = self.actor(state).cpu().numpy()[0]

        noise = np.array([
            np.random.normal(0.0, tra_noise_std),
            np.random.normal(angular_bias, ang_noise_std)
        ], dtype=np.float32)

        action += noise

        return np.clip(action, -1.0, 1.0)

    def train(self, replay_buffer, batch_size=256, bc_weight=0.0):
        if len(replay_buffer) < batch_size:
            return None

        self.total_it += 1

        states, actions, rewards, next_states, dones = (
            replay_buffer.sample(batch_size, self.device)
        )

        # --------------------------------
        # 1. Train both critics
        # --------------------------------
        with torch.no_grad():
            # target policy smoothing: clipped noise on the target action
            noise = (torch.randn_like(actions) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_actions = (
                self.target_actor(next_states) + noise
            ).clamp(-1.0, 1.0)

            # clipped double-Q: take the smaller of the two target Q-values
            target_q1 = self.target_critic1(next_states, next_actions)
            target_q2 = self.target_critic2(next_states, next_actions)
            y = rewards + self.gamma * (1 - dones) * torch.min(target_q1, target_q2)

        critic_loss = (
            F.mse_loss(self.critic1(states, actions), y)
            + F.mse_loss(self.critic2(states, actions), y)
        )

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        info = {"critic_loss": critic_loss.item()}

        # --------------------------------
        # 2. Delayed actor + target updates
        # --------------------------------
        if self.total_it % self.policy_delay == 0:
            pi = self.actor(states)
            q_val = self.critic1(states, pi)

            if bc_weight > 0.0:
                # TD3+BC actor loss
                lmbda = 1.0 / (q_val.abs().mean().detach() + 1e-6)
                bc_loss = F.mse_loss(pi, actions)
                actor_loss = -lmbda * q_val.mean() + bc_weight * bc_loss
                info["bc_loss"] = bc_loss.item()
            else:
                actor_loss = -q_val.mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            self.soft_update(self.actor, self.target_actor)
            self.soft_update(self.critic1, self.target_critic1)
            self.soft_update(self.critic2, self.target_critic2)

            info["actor_loss"] = actor_loss.item()

        return info
    
    def soft_update(self, model_ref, target):
        with torch.no_grad():
            for param, target_param in zip(model_ref.parameters(), target.parameters()):
                target_param.data.copy_(
                    self.tau * param.data + (1.0 - self.tau) * target_param.data
                )

