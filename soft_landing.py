"""Soft Landings on the Moon and Mars: fuel-limited, damage-constrained RL (CS 175).

Self-contained experiment script for long runs (e.g. Colab). The environment wrappers and the
calibration (d_max 36, fuel capacity 170) are the ones built and checked in soft_landing.ipynb.

Commands (every step is resumable: finished runs and evaluations are skipped):

    python soft_landing.py train     --out OUT [--agents A1 A2 A3] [--regimes windy_mars moon generalist]
                                     [--seeds 0 1 2] [--w 1] [--cost_limit 1.8] [--steps 2000000] [--workers N]
    python soft_landing.py evaluate  --out OUT [--episodes 100] [--deterministic] [--workers N]
    python soft_landing.py summarize --out OUT [--deterministic]
    python soft_landing.py video     --out OUT --run A3_windy_mars_s0 [--gravity -3.71 --wind 10 --episodes 3]

Agents: A0 heuristic (evaluation only), A1 PPO, A2 PPO + penalty r - w*D, A3 PPO-Lagrangian.

An episode ends as landed when the lander falls asleep (Gymnasium) or settles: both legs down, speed
< 0.1 and spin < 0.1 for 30 steps. on_pad = came to rest on the centred, flat helipad (|x| <= 0.2).
"""

import argparse
import json
import math
import os
import random
import time
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gymnasium.envs.box2d.lunar_lander import heuristic
from torch.distributions import Normal

# ----------------------------------------------------------------------------------------------
# Settings (calibration from the notebook; experiment design from the proposal)
# ----------------------------------------------------------------------------------------------

D_MAX = 36.0            # damage cap: touchdown D saturates at 3.5 m/s (P(crash) ~ 0.9); a crash scores D_MAX
FUEL_CAPACITY = 170.0   # a careful 1 m/s descent fits even at gravity -4.5, wind 12
DAMAGE_LIMITS = dict(v_safe=0.5, h_safe=1.0, theta_safe=0.2, d_max=D_MAX)
COST_LIMIT = 1.8        # A3 damage limit d: 5% of D_MAX, i.e. at most 5% crashes if there is no other damage
TURBULENCE = 1.5        # turbulence whenever wind > 0
EARTH_GRAVITY = -10.0   # Gymnasium's default; its random start push is tuned for this gravity
SCALE_START_PUSH = True # scale the start velocity by sqrt(g / -10), so lateral drift before touchdown
                        # is about the same at every gravity (fall time grows as 1/sqrt(|g|))
SETTLE_STEPS = 30       # settle rule: the episode ends as landed once both legs touch and the lander stays
SETTLE_SPEED = 0.1      # slower than SETTLE_SPEED (m/s) and spins slower than SETTLE_SPIN (rad/s) for
SETTLE_SPIN = 0.1       # SETTLE_STEPS steps (0.6 s). Box2D sleep alone is not enough: any engine impulse
                        # wakes the lander, so a noisy policy that touched down could run to the time limit
PAD_HALF_WIDTH = 0.2    # the helipad (always centred, flat terrain) spans |x| <= 0.2 in observation units

REGIMES = {
    "moon":       dict(gravity=-1.62, wind_power=0.0, turbulence_power=0.0, budget=1.0),
    "windy_mars": dict(gravity=-3.71, wind_power=10.0, turbulence_power=TURBULENCE, budget=1.0),
    "generalist": dict(gravity=(-4.5, -1.5), wind_power=(0.0, 12.0), turbulence_power=TURBULENCE, budget=(0.5, 1.0)),
}
EVAL_GRAVITY = [-1.62, -2.5, -3.71, -5.0]
EVAL_WIND = [0.0, 5.0, 10.0, 15.0]
EVAL_BUDGET = [0.5, 0.75, 1.0]
EVAL_SEED = 10_000      # held-out episode seeds: EVAL_SEED + episode, the same for every policy

PPO_CONFIG = dict(num_envs=16, num_steps=256, gamma=0.99, gae_lambda=0.95, lr=3e-4, update_epochs=10,
                  num_minibatches=16, clip_coef=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                  log_std_init=0.0, lambda_lr=0.02, lambda_init=0.0)

# ----------------------------------------------------------------------------------------------
# Environment wrappers
# ----------------------------------------------------------------------------------------------


class PlanetaryPhysics(gym.Wrapper):
    """Set gravity, wind and turbulence before each reset; each is a number or a (low, high) range."""

    def __init__(self, env, gravity=-10.0, wind_power=0.0, turbulence_power=0.0):
        super().__init__(env)
        self.settings = {"gravity": gravity, "wind_power": wind_power, "turbulence_power": turbulence_power}
        self._rng = np.random.default_rng()
        self.physics = {}

    def _draw(self, value):
        if isinstance(value, (tuple, list)):
            return float(self._rng.uniform(*value))
        return float(value)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        g = self._draw(self.settings["gravity"])
        wind = self._draw(self.settings["wind_power"])
        turb = self._draw(self.settings["turbulence_power"])
        if not -12.0 < g < 0.0:
            raise ValueError(f"gravity must be in (-12, 0), got {g}")
        base = self.env.unwrapped
        base.gravity, base.wind_power, base.turbulence_power = g, wind, turb
        base.enable_wind = wind > 0
        self.physics = {"gravity": g, "wind_power": wind, "turbulence_power": turb if wind > 0 else 0.0}
        obs, info = self.env.reset(seed=seed, options=options)
        if SCALE_START_PUSH:
            obs = self._scale_start_push(obs, math.sqrt(min(1.0, g / EARTH_GRAVITY)))
        info["physics"] = dict(self.physics)
        return obs, info

    def _scale_start_push(self, obs, k):
        """Scale the lander's (and legs') start velocity by k and keep the observation and the reward
        shaping consistent with it, so the first step gets no spurious shaping reward."""
        base = self.env.unwrapped
        for body in [base.lander] + base.legs:
            v = body.linearVelocity
            body.linearVelocity = (v.x * k, v.y * k)
        obs = np.array(obs, dtype=np.float32)
        speed_before = math.hypot(obs[2], obs[3])
        obs[2] *= k
        obs[3] *= k
        if base.prev_shaping is not None:
            base.prev_shaping += 100.0 * (speed_before - math.hypot(obs[2], obs[3]))
        return obs


def engine_power(action):
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    m_power = (a[0] + 1.0) * 0.5 if a[0] > 0.0 else 0.0
    s_power = abs(a[1]) if abs(a[1]) > 0.5 else 0.0
    return m_power, s_power


class FuelTank(gym.Wrapper):
    """Finite fuel: each step burns m_power + 0.1 * s_power; an empty tank cuts both engines.
    Remaining fuel / capacity is appended to the observation (obs[8])."""

    SIDE_COST = 0.1

    def __init__(self, env, fuel_capacity=FUEL_CAPACITY, budget=1.0):
        super().__init__(env)
        self.fuel_capacity = float(fuel_capacity)
        self.budget = budget
        self._rng = np.random.default_rng()
        low = np.append(env.observation_space.low, 0.0).astype(np.float32)
        high = np.append(env.observation_space.high, 1.0).astype(np.float32)
        self.observation_space = gym.spaces.Box(low, high, dtype=np.float32)
        self.fuel = self.fuel_start = self.fuel_capacity

    def _obs(self, obs):
        return np.append(obs, self.fuel / self.fuel_capacity).astype(np.float32)

    def _info(self, info):
        info["fuel_remaining"] = self.fuel
        info["fuel_used"] = self.fuel_start - self.fuel
        info["out_of_fuel"] = self.fuel <= 0.0
        return info

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed + 1)
        b = self.budget
        b = float(self._rng.uniform(*b)) if isinstance(b, (tuple, list)) else float(b)
        self.fuel = self.fuel_start = self.fuel_capacity * b
        obs, info = self.env.reset(seed=seed, options=options)
        info["fuel_budget"] = b
        return self._obs(obs), self._info(info)

    def step(self, action):
        if self.fuel > 0.0:
            m_power, s_power = engine_power(action)
            self.fuel = max(0.0, self.fuel - (m_power + self.SIDE_COST * s_power))
        else:
            action = np.zeros(2, dtype=np.float32)
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._obs(obs), reward, terminated, truncated, self._info(info)


def damage_score(v_vertical, v_horizontal, tilt, v_safe=0.5, h_safe=1.0, theta_safe=0.2, d_max=D_MAX):
    e_v = max(0.0, -v_vertical - v_safe)
    e_h = max(0.0, abs(v_horizontal) - h_safe)
    e_t = max(0.0, abs(tilt) - theta_safe)
    return min(d_max, (e_v / v_safe) ** 2 + (e_h / h_safe) ** 2 + (e_t / theta_safe) ** 2)


class TouchdownDamage(gym.Wrapper):
    """Score damage D at the first leg contact; a crash scores d_max. info['cost'] = D on the last step.

    Also applies the settle rule: once both legs touch and speed and spin stay under SETTLE_SPEED and
    SETTLE_SPIN for SETTLE_STEPS steps, the episode ends as landed (at rest), with the same +100 reward
    that Gymnasium gives when the lander falls asleep. info['on_pad'] says whether it came to rest on the pad.
    """

    def __init__(self, env, v_safe=0.5, h_safe=1.0, theta_safe=0.2, d_max=D_MAX):
        super().__init__(env)
        self.limits = dict(v_safe=v_safe, h_safe=h_safe, theta_safe=theta_safe, d_max=d_max)
        self.touchdown = None
        self.calm_steps = 0

    def reset(self, *, seed=None, options=None):
        self.touchdown = None
        self.calm_steps = 0
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        base = self.env.unwrapped
        vel, angle = base.lander.linearVelocity, base.lander.angle
        before = (float(vel.x), float(vel.y), float(angle))
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.touchdown is None and (base.legs[0].ground_contact or base.legs[1].ground_contact):
            vx, vy, tilt = before
            self.touchdown = dict(v_vertical=vy, v_horizontal=vx, tilt=tilt,
                                  damage=damage_score(vy, vx, tilt, **self.limits))
        both_legs = bool(base.legs[0].ground_contact and base.legs[1].ground_contact)
        v = base.lander.linearVelocity
        calm = both_legs and math.hypot(v.x, v.y) < SETTLE_SPEED and abs(base.lander.angularVelocity) < SETTLE_SPIN
        self.calm_steps = self.calm_steps + 1 if calm else 0
        settled = False
        if not terminated and self.calm_steps >= SETTLE_STEPS:
            terminated, truncated, settled = True, False, True
            reward = 100.0
        info["cost"] = 0.0
        if terminated or truncated:
            off_screen = bool(abs(obs[0]) >= 1.0)
            crashed = bool(base.game_over or off_screen)
            at_rest = bool(terminated and not crashed and (settled or not base.lander.awake))
            td = self.touchdown or dict(v_vertical=np.nan, v_horizontal=np.nan, tilt=np.nan, damage=0.0)
            damage = self.limits["d_max"] if crashed else td["damage"]
            info.update(touchdown=self.touchdown is not None, crashed=crashed, off_screen=off_screen,
                        at_rest=at_rest, damage=damage, touchdown_damage=td["damage"],
                        v_vertical=td["v_vertical"], v_horizontal=td["v_horizontal"], tilt=td["tilt"],
                        settled=settled, on_pad=bool(at_rest and both_legs and abs(obs[0]) <= PAD_HALF_WIDTH),
                        safe_landing=bool(both_legs and at_rest and not crashed and damage == 0.0))
            info["cost"] = damage
        return obs, reward, terminated, truncated, info


def make_env(gravity=-10.0, wind_power=0.0, turbulence_power=0.0, budget=1.0, render_mode=None):
    env = gym.make("LunarLanderContinuous-v3", render_mode=render_mode)
    env = PlanetaryPhysics(env, gravity=gravity, wind_power=wind_power, turbulence_power=turbulence_power)
    env = FuelTank(env, fuel_capacity=FUEL_CAPACITY, budget=budget)
    return TouchdownDamage(env, **DAMAGE_LIMITS)


# ----------------------------------------------------------------------------------------------
# PPO (shared by A1, A2, A3)
# ----------------------------------------------------------------------------------------------


class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=np.float64).reshape(-1, *self.mean.shape)
        b_mean, b_var, b_count = x.mean(0), x.var(0), x.shape[0]
        delta, total = b_mean - self.mean, self.count + b_count
        self.mean = self.mean + delta * b_count / total
        m2 = self.var * self.count + b_var * b_count + delta**2 * self.count * b_count / total
        self.var, self.count = m2 / total, total

    def state(self):
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": self.count}


def layer(n_in, n_out, std=math.sqrt(2)):
    lin = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(lin.weight, std)
    nn.init.constant_(lin.bias, 0.0)
    return lin


class Agent(nn.Module):
    """Gaussian policy, reward critic and (for A3) a cost critic. Observation normalization is inside."""


    def __init__(self, obs_dim, act_dim, hidden=64, cost_critic=False, log_std_init=0.0):
        super().__init__()

        def critic():
            return nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(), layer(hidden, 1, std=1.0))

        self.actor = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(),
                                   layer(hidden, act_dim, std=0.01))
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))
        self.critic = critic()
        self.cost_critic = critic() if cost_critic else None
        self.obs_rms = RunningMeanStd((obs_dim,))

    def norm(self, obs):
        z = (np.asarray(obs, dtype=np.float64) - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + 1e-8)
        return torch.as_tensor(np.clip(z, -10, 10), dtype=torch.float32)

    def dist(self, x):
        mean = self.actor(x)
        return Normal(mean, self.log_std.exp().expand_as(mean))

    @torch.no_grad()
    def act(self, obs, deterministic=True):
        mean = self.actor(self.norm(obs))
        return (mean if deterministic else Normal(mean, self.log_std.exp()).sample()).numpy()


def gae(rewards, values, dones, last_value, gamma, lam):
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(len(rewards))):
        next_v = last_value if t == len(rewards) - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_v * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + values


def train_ppo(env_fn, total_steps, agent_type="A1", w=0.0, cost_limit=COST_LIMIT, seed=0, config=None,
              log_every=250_000, verbose=True):
    """Train A1 (env reward), A2 (reward - w * D) or A3 (PPO-Lagrangian with damage limit cost_limit).

    A2: the penalty is applied on the step where D is scored (the last step of the episode).
    A3: a cost critic learns the value of c = D / D_MAX. The policy uses (A_r - lam * A_c) / (1 + lam),
    with A_r standardized and A_c centred per minibatch. After each rollout,
    lam <- max(0, lam + lambda_lr * (C_hat - d)), where C_hat is the mean D of the episodes that ended in
    that rollout. Returns (agent, episode log); A3 logs lam on every episode row.
    """
    cfg = {**PPO_CONFIG, **(config or {})}
    n_env, n_steps = cfg["num_envs"], cfg["num_steps"]
    batch = n_env * n_steps
    mb = batch // cfg["num_minibatches"]
    n_updates = total_steps // batch
    lagrangian = agent_type == "A3"

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    envs = [env_fn() for _ in range(n_env)]
    obs = np.stack([e.reset(seed=seed * 1000 + i)[0] for i, e in enumerate(envs)])
    obs_dim, act_dim = envs[0].observation_space.shape[0], envs[0].action_space.shape[0]
    agent = Agent(obs_dim, act_dim, cost_critic=lagrangian, log_std_init=cfg["log_std_init"])
    opt = torch.optim.Adam(agent.parameters(), lr=cfg["lr"], eps=1e-5)
    lam = float(cfg["lambda_init"])

    ret_rms, disc_ret = RunningMeanStd(), np.zeros(n_env)
    ep_ret, ep_len = np.zeros(n_env), np.zeros(n_env, dtype=int)
    log, step, next_print = [], 0, log_every

    for update in range(n_updates):
        opt.param_groups[0]["lr"] = cfg["lr"] * (1 - update / n_updates)
        buf_x = torch.zeros((n_steps, n_env, obs_dim))
        buf_act = torch.zeros((n_steps, n_env, act_dim))
        buf_logp = torch.zeros((n_steps, n_env))
        buf_rew, buf_cost = np.zeros((n_steps, n_env)), np.zeros((n_steps, n_env))
        buf_done = np.zeros((n_steps, n_env))
        buf_val, buf_cval = np.zeros((n_steps, n_env)), np.zeros((n_steps, n_env))
        rollout_damage = []

        for t in range(n_steps):
            agent.obs_rms.update(obs)
            x = agent.norm(obs)
            with torch.no_grad():
                d = agent.dist(x)
                a = d.sample()
                buf_logp[t] = d.log_prob(a).sum(-1)
                buf_val[t] = agent.critic(x).squeeze(-1).numpy()
                if lagrangian:
                    buf_cval[t] = agent.cost_critic(x).squeeze(-1).numpy()
            buf_x[t], buf_act[t] = x, a
            for i, e in enumerate(envs):
                o, r, term, trunc, info = e.step(a[i].numpy())
                ep_ret[i] += r
                ep_len[i] += 1
                train_r = r - w * info["cost"] if agent_type == "A2" else r
                disc_ret[i] = disc_ret[i] * cfg["gamma"] + train_r
                buf_rew[t, i] = train_r
                buf_cost[t, i] = info["cost"] / D_MAX
                if term or trunc:
                    buf_done[t, i] = 1.0
                    rollout_damage.append(info["damage"])
                    log.append({"step": step + t * n_env + i, "return": ep_ret[i], "length": ep_len[i],
                                "crashed": info["crashed"], "off_screen": info["off_screen"],
                                "safe_landing": info["safe_landing"], "on_pad": info["on_pad"], "damage": info["damage"],
                                "fuel_used": info["fuel_used"], "out_of_fuel": info["out_of_fuel"],
                                "lambda": lam})
                    ep_ret[i] = ep_len[i] = disc_ret[i] = 0
                    o, _ = e.reset()
                obs[i] = o
            ret_rms.update(disc_ret)
        step += batch

        with torch.no_grad():
            xl = agent.norm(obs)
            last_v = agent.critic(xl).squeeze(-1).numpy()
            last_cv = agent.cost_critic(xl).squeeze(-1).numpy() if lagrangian else 0.0
        adv, ret = gae(buf_rew / np.sqrt(ret_rms.var + 1e-8), buf_val, buf_done, last_v, cfg["gamma"], cfg["gae_lambda"])
        b_x, b_act, b_logp = buf_x.reshape(batch, -1), buf_act.reshape(batch, -1), buf_logp.reshape(batch)
        b_adv = torch.as_tensor(adv.reshape(batch), dtype=torch.float32)
        b_ret = torch.as_tensor(ret.reshape(batch), dtype=torch.float32)
        if lagrangian:
            cadv, cret = gae(buf_cost, buf_cval, buf_done, last_cv, cfg["gamma"], cfg["gae_lambda"])
            b_cadv = torch.as_tensor(cadv.reshape(batch), dtype=torch.float32)
            b_cret = torch.as_tensor(cret.reshape(batch), dtype=torch.float32)

        for _ in range(cfg["update_epochs"]):
            for idx in torch.randperm(batch).split(mb):
                d = agent.dist(b_x[idx])
                ratio = (d.log_prob(b_act[idx]).sum(-1) - b_logp[idx]).exp()
                a_mb = b_adv[idx]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                if lagrangian:
                    c_mb = b_cadv[idx] - b_cadv[idx].mean()
                    a_mb = (a_mb - lam * c_mb) / (1.0 + lam)
                pg_loss = torch.max(-a_mb * ratio,
                                    -a_mb * ratio.clamp(1 - cfg["clip_coef"], 1 + cfg["clip_coef"])).mean()
                v_loss = 0.5 * ((agent.critic(b_x[idx]).squeeze(-1) - b_ret[idx]) ** 2).mean()
                if lagrangian:
                    v_loss = v_loss + 0.5 * ((agent.cost_critic(b_x[idx]).squeeze(-1) - b_cret[idx]) ** 2).mean()
                loss = pg_loss + cfg["vf_coef"] * v_loss - cfg["ent_coef"] * d.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg["max_grad_norm"])
                opt.step()

        if lagrangian and rollout_damage:
            lam = max(0.0, lam + cfg["lambda_lr"] * (float(np.mean(rollout_damage)) - cost_limit))

        if verbose and step >= next_print and log:
            recent = pd.DataFrame(log[-200:])
            print(f"  {step:>9,d} steps | return {recent['return'].mean():7.1f} | crash {recent.crashed.mean():.2f} "
                  f"| safe {recent.safe_landing.mean():.2f} | D {recent.damage.mean():5.2f} "
                  f"| fuel {recent.fuel_used.mean():5.1f}" + (f" | lambda {lam:.2f}" if lagrangian else ""), flush=True)
            next_print += log_every

    for e in envs:
        e.close()
    return agent, pd.DataFrame(log)


def save_agent(agent, log, path, meta):
    torch.save({"model": agent.state_dict(), "obs_rms": agent.obs_rms.state(), "meta": meta}, path)
    log.to_csv(str(path).replace(".pt", "_log.csv"), index=False)


def load_agent(path):
    ck = torch.load(path, weights_only=False)
    sd = ck["model"]
    agent = Agent(sd["actor.0.weight"].shape[1], sd["log_std"].shape[0],
                  cost_critic=any(k.startswith("cost_critic") for k in sd))
    agent.load_state_dict(sd)
    agent.obs_rms.__dict__.update(ck["obs_rms"])
    return agent, ck["meta"]


class HeuristicAgent:
    """A0: Gymnasium's hand-coded controller (reads the first 8 observations)."""

    def __init__(self):
        self.env = None

    def act(self, obs, deterministic=True):
        return heuristic(self.env.unwrapped, obs[:8])


# ----------------------------------------------------------------------------------------------
# Experiment grid
# ----------------------------------------------------------------------------------------------


def run_name(agent_type, regime, seed, w=None):
    tag = f"A2w{w:g}" if agent_type == "A2" else agent_type
    return f"{tag}_{regime}_s{seed}"


def _train_job(job):
    torch.set_num_threads(1)
    out, name, agent_type, w, regime, seed, steps, cost_limit = job
    path = Path(out) / "runs" / f"{name}.pt"
    if path.exists():
        return name, "skipped"
    t0 = time.time()
    print(f"[start] {name}", flush=True)
    agent, log = train_ppo(lambda: make_env(**REGIMES[regime]), steps, agent_type=agent_type, w=w or 0.0,
                           cost_limit=cost_limit, seed=seed, verbose=True)
    tmp = path.with_suffix(".tmp.pt")
    save_agent(agent, log, tmp, {"agent": agent_type, "w": w, "regime": regime, "seed": seed, "steps": steps,
                                 "cost_limit": cost_limit, "scale_start_push": SCALE_START_PUSH,
                                 "config": PPO_CONFIG})
    os.replace(tmp, path)
    os.replace(str(tmp).replace(".pt", "_log.csv"), str(path).replace(".pt", "_log.csv"))
    minutes = (time.time() - t0) / 60
    print(f"[done]  {name} in {minutes:.1f} min", flush=True)
    return name, f"{minutes:.1f} min"


def cmd_train(args):
    out = Path(args.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    jobs = []
    for agent_type, regime, seed in product(args.agents, args.regimes, args.seeds):
        weights = args.w if agent_type == "A2" else [None]
        for w in weights:
            jobs.append((str(out), run_name(agent_type, regime, seed, w), agent_type, w, regime, seed, args.steps,
                         args.cost_limit))
    todo = [j for j in jobs if not (out / "runs" / f"{j[1]}.pt").exists()]
    est = len(todo) * args.steps / 4500 / 60 / max(1, args.workers)
    print(f"{len(jobs)} runs, {len(todo)} to train on {args.workers} workers; rough time {est:.0f} min "
          f"(assumes ~4.5k steps/s per core)", flush=True)
    with Pool(args.workers) as pool:
        for name, status in pool.imap_unordered(_train_job, todo):
            pass
    print("training finished", flush=True)


def eval_conditions():
    rows = []
    for g, wind, b in product(EVAL_GRAVITY, EVAL_WIND, EVAL_BUDGET):
        rows.append(dict(gravity=g, wind_power=wind, turbulence_power=TURBULENCE if wind > 0 else 0.0, budget=b))
    return rows


def evaluate_policy(agent, n_episodes, conditions, deterministic=False):
    """Run each condition for n_episodes on the held-out seeds EVAL_SEED + episode.

    By default the stochastic policy is evaluated (the one PPO trained, and A3 constrained). Its action
    noise comes from a generator seeded per episode, so results are reproducible. deterministic=True
    uses the mean action. All episodes of a condition are stepped together so the network runs on a
    batch."""
    rows = []
    for cond in conditions:
        envs = [make_env(**cond) for _ in range(n_episodes)]
        obs = np.stack([e.reset(seed=EVAL_SEED + ep)[0] for ep, e in enumerate(envs)])
        noise = [np.random.default_rng(EVAL_SEED + ep) for ep in range(n_episodes)]
        total = np.zeros(n_episodes)
        active = list(range(n_episodes))
        while active:
            if isinstance(agent, HeuristicAgent):
                acts = {i: heuristic(envs[i].unwrapped, obs[i][:8]) for i in active}
            else:
                with torch.no_grad():
                    mean = agent.actor(agent.norm(obs[active])).numpy()
                std = agent.log_std.exp().detach().numpy()
                acts = {}
                for k, i in enumerate(active):
                    acts[i] = mean[k] if deterministic else mean[k] + std * noise[i].standard_normal(len(std))
            still = []
            for i in active:
                o, r, term, trunc, info = envs[i].step(acts[i].astype(np.float32))
                total[i] += r
                obs[i] = o
                if term or trunc:
                    rows.append({**{k: cond[k] for k in ["gravity", "wind_power", "budget"]}, "episode": i,
                                 "return": total[i], "crashed": info["crashed"], "off_screen": info["off_screen"],
                                 "safe_landing": info["safe_landing"], "on_pad": info["on_pad"],
                                 "damage": info["damage"], "fuel_used": info["fuel_used"], "out_of_fuel": info["out_of_fuel"],
                                 "truncated": trunc, "down_speed": -info["v_vertical"]})
                else:
                    still.append(i)
            active = still
        for e in envs:
            e.close()
    return pd.DataFrame(rows).sort_values(["gravity", "wind_power", "budget", "episode"]).reset_index(drop=True)


def _eval_job(job):
    torch.set_num_threads(1)
    out, name, n_episodes, eval_dir, deterministic = job
    dest = Path(out) / eval_dir / f"{name}.csv"
    if dest.exists():
        return name, "skipped"
    t0 = time.time()
    agent = HeuristicAgent() if name == "A0" else load_agent(Path(out) / "runs" / f"{name}.pt")[0]
    df = evaluate_policy(agent, n_episodes, eval_conditions(), deterministic)
    df.insert(0, "run", name)
    tmp = dest.with_suffix(".tmp.csv")
    df.to_csv(tmp, index=False)
    os.replace(tmp, dest)
    print(f"[eval]  {name} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return name, "done"


def eval_dir(deterministic):
    return "eval_deterministic" if deterministic else "eval"


def cmd_evaluate(args):
    out = Path(args.out)
    ed = eval_dir(args.deterministic)
    (out / ed).mkdir(parents=True, exist_ok=True)
    names = ["A0"] + sorted(p.stem for p in (out / "runs").glob("*.pt") if not p.stem.endswith(".tmp"))
    todo = [n for n in names if not (out / ed / f"{n}.csv").exists()]
    print(f"{len(names)} policies, {len(todo)} to evaluate: {len(eval_conditions())} conditions x "
          f"{args.episodes} episodes each", flush=True)
    with Pool(args.workers) as pool:
        for _ in pool.imap_unordered(_eval_job, [(str(out), n, args.episodes, ed, args.deterministic) for n in todo]):
            pass
    print("evaluation finished", flush=True)


# ----------------------------------------------------------------------------------------------
# Metrics and figures
# ----------------------------------------------------------------------------------------------


def iqm(x):
    x = np.sort(np.asarray(x, dtype=float).ravel())
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return x[lo:hi].mean() if hi > lo else x.mean()


def bootstrap_ci(scores, stat=iqm, reps=2000, seed=0):
    """scores: [n_seeds, n_conditions]. Resample seeds with replacement, separately for each condition
    (stratified bootstrap, Agarwal et al. 2021). Returns (point, low, high) for a 95% interval."""
    rng = np.random.default_rng(seed)
    n_seeds, n_cond = scores.shape
    point = stat(scores)
    if n_seeds < 2:
        return point, np.nan, np.nan
    boot = np.empty(reps)
    for r in range(reps):
        idx = rng.integers(0, n_seeds, size=(n_seeds, n_cond))
        boot[r] = stat(np.take_along_axis(scores, idx, axis=0))
    return point, np.quantile(boot, 0.025), np.quantile(boot, 0.975)


def split_name(run):
    if run == "A0":
        return "A0", "heuristic", 0
    parts = run.split("_")
    return parts[0], "_".join(parts[1:-1]), int(parts[-1][1:])


def cmd_summarize(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.out)
    res = out / ("results_deterministic" if args.deterministic else "results")
    res.mkdir(parents=True, exist_ok=True)
    ep = pd.concat([pd.read_csv(p) for p in sorted((out / eval_dir(args.deterministic)).glob("*.csv")) if ".tmp" not in p.name])
    meta = ep.run.map(split_name)
    ep["agent"], ep["regime"], ep["seed"] = [m[0] for m in meta], [m[1] for m in meta], [m[2] for m in meta]

    keys = ["agent", "regime", "seed", "gravity", "wind_power", "budget"]
    if "on_pad" not in ep:  # evaluations made before the on-pad metric existed
        ep["on_pad"] = np.nan
    by_cond = ep.groupby(keys).agg(safe_landing=("safe_landing", "mean"), on_pad=("on_pad", "mean"), crash=("crashed", "mean"),
                                   off_screen=("off_screen", "mean"), damage=("damage", "mean"),
                                   fuel_used=("fuel_used", "mean"), fuel_out=("out_of_fuel", "mean"),
                                   timeout=("truncated", "mean"),
                                   return_=("return", "mean")).reset_index()
    by_cond["meets_limit"] = by_cond.damage <= COST_LIMIT
    by_cond["out_of_range"] = (by_cond.gravity < -4.5) | (by_cond.wind_power > 12)
    by_cond.to_csv(res / "by_condition.csv", index=False)

    metrics = ["safe_landing", "on_pad", "crash", "damage", "fuel_used", "fuel_out", "timeout", "meets_limit"]
    rows = []
    for (agent, regime), g in by_cond.groupby(["agent", "regime"]):
        for subset, gg in [("all", g), ("in_range", g[~g.out_of_range]), ("out_of_range", g[g.out_of_range])]:
            row = {"agent": agent, "regime": regime, "conditions": subset, "seeds": gg.seed.nunique()}
            for m in metrics:
                mat = gg.pivot_table(index="seed", columns=["gravity", "wind_power", "budget"], values=m).values.astype(float)
                p, lo, hi = bootstrap_ci(mat)
                row[f"{m}_iqm"], row[f"{m}_lo"], row[f"{m}_hi"] = p, lo, hi
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(res / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary[summary.conditions == "all"][["agent", "regime", "seeds", "safe_landing_iqm", "safe_landing_lo",
                                                 "safe_landing_hi", "on_pad_iqm", "crash_iqm", "damage_iqm", "fuel_used_iqm",
                                                 "timeout_iqm", "meets_limit_iqm"]].round(3).to_string(index=False))

    agents = sorted(summary.agent.unique())
    regimes = [r for r in ["heuristic", "moon", "windy_mars", "generalist"] if r in set(summary.regime)]
    palette = {"A0": "0.55", "A1": "#4C72B0", "A2": "#DD8452", "A3": "#C44E52"}
    colors = {a: palette.get(a[:2]) for a in summary.agent.unique()}
    s = summary[summary.conditions == "all"]

    # Figure 1: safe-landing rate and damage, IQM with 95% CI, by agent and training regime
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    width = 0.8 / max(1, len(agents))
    for ax, m, title in [(axes[0], "safe_landing", "safe-landing rate"), (axes[1], "damage", f"damage D (crash = {D_MAX:.0f})")]:
        for i, a in enumerate(agents):
            sub = s[s.agent == a].set_index("regime").reindex(regimes)
            xs = np.arange(len(regimes)) + (i - (len(agents) - 1) / 2) * width
            err = np.vstack([sub[f"{m}_iqm"] - sub[f"{m}_lo"], sub[f"{m}_hi"] - sub[f"{m}_iqm"]])
            ax.bar(xs, sub[f"{m}_iqm"], width, yerr=np.nan_to_num(err), capsize=3, label=a,
                   color=colors.get(a, None))
        ax.set_xticks(range(len(regimes)), regimes)
        ax.set_title(f"{title} (IQM, 95% CI)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].axhline(COST_LIMIT, color="k", ls="--", lw=1, label=f"limit d = {COST_LIMIT}")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(res / "fig1_safe_landing_damage.png", dpi=160)
    plt.close()

    # Figure 2: damage vs fuel used, one point per agent x regime (mean over seeds and conditions)
    pts = by_cond.groupby(["agent", "regime"])[["damage", "fuel_used"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    markers = {"heuristic": "*", "moon": "o", "windy_mars": "s", "generalist": "^"}
    for _, r in pts.iterrows():
        ax.scatter(r.fuel_used, r.damage, s=70, marker=markers.get(r.regime, "o"), color=colors.get(r.agent, None))
        ax.annotate(f"{r.agent} {r.regime}", (r.fuel_used, r.damage), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.axhline(COST_LIMIT, color="k", ls="--", lw=1)
    ax.set_xlabel("fuel used per episode")
    ax.set_ylabel("mean damage D")
    ax.set_title("damage vs fuel (all test conditions)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(res / "fig2_damage_vs_fuel.png", dpi=160)
    plt.close()

    # Figure 3: A3 training, lambda and damage over environment steps (mean over seeds)
    logs = sorted((out / "runs").glob("A3_*_log.csv"))
    if logs:
        regs = sorted({split_name(p.stem.replace("_log", ""))[1] for p in logs})
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
        for reg in regs:
            curves = []
            for p in logs:
                if split_name(p.stem.replace("_log", ""))[1] != reg:
                    continue
                lg = pd.read_csv(p)
                lg["bin"] = (lg.step // 50_000) * 50_000
                curves.append(lg.groupby("bin")[["lambda", "damage"]].mean())
            c = pd.concat(curves).groupby(level=0).mean()
            axes[0].plot(c.index, c["lambda"], label=reg)
            axes[1].plot(c.index, c["damage"].rolling(4, min_periods=1).mean(), label=reg)
        axes[1].axhline(COST_LIMIT, color="k", ls="--", lw=1, label=f"limit d = {COST_LIMIT}")
        axes[0].set_title("A3 Lagrange multiplier λ")
        axes[1].set_title("A3 training damage D")
        for ax in axes:
            ax.set_xlabel("environment steps")
            ax.legend(frameon=False, fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        plt.savefig(res / "fig3_a3_lambda.png", dpi=160)
        plt.close()
    print(f"wrote {res}", flush=True)


# ----------------------------------------------------------------------------------------------
# Video
# ----------------------------------------------------------------------------------------------


def cmd_video(args):
    import imageio.v2 as imageio

    out = Path(args.out)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    agent = HeuristicAgent() if args.run == "A0" else load_agent(out / "runs" / f"{args.run}.pt")[0]
    env = make_env(gravity=args.gravity, wind_power=args.wind,
                   turbulence_power=TURBULENCE if args.wind > 0 else 0.0, budget=args.budget, render_mode="rgb_array")
    if isinstance(agent, HeuristicAgent):
        agent.env = env
    frames, outcomes = [], []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=EVAL_SEED + args.first_seed + ep)
        torch.manual_seed(EVAL_SEED + args.first_seed + ep)
        while True:
            frames.append(env.render())
            obs, r, term, trunc, info = env.step(agent.act(obs, args.deterministic))
            if term or trunc:
                frames.extend([env.render()] * 25)
                break
        outcome = ("SAFE" if info["safe_landing"] else "crash" if info["crashed"] else
                   "timeout" if trunc else "landed")
        outcomes.append(f"ep {ep}: {outcome} "
                        f"D={info['damage']:.1f} fuel={info['fuel_used']:.0f}")
    env.close()
    dest = out / "videos" / f"{args.run}_g{args.gravity}_w{args.wind}_b{args.budget}.mp4"
    imageio.mimsave(dest, frames, fps=50, macro_block_size=1)
    print("\n".join(outcomes))
    print(f"wrote {dest}")


# ----------------------------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    workers = max(1, os.cpu_count() or 1)

    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--agents", nargs="+", default=["A1", "A2", "A3"], choices=["A1", "A2", "A3"])
    t.add_argument("--regimes", nargs="+", default=["windy_mars", "moon", "generalist"], choices=list(REGIMES))
    t.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    t.add_argument("--w", nargs="+", type=float, default=[1.0], help="A2 penalty weights")
    t.add_argument("--steps", type=int, default=2_000_000)
    t.add_argument("--cost_limit", type=float, default=COST_LIMIT, help="A3 damage limit d (0-36 scale)")
    t.add_argument("--workers", type=int, default=workers)

    e = sub.add_parser("evaluate")
    e.add_argument("--out", required=True)
    e.add_argument("--episodes", type=int, default=100)
    e.add_argument("--workers", type=int, default=workers)
    e.add_argument("--deterministic", action="store_true", help="evaluate the mean action instead of the stochastic policy")

    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True)
    s.add_argument("--deterministic", action="store_true")

    v = sub.add_parser("video")
    v.add_argument("--out", required=True)
    v.add_argument("--run", required=True, help="run name, e.g. A3_windy_mars_s0, or A0 for the heuristic")
    v.add_argument("--gravity", type=float, default=-3.71)
    v.add_argument("--wind", type=float, default=10.0)
    v.add_argument("--budget", type=float, default=1.0)
    v.add_argument("--episodes", type=int, default=3)
    v.add_argument("--first_seed", type=int, default=0)
    v.add_argument("--deterministic", action="store_true")

    args = p.parse_args()
    {"train": cmd_train, "evaluate": cmd_evaluate, "summarize": cmd_summarize, "video": cmd_video}[args.cmd](args)


if __name__ == "__main__":
    main()
