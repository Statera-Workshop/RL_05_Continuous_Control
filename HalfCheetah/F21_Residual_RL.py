# -*- coding: utf-8 -*-
"""F21. Residual RL  ·  HalfCheetah   (단일 파일: 다른 모듈을 import하지 않음)

계보     : TD3 / SAC  →  Residual RL
바뀐 것   : 기존 제어기 출력 + 학습한 잔차 정책 (처음에는 잔차 0, critic 먼저 학습)
게임     : HalfCheetah-v5 
실행     : python HalfCheetah/F21_Residual_RL.py --seed 10          (예산 --steps = 환경 step 수, 결과: runs/Residual_RL_HalfCheetah/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Residual RL   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : fixed base controller π_base (deliberately imperfect), residual SAC policy π_θ(δ | x) with the last layer   ◀
             at zero (mean δ = 0, small initial std), critics Q_1, Q_2 on (x, δ)
Parameters : warm-up (burn-in) steps, residual scale, SAC α, τ, γ, |B|
for each environment step do
    a ← clip(π_base(s) + scale · δ),  δ ~ π_θ(· | x)  (δ = 0 during the warm-up); store (x, δ, r, x')   ◀
    SAC update of the critics on (x, δ); actor and α updated only after the warm-up (critic burn-in)   ◀
end for
"""

import argparse
import copy
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


NAME = "Residual_RL_HalfCheetah"
ENV_ID = "HalfCheetah-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=200000, warmup=5000, residual_scale=1.0, batch_size=256,
    hidden=256, lr=0.0003, gamma=0.99, tau=0.005,
    alpha0=0.1,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
    """Pendulum·HalfCheetah: 종료 상태가 없어 성공 개념 없음 (판정은 반환 기준값으로만)."""
    return False


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = gym.spec(ENV_ID).reward_threshold
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


class Actor(nn.Module):
    """tanh Gaussian 정책. 마지막 층을 0으로 두면 처음 평균 행동 = 0."""

    def __init__(self, n, m, h, zero_last=False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2 * m))
        if zero_last:                                        # 잔차: 평균 0, 처음 표준편차 e^−2 ≈ 0.14 (기존 제어기를 망가뜨리지 않게)
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
            self.net[-1].bias.data[m:] = -2.0

    def forward(self, s, deterministic=False):
        mu, ls = self.net(s).chunk(2, -1)
        ls = ls.clamp(-5, 2)
        u = mu if deterministic else mu + torch.randn_like(mu) * ls.exp()
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / ls.exp()) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1) - torch.log(1 - a ** 2 + 1e-6).sum(-1)
        return a, logp


class Critic(nn.Module):
    def __init__(self, n, m, h):
        super().__init__()
        self.q1 = nn.Sequential(nn.Linear(n + m, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        self.q2 = nn.Sequential(nn.Linear(n + m, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, s, a):
        x = torch.cat([s, a], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class Replay:
    def __init__(self, n, m, cap):
        self.s, self.a = np.zeros((cap, n), np.float32), np.zeros((cap, m), np.float32)
        self.r, self.s2, self.d = np.zeros(cap, np.float32), np.zeros((cap, n), np.float32), np.zeros(cap, np.float32)
        self.cap, self.i, self.n = cap, 0, 0

    def add(self, s, a, r, s2, d):
        j = self.i
        self.s[j], self.a[j], self.r[j], self.s2[j], self.d[j] = s, a, r, s2, d
        self.i, self.n = (j + 1) % self.cap, min(self.n + 1, self.cap)

    def sample(self, k, rng, device):
        idx = rng.integers(0, self.n, k)
        f = lambda x: torch.as_tensor(x[idx], device=device)
        return f(self.s), f(self.a), f(self.r), f(self.s2), f(self.d)


class SAC:
    """SAC 갱신 한 번 (Haarnoja 2018, 자동 α: 목표 엔트로피 −m). extra_params는 actor·critic 손실로 같이 학습할 모듈."""

    def __init__(self, n, m, cfg, device, zero_last=False, extra_params=()):
        self.actor, self.critic = Actor(n, m, cfg["hidden"], zero_last).to(device), Critic(n, m, cfg["hidden"]).to(device)
        self.target = copy.deepcopy(self.critic)
        self.aopt = optim.Adam(self.actor.parameters(), lr=cfg["lr"])
        self.copt = optim.Adam(list(self.critic.parameters()) + list(extra_params), lr=cfg["lr"])
        self.log_alpha = torch.full((1,), float(np.log(cfg["alpha0"])), device=device, requires_grad=True)
        self.alpha_opt = optim.Adam([self.log_alpha], lr=cfg["lr"])
        self.m, self.cfg = m, cfg

    def update(self, s, a, r, s2, d, actor_too=True):
        cfg, alpha = self.cfg, self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, lp2 = self.actor(s2.detach())
            q1t, q2t = self.target(s2.detach(), a2)
            y = r + cfg["gamma"] * (1 - d) * (torch.min(q1t, q2t) - alpha * lp2)
        q1, q2 = self.critic(s, a)
        closs = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.copt.zero_grad()
        closs.backward()
        self.copt.step()
        if actor_too:
            an, lp = self.actor(s.detach())
            q1n, q2n = self.critic(s.detach(), an)
            aloss = (alpha * lp - torch.min(q1n, q2n)).mean()
            self.aopt.zero_grad()
            aloss.backward()
            self.aopt.step()
            al = -(self.log_alpha * (lp.detach() - self.m)).mean()
            self.alpha_opt.zero_grad()
            al.backward()
            self.alpha_opt.step()
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.target.parameters()):
                tp.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)
        return float(closs)


# ======================================================================
# 기존 제어기 (의사코드 Input: π_base) — 일부러 완벽하지 않은 것
# ======================================================================
GAIT_PERIOD = 12                                        # 오프라인 자료의 사인파 보행 (혼자서 반환 약 1,450)
GAIT_PHASE = np.array([4.96, 0.14, 3.87, 1.57, 5.69, 3.08], dtype=np.float32)
GAIT_AMP = np.array([0.84, 0.88, 1.00, 0.99, 0.94, 0.85], dtype=np.float32)


def base_action(s, t):
    return np.clip(GAIT_AMP * np.sin(2 * np.pi * t / GAIT_PERIOD + GAIT_PHASE), -1, 1).astype(np.float32)


def features(s, t):
    """잔차 정책이 보행 위상을 알도록 sin·cos(2πt/주기)를 붙인다."""
    ph = 2 * np.pi * t / GAIT_PERIOD
    return np.concatenate([np.asarray(s, np.float32), [np.sin(ph), np.cos(ph)]]).astype(np.float32)


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(warmup=500, batch_size=64)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    lo, hi = env.action_space.low, env.action_space.high
    m = env.action_space.shape[0]
    s, _ = env.reset(seed=seed)
    n = len(features(s, 0))
    # [PC] Input  : fixed base controller π_base (deliberately imperfect), residual SAC policy π_θ(δ | x) with the last layer
    sac = SAC(n, m, cfg, device, zero_last=True)
    # [PC] Parameters : warm-up (burn-in) steps, residual scale, SAC α, τ, γ, |B|
    buf = Replay(n, m, total_steps + 1)
    t, ret, length, t0, closs = 0, 0.0, 0, time.time(), 0.0
    x = features(s, t)
    # [PC] for each environment step do
    for step in range(1, total_steps + 1):
        # [PC] a ← clip(π_base(s) + scale · δ),  δ ~ π_θ(· | x)  (δ = 0 during the warm-up); store (x, δ, r, x')
        if step <= cfg["warmup"]:
            delta = np.zeros(m, np.float32)
        else:
            with torch.no_grad():
                delta = sac.actor(torch.as_tensor(x, device=device)[None])[0][0].cpu().numpy()
        a = np.clip(base_action(s, t) + hi * cfg["residual_scale"] * delta, lo, hi).astype(np.float32)
        s2, r, terminated, truncated, _ = env.step(a)
        t += 1
        x2 = features(s2, t)
        buf.add(x, delta, r, x2, float(terminated))
        s, x, ret, length = s2, x2, ret + float(r), length + 1
        if terminated or truncated:
            rec.episode(step, ret, length, is_success(terminated, r))
            print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} length={length} step={step} critic={closs:.3f} "
                  f"alpha={sac.log_alpha.exp().item():.3f} ({time.time() - t0:.0f}s)", flush=True)
            s, _ = env.reset()
            t, ret, length = 0, 0.0, 0
            x = features(s, t)
        if step < cfg["batch_size"]:
            continue
        # [PC] SAC update of the critics on (x, δ); actor and α updated only after the warm-up (critic burn-in)
        closs = sac.update(*buf.sample(cfg["batch_size"], rng, device), actor_too=step > cfg["warmup"])
    env.close()
    rec.close()


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)

