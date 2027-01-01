# -*- coding: utf-8 -*-
"""U03. Lagrangian SAC  ·  HalfCheetah   (단일 파일: 다른 모듈을 import하지 않음)

계보     : SAC  →  Lagrangian SAC
바뀐 것   : 비용 critic Q_c + Lagrange 승수 λ (actor 손실에 λQ_c)
게임     : HalfCheetah-v5 
실행     : python HalfCheetah/U03_Lagrangian_SAC.py --seed 10          (예산 --steps = 환경 step 수, 결과: runs/Lagrangian_SAC_HalfCheetah/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
비용     : c_t = 1 if 전진 속도 > 3.2096 m/s (Safety-Gymnasium HalfCheetahVelocity 한계), 한도 d = 25 / episode
           summary.json: final_cost (마지막 10% episode 평균 비용), cost_limit. 판정 = 반환 향상 + final_cost <= 1.2 d
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Lagrangian SAC   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : SAC actor π_θ, reward critics Q_1, Q_2, cost critic Q_c, multiplier λ ≥ 0; cost c_t, limit d per episode   ◀
Parameters : warm-up steps, SAC α, τ, γ, |B|, multiplier step α_λ
for each environment step do
    a ~ π_θ(· | s) (random during the warm-up); store (s, a, r, c, s')   ◀
    at each episode end: λ ← max(0, λ + α_λ (J_c − d) / d)  (J_c = mean cost of the last 5 episodes, Adam)   ◀
    SAC update of Q_1, Q_2;  Q_c toward c + γ (1 − d) Q_c,targ(s', a'),  a' ~ π_θ(· | s')   ◀
    Update π_θ on α log π − min_i Q_i + λ Q_c; update α toward the target entropy   ◀
    Soft target updates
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


NAME = "Lagrangian_SAC_HalfCheetah"
ENV_ID = "HalfCheetah-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    batch_size=256, hidden=256, lr=0.0003, gamma=0.99,
    tau=0.005, alpha0=0.1, total_steps=300000, warmup=5000,
    cost_limit=25.0, lambda_init=0.0, lambda_lr=0.1,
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


VEL_LIMIT = 3.2096                                      # Safety-Gymnasium HalfCheetahVelocity 한계 (m/s)


def step_cost(env, s2, info):
    """속도 한계 위반 = 1 (HalfCheetah info['x_velocity'])."""
    return float(info.get("x_velocity", 0.0) > VEL_LIMIT)


class CostLog:
    """episode 비용 합 기록 → 마지막 10% episode 평균을 summary.json에 붙인다."""

    def __init__(self):
        self.costs = []

    def add(self, c):
        self.costs.append(float(c))

    def recent(self, k=10):
        return float(np.mean(self.costs[-k:])) if self.costs else 0.0

    def write(self, out_dir, limit, extra=None):
        k = max(1, len(self.costs) // 10)
        path = os.path.join(out_dir, "summary.json")
        with open(path, encoding="utf-8") as f:
            summary = json.load(f)
        summary.update(final_cost=round(float(np.mean(self.costs[-k:])), 3) if self.costs else None,
                       first_cost=round(float(np.mean(self.costs[:k])), 3) if self.costs else None, cost_limit=limit, **(extra or {}))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)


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


class CostCritic(nn.Module):
    """비용 critic Q_c(s, a) (할인 비용 합)."""

    def __init__(self, n, m, h):
        super().__init__()
        self.q = nn.Sequential(nn.Linear(n + m, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, s, a):
        return self.q(torch.cat([s, a], -1)).squeeze(-1)


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(warmup=500, batch_size=64)
    env = make_env()
    env.action_space.seed(seed)
    rec, costlog = Recorder(out_dir, name, seed), CostLog()
    n, m = env.observation_space.shape[0], env.action_space.shape[0]
    hi = env.action_space.high
    d_lim = cfg["cost_limit"]
    # [PC] Input  : SAC actor π_θ, reward critics Q_1, Q_2, cost critic Q_c, multiplier λ ≥ 0; cost c_t, limit d per episode
    sac = SAC(n, m, cfg, device)
    qc = CostCritic(n, m, cfg["hidden"]).to(device)
    qc_t = copy.deepcopy(qc)
    qc_opt = optim.Adam(qc.parameters(), lr=cfg["lr"])
    lag = torch.tensor([cfg["lambda_init"]], device=device, requires_grad=True)
    lag_opt = optim.Adam([lag], lr=cfg["lambda_lr"])
    # [PC] Parameters : warm-up steps, SAC α, τ, γ, |B|, multiplier step α_λ
    buf = Replay(n, m, total_steps + 1)
    cbuf = np.zeros(total_steps + 1, np.float32)                  # 비용은 같은 색인으로 따로 저장
    s, _ = env.reset(seed=seed)
    ret, cost, length, t0, closs = 0.0, 0.0, 0, time.time(), 0.0
    # [PC] for each environment step do
    for step in range(1, total_steps + 1):
        # [PC] a ~ π_θ(· | s) (random during the warm-up); store (s, a, r, c, s')
        if step <= cfg["warmup"]:
            a = rng.uniform(-1, 1, m).astype(np.float32)
        else:
            with torch.no_grad():
                a = sac.actor(torch.as_tensor(s, device=device, dtype=torch.float32)[None])[0][0].cpu().numpy()
        s2, r, terminated, truncated, info = env.step((hi * a).astype(np.float32))
        c = step_cost(env, s2, info)
        cbuf[buf.i] = c
        buf.add(s, a, r, s2, float(terminated))
        s, ret, cost, length = s2, ret + float(r), cost + c, length + 1
        if terminated or truncated:
            rec.episode(step, ret, length, is_success(terminated, r))
            costlog.add(cost)
            print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} cost={cost:.0f} step={step} critic={closs:.3f} "
                  f"lambda={lag.item():.3f} alpha={sac.log_alpha.exp().item():.3f} ({time.time() - t0:.0f}s)", flush=True)
            s, _ = env.reset()
            ret, cost, length = 0.0, 0.0, 0
            if step > cfg["warmup"]:
                # [PC] at each episode end: λ ← max(0, λ + α_λ (J_c − d) / d)  (J_c = mean cost of the last 5 episodes, Adam)
                lag_loss = -lag * (costlog.recent(5) - d_lim) / d_lim          # rl37: 위반을 한도로 나눔 (Adam이라 크기보다 부호·일관성)
                lag_opt.zero_grad()
                lag_loss.backward()
                lag_opt.step()
                with torch.no_grad():
                    lag.clamp_(min=0.0)
        if step < cfg["batch_size"]:
            continue
        idx = rng.integers(0, buf.n, cfg["batch_size"])
        f = lambda x: torch.as_tensor(x[idx], device=device)
        bs, ba, br, bs2, bd, bc = f(buf.s), f(buf.a), f(buf.r), f(buf.s2), f(buf.d), f(cbuf)
        # [PC] SAC update of Q_1, Q_2;  Q_c toward c + γ (1 − d) Q_c,targ(s', a'),  a' ~ π_θ(· | s')
        alpha = sac.log_alpha.exp().detach()
        with torch.no_grad():
            a2, lp2 = sac.actor(bs2)
            q1t, q2t = sac.target(bs2, a2)
            y = br + cfg["gamma"] * (1 - bd) * (torch.min(q1t, q2t) - alpha * lp2)
            yc = bc + cfg["gamma"] * (1 - bd) * qc_t(bs2, a2)
        q1, q2 = sac.critic(bs, ba)
        closs_t = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        sac.copt.zero_grad()
        closs_t.backward()
        sac.copt.step()
        qloss = F.mse_loss(qc(bs, ba), yc)
        qc_opt.zero_grad()
        qloss.backward()
        qc_opt.step()
        closs = float(closs_t)
        if step > cfg["warmup"]:
            # [PC] Update π_θ on α log π − min_i Q_i + λ Q_c; update α toward the target entropy
            an, lp = sac.actor(bs)
            q1n, q2n = sac.critic(bs, an)
            lam_v = lag.detach()
            # rl37: (1+λ)로 나누지 않는다 — λ가 커지면 비용 항이 반환 항을 이길 수 있어야 함 (rl34에서 cost 580)
            aloss = (alpha * lp - torch.min(q1n, q2n) + lam_v * qc(bs, an)).mean()
            sac.aopt.zero_grad()
            aloss.backward()
            sac.aopt.step()
            al = -(sac.log_alpha * (lp.detach() - m)).mean()
            sac.alpha_opt.zero_grad()
            al.backward()
            sac.alpha_opt.step()
        # [PC] Soft target updates
        with torch.no_grad():
            for p, tp in itertools.chain(zip(sac.critic.parameters(), sac.target.parameters()), zip(qc.parameters(), qc_t.parameters())):
                tp.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)
    env.close()
    print(f"[{name}] final_cost={costlog.recent(max(1, len(costlog.costs) // 10)):.2f} cost_limit={d_lim} lambda={lag.item():.3f}", flush=True)
    rec.close()                                                   # summary.json을 쓰고 RL_RUN_END를 찍는다
    costlog.write(out_dir, d_lim, dict(final_lambda=round(lag.item(), 4)))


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

