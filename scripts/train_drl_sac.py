"""Train the vision-to-control DRL policy (demo-seeded Soft Actor-Critic) in the
lightweight visual-servoing simulator, then evaluate BC-only vs SAC-tuned policies.

Outputs:
  models/drl_sac_actor.pt        actor used by run_mission.py --controller drl
  models/drl_bc_actor.pt         behaviour-cloning-only ablation actor
  models/drl_meta.json           observation/action contract + training info
  results/drl_training/sac_log.csv
  results/drl_training/eval.json
  results/drl_training/training_curves.png
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(PROJ))
from pv.drl_env import VisualServoEnv
from pv.drl_policy import (
    ACT_DIM, ACTION_SCALE, OBS_DIM, OBS_NAMES, action_to_velocity, actor_class, velocity_to_action,
)

OUT = PROJ / "results" / "drl_training"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = PROJ / "models"
MODELS.mkdir(exist_ok=True)
torch.set_num_threads(4)


class ReplayBuffer:
    def __init__(self, capacity, obs_dim=OBS_DIM, act_dim=ACT_DIM, seed=0):
        self.cap = int(capacity); self.ptr = 0; self.size = 0
        self.obs = np.zeros((self.cap, obs_dim), dtype=np.float32)
        self.act = np.zeros((self.cap, act_dim), dtype=np.float32)
        self.rew = np.zeros(self.cap, dtype=np.float32)
        self.nxt = np.zeros((self.cap, obs_dim), dtype=np.float32)
        self.done = np.zeros(self.cap, dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self._last = None

    def add(self, o, a, r, no, d):
        i = self.ptr
        self.obs[i] = o; self.act[i] = a; self.rew[i] = r; self.nxt[i] = no; self.done[i] = d
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch):
        idx = self.rng.integers(0, self.size, size=batch)
        return (torch.from_numpy(self.obs[idx]), torch.from_numpy(self.act[idx]),
                torch.from_numpy(self.rew[idx]).unsqueeze(1), torch.from_numpy(self.nxt[idx]),
                torch.from_numpy(self.done[idx]).unsqueeze(1))


class Critic(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=256):
        super().__init__()
        self.q1 = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.q2 = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, o, a):
        x = torch.cat([o, a], dim=-1)
        return self.q1(x), self.q2(x)


def evaluate(actor, env, n_episodes=50, seed0=5000, deterministic=True):
    errs = []; rets = []; succ = []; strict = []; steps = []; outs = []
    for k in range(n_episodes):
        obs = env.reset(seed=seed0 + k); done = False; R = 0.0; info = {}
        while not done:
            with torch.no_grad():
                a = actor.act(torch.from_numpy(obs).unsqueeze(0), deterministic=deterministic).squeeze(0).numpy()
            obs, r, done, info = env.step(a); R += r
        errs.append(info.get("final_err", 99.0)); rets.append(R); succ.append(bool(info.get("success", False)))
        strict.append(bool(info.get("strict_success", False))); steps.append(env.steps); outs.append(info.get("outcome", "?"))
    return {"n": n_episodes, "success_lt_0_35": float(np.mean(succ)), "success_lt_0_22": float(np.mean(strict)),
            "final_err_mean": float(np.mean(errs)), "final_err_median": float(np.median(errs)),
            "final_err_max": float(np.max(errs)), "return_mean": float(np.mean(rets)),
            "steps_mean": float(np.mean(steps)), "timeouts": int(sum(o == "timeout" for o in outs)),
            "outcomes": {o: int(sum(x == o for x in outs)) for o in sorted(set(outs))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-episodes", type=int, default=100)
    ap.add_argument("--demo-noise", type=float, default=0.06)
    ap.add_argument("--bc-epochs", type=int, default=24)
    ap.add_argument("--online-steps", type=int, default=30000)
    ap.add_argument("--update-after", type=int, default=800)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--actor-lr", type=float, default=1e-4)
    ap.add_argument("--bc-coef", type=float, default=6.0)
    ap.add_argument("--alpha-init", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--debug-dump", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t_start = time.time()
    env = VisualServoEnv(seed=1, randomize=True)
    eval_env = VisualServoEnv(seed=2, randomize=True)
    teacher_eval = None

    # ---------------------------------------------------------------- collect demos
    print("[1/4] collecting teacher demonstrations ...", flush=True)
    demo_obs = []; demo_act_clean = []
    buffer = ReplayBuffer(capacity=max(120000, args.demo_episodes * 400 + args.online_steps + 5000), seed=args.seed)
    demo_returns = []; demo_info = []
    for ep in range(args.demo_episodes):
        obs = env.reset(seed=10000 + ep); done = False; R = 0.0; info = {}
        while not done:
            a_clean = env.teacher_action(obs)
            # small exploration noise for broader state coverage; buffer stores executed action
            a_exec = np.clip(a_clean + rng.normal(0.0, args.demo_noise, size=ACT_DIM), -1.0, 1.0).astype(np.float32)
            obs_next, r, done, info = env.step(a_exec)
            buffer.add(obs, a_exec, r, obs_next, float(done))
            demo_obs.append(obs.copy()); demo_act_clean.append(a_clean.astype(np.float32))
            obs = obs_next; R += r
        demo_returns.append(R); demo_info.append(info)
    demo_obs = np.asarray(demo_obs, dtype=np.float32); demo_act_clean = np.asarray(demo_act_clean, dtype=np.float32)
    print("demos:", len(demo_obs), "steps; teacher mean final err %.3f, sim success %.3f, mean return %.1f, wall %.1fs" %
          (np.mean([i["final_err"] for i in demo_info]), np.mean([i["success"] for i in demo_info]), np.mean(demo_returns), time.time() - t_start), flush=True)

    # ---------------------------------------------------------------- BC pretrain actor
    print("[2/4] behaviour-cloning warm start ...", flush=True)
    Actor = actor_class()
    actor = Actor(obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=256)
    with torch.no_grad():
        actor.log_std.bias.fill_(-2.0); actor.log_std.weight.mul_(0.1)
    bc_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    obs_t = torch.from_numpy(demo_obs); act_t = torch.from_numpy(demo_act_clean)
    n = len(demo_obs); bs = 256
    bc_losses = []
    for epoch in range(args.bc_epochs):
        perm = torch.randperm(n); tot = 0.0; cnt = 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            mean, _ = actor(obs_t[idx]); pred = torch.tanh(mean)
            loss = F.mse_loss(pred, act_t[idx])
            bc_opt.zero_grad(); loss.backward(); bc_opt.step()
            tot += float(loss.item()) * len(idx); cnt += len(idx)
        bc_losses.append(tot / cnt)
        print(f"  BC epoch {epoch+1:02d}/{args.bc_epochs} mse={bc_losses[-1]:.5f}", flush=True)
    bc_eval = evaluate(actor, eval_env, n_episodes=60, seed0=6000)
    print("BC eval:", json.dumps(bc_eval), flush=True)
    # save BC-only ablation actor
    torch.save({"state_dict": actor.state_dict(), "obs_dim": OBS_DIM, "act_dim": ACT_DIM, "hidden": 256,
                "obs_names": OBS_NAMES, "action_scale": ACTION_SCALE.tolist(), "stage": "bc_only"}, MODELS / "drl_bc_actor.pt")

    # ---------------------------------------------------------------- SAC setup
    print("[3/4] SAC online fine-tuning ...", flush=True)
    critic = Critic(); critic_target = Critic(); critic_target.load_state_dict(critic.state_dict())
    for p in critic_target.parameters(): p.requires_grad_(False)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
    log_alpha = torch.tensor(math.log(args.alpha_init), dtype=torch.float32, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=args.lr)
    target_entropy = -float(ACT_DIM)
    alpha_min, alpha_max = 0.003, 0.25

    def sac_update(batch_size):
        o, a, r, no, d = buffer.sample(batch_size)
        with torch.no_grad():
            mean_n, logstd_n = actor(no)
            std_n = logstd_n.exp(); eps = torch.randn_like(mean_n)
            raw_n = mean_n + std_n * eps; a_n = torch.tanh(raw_n)
            logp_n = (-0.5 * ((raw_n - mean_n) / std_n).pow(2) - logstd_n - 0.5 * math.log(2 * math.pi)).sum(-1, keepdim=True)
            logp_n = logp_n - torch.log(1 - a_n.pow(2) + 1e-6).sum(-1, keepdim=True)
            q1n, q2n = critic_target(no, a_n); qn = torch.min(q1n, q2n) - log_alpha.exp() * logp_n
            target = r + args.gamma * (1.0 - d) * qn
        q1, q2 = critic(o, a)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        critic_opt.zero_grad(); critic_loss.backward(); critic_opt.step()
        # actor
        mean, logstd = actor(o); std = logstd.exp(); eps = torch.randn_like(mean)
        raw = mean + std * eps; a_new = torch.tanh(raw)
        logp = (-0.5 * ((raw - mean) / std).pow(2) - logstd - 0.5 * math.log(2 * math.pi)).sum(-1, keepdim=True)
        logp = logp - torch.log(1 - a_new.pow(2) + 1e-6).sum(-1, keepdim=True)
        q1a, q2a = critic(o, a_new); qa = torch.min(q1a, q2a)
        # demo/B C regulariser: anchor the Gaussian mean to the analytic visual-servo
        # teacher computed from the SAME observation; Q-value still drives residual
        # improvement.  This keeps SAC stable with limited CPU samples.
        en = o[:, 4] * 3.0; ee = o[:, 5] * 3.0
        vtn = o[:, 8]; vte = o[:, 9]; herr = o[:, 11]
        vn_t = torch.clamp(vtn + 1.1 * en, -1.0, 1.0)
        ve_t = torch.clamp(vte + 1.1 * ee, -1.0, 1.0)
        vd_t = torch.clamp(-1.2 * herr, -0.5, 0.5)
        a_teacher = torch.stack([vn_t / ACTION_SCALE[0], ve_t / ACTION_SCALE[1], vd_t / ACTION_SCALE[2]], dim=-1).clamp(-1.0, 1.0)
        bc_loss = F.mse_loss(torch.tanh(mean), a_teacher)
        actor_loss = (log_alpha.exp().detach() * logp - qa).mean() + args.bc_coef * bc_loss
        actor_opt.zero_grad(); actor_loss.backward(); actor_opt.step()
        # temperature
        alpha_loss = -(log_alpha * (logp + target_entropy).detach()).mean()
        alpha_opt.zero_grad(); alpha_loss.backward(); alpha_opt.step()
        with torch.no_grad():
            log_alpha.clamp_(math.log(alpha_min), math.log(alpha_max))
            for p, pt in zip(critic.parameters(), critic_target.parameters()):
                pt.data.mul_(1 - args.tau).add_(args.tau * p.data)
        return float(critic_loss.item()), float(actor_loss.item()), float(log_alpha.exp().item())

    log_rows = []
    # Deployed policy must be a genuinely SAC-updated actor; keep the best SAC
    # checkpoint (eval return + success score), using BC only as warm start/ablation.
    best = {"score": -1e9, "state": None, "step": 0, "eval": None}
    # evaluate step 0 (BC)
    log_rows.append({"step": 0, "eval_success": bc_eval["success_lt_0_35"], "eval_strict": bc_eval["success_lt_0_22"],
                     "eval_err": bc_eval["final_err_mean"], "eval_return": bc_eval["return_mean"],
                     "critic_loss": float("nan"), "actor_loss": float("nan"), "alpha": args.alpha_init,
                     "online_success": float("nan"), "online_err": float("nan")})

    env_train = VisualServoEnv(seed=3, randomize=True)
    obs = env_train.reset(seed=20000); ep_ret = 0.0; ep_rets = []
    online_success = 0; online_done = 0; online_errors = []
    t_sac = time.time()
    for step in range(1, args.online_steps + 1):
        with torch.no_grad():
            a = actor.act(torch.from_numpy(obs).unsqueeze(0), deterministic=False).squeeze(0).numpy()
        obs_next, r, done, info = env_train.step(a)
        buffer.add(obs, a.astype(np.float32), r, obs_next, float(done))
        ep_ret += r; obs = obs_next
        if done:
            ep_rets.append(ep_ret); online_done += 1
            if info.get("success", False): online_success += 1
            online_errors.append(info.get("final_err", 99.0))
            obs = env_train.reset(seed=20000 + online_done); ep_ret = 0.0
        cl = al = alv = float("nan")
        if step >= args.update_after:
            cl, al, alv = sac_update(args.batch)
        if step % args.eval_every == 0 or step == args.online_steps:
            if args.debug_dump:
                torch.save({"state_dict": actor.state_dict()}, OUT / f"debug_actor_step{step}.pt")
            ev = evaluate(actor, eval_env, n_episodes=40, seed0=6000)
            row = {"step": step, "eval_success": ev["success_lt_0_35"], "eval_strict": ev["success_lt_0_22"],
                   "eval_err": ev["final_err_mean"], "eval_return": ev["return_mean"],
                   "critic_loss": cl, "actor_loss": al, "alpha": alv,
                   "online_success": (online_success / max(1, online_done)), "online_err": float(np.mean(online_errors)) if online_errors else float("nan")}
            log_rows.append(row)
            score = ev["return_mean"] + 20.0 * ev["success_lt_0_22"] - 30.0 * ev["final_err_mean"]
            if step >= args.update_after and score > best["score"]:
                best.update(score=score, state={k: v.detach().clone() for k, v in actor.state_dict().items()}, step=step, eval=ev)
            print(f"  step {step:5d}/{args.online_steps} eval_succ={ev['success_lt_0_35']:.2f} strict={ev['success_lt_0_22']:.2f} err={ev['final_err_mean']:.3f} ret={ev['return_mean']:.1f} outcomes={ev.get('outcomes')} online_succ={row['online_success']:.2f} alpha={alv:.3f} wall={time.time()-t_sac:.0f}s", flush=True)

    # Save the final online actor, then restore the best SAC-updated checkpoint.
    torch.save({"state_dict": actor.state_dict(), "obs_dim": OBS_DIM, "act_dim": ACT_DIM, "hidden": 256,
                "stage": "sac_final"}, MODELS / "drl_sac_final_actor.pt")
    if best["state"] is None:
        best["state"] = {k: v.detach().clone() for k, v in actor.state_dict().items()}
        best["step"] = args.online_steps
    actor.load_state_dict(best["state"])
    final_eval = evaluate(actor, eval_env, n_episodes=100, seed0=7000)
    bc_eval100 = evaluate(Actor(obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=256), eval_env, n_episodes=1, seed0=9999) if False else None
    # detailed BC-only 100-seed eval using saved actor
    bc_actor = Actor(obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=256)
    bc_actor.load_state_dict(torch.load(MODELS / "drl_bc_actor.pt", map_location="cpu", weights_only=False)["state_dict"])
    bc_eval100 = evaluate(bc_actor, eval_env, n_episodes=100, seed0=7000)
    # teacher reference on the same 100 seeds
    teacher_res = []
    for k in range(100):
        ob = eval_env.reset(seed=7000 + k); done = False; R = 0.0; inf = {}
        while not done:
            ob, r, done, inf = eval_env.step(eval_env.teacher_action(ob)); R += r
        teacher_res.append({"final_err": inf.get("final_err", 99.0), "success": inf.get("success", False),
                            "strict_success": inf.get("strict_success", False), "return": R})
    teacher_eval = {"n": 100, "success_lt_0_35": float(np.mean([x["success"] for x in teacher_res])),
                    "success_lt_0_22": float(np.mean([x["strict_success"] for x in teacher_res])),
                    "final_err_mean": float(np.mean([x["final_err"] for x in teacher_res])),
                    "final_err_median": float(np.median([x["final_err"] for x in teacher_res])),
                    "final_err_max": float(np.max([x["final_err"] for x in teacher_res])),
                    "return_mean": float(np.mean([x["return"] for x in teacher_res]))}

    # save best actor + metadata
    torch.save({"state_dict": actor.state_dict(), "obs_dim": OBS_DIM, "act_dim": ACT_DIM, "hidden": 256,
                "obs_names": OBS_NAMES, "action_scale": ACTION_SCALE.tolist(),
                "stage": "sac_finetuned", "best_step": best["step"], "bc_eval": bc_eval,
                "final_eval": final_eval}, MODELS / "drl_sac_actor.pt")
    meta = {"obs_dim": OBS_DIM, "act_dim": ACT_DIM, "obs_names": OBS_NAMES, "action_scale": ACTION_SCALE.tolist(),
            "algorithm": "demo-seeded SAC (Gaussian actor, twin critics, auto temperature) + BC warm start",
            "demo_episodes": args.demo_episodes, "demo_noise": args.demo_noise, "bc_epochs": args.bc_epochs,
            "bc_final_mse": bc_losses[-1], "online_steps": args.online_steps, "update_after": args.update_after,
            "best_step": best["step"], "eval_env": "randomised held-out seeds 7000..7099",
            "eval_bc_only": bc_eval100, "eval_sac_finetuned": final_eval, "eval_teacher": teacher_eval,
            "wall_seconds": time.time() - t_start, "seed": args.seed,
            "note": "feature-based visual DRL (bbox geometry + visual offset/velocity estimate + telemetry); not raw-pixel end-to-end"}
    (MODELS / "drl_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    with open(OUT / "sac_log.csv", "w", newline="") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys())); w.writeheader()
        for r in log_rows: w.writerow({k: ("" if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()})
    (OUT / "eval.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    # training curves
    steps = [r["step"] for r in log_rows]; ev_succ = [r["eval_success"] for r in log_rows]; ev_strict = [r["eval_strict"] for r in log_rows]
    ev_err = [r["eval_err"] for r in log_rows]; ev_ret = [r["eval_return"] for r in log_rows]
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.2))
    axs[0, 0].plot(steps, ev_succ, "o-", color="#1f6feb", label="eval success (<0.35 m)"); axs[0, 0].plot(steps, ev_strict, "s--", color="#2e9d6f", label="eval strict (<0.22 m)")
    axs[0, 0].axhline(teacher_eval["success_lt_0_22"], color="gray", ls=":", label="teacher strict"); axs[0, 0].set_ylim(0.5, 1.02); axs[0, 0].set_title("(a) Simulated visual-servo success (40 held-out seeds)"); axs[0, 0].set_xlabel("online SAC steps"); axs[0, 0].legend(fontsize=8); axs[0, 0].grid(alpha=.25)
    axs[0, 1].plot(steps, ev_err, "o-", color="#e67e22"); axs[0, 1].axhline(teacher_eval["final_err_mean"], color="gray", ls=":"); axs[0, 1].set_title("(b) Mean final horizontal error at 2.0 m hand-off (m)"); axs[0, 1].set_xlabel("online SAC steps"); axs[0, 1].grid(alpha=.25)
    axs[1, 0].plot(steps, ev_ret, "o-", color="#8e44ad"); axs[1, 0].axhline(teacher_eval["return_mean"], color="gray", ls=":"); axs[1, 0].set_title("(c) Mean episode return"); axs[1, 0].set_xlabel("online SAC steps"); axs[1, 0].grid(alpha=.25)
    online_steps = [r["step"] for r in log_rows if "online_success" in r and r["online_success"] != ""]
    online_succ = [r["online_success"] for r in log_rows if "online_success" in r and r["online_success"] != ""]
    axs[1, 1].plot(online_steps, online_succ, "o-", color="#e74c3c"); axs[1, 1].set_ylim(0, 1.02); axs[1, 1].set_title("(d) Online rollout success rate during exploration"); axs[1, 1].set_xlabel("online SAC steps"); axs[1, 1].grid(alpha=.25)
    fig.suptitle("DRL (demo-seeded SAC) training in the lightweight visual-servoing simulator", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(OUT / "training_curves.png", dpi=170)
    print("[4/4] DONE", json.dumps({"bc": bc_eval100, "sac": final_eval, "teacher": teacher_eval, "best_step": best["step"], "wall_s": round(time.time() - t_start, 1)}, ensure_ascii=False)[:900], flush=True)


if __name__ == "__main__":
    main()
