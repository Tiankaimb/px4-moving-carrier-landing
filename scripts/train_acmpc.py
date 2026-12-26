"""Train Actor-Critic MPC (AC-MPC) for visual landing, following paper2:
neural cost map -> differentiable MPC last layer -> PPO actor-critic + MPVE.

Outputs:
  models/acmpc_policy.pt     trained cost map + critic + config (deployed by run_mission --controller acmpc)
  models/acmpc_nominal.pt    nominal (initial) cost map for ablation
  models/acmpc_meta.json     eval results (nominal vs AC-MPC), config
  results/acmpc_training/{train.log,acmpc_log.csv,eval.json,training_curves.png}
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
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
sys.path.insert(0, str(PROJ))
from pv.acmpc import (
    ACMPCPolicy, CostMap, DiffMPC, ValueCritic, ACTOR_OBS_DIM, CRITIC_STATE_DIM, MPC_N, MPC_DT,
    build_actor_obs, critic_state_from_actor_obs, action_to_velocity_torch, velocity_to_action_torch,
    ACTION_SCALE_T, U_MIN_T, U_MAX_T,
)
from pv.drl_env import VisualServoEnv
from pv.drl_policy import ACTION_SCALE, DESCENT_RATE

OUT = PROJ / "results" / "acmpc_training"; OUT.mkdir(parents=True, exist_ok=True)
MODELS = PROJ / "models"; MODELS.mkdir(exist_ok=True)
torch.set_num_threads(4)


def prep_obs(env, obs19, vt_state):
    raw = np.array([obs19[8], obs19[9]], dtype=np.float32)
    lo = np.array([-0.25, 0.02], dtype=np.float32); hi = np.array([0.30, 0.48], dtype=np.float32)
    if vt_state is None:
        vt_state = np.clip(raw, lo, hi)
    else:
        vt_state = np.clip(0.80 * vt_state + 0.20 * raw, lo, hi)
    o19 = obs19.copy(); o19[8:10] = vt_state
    return build_actor_obs(o19, env.h_des, env.descending), vt_state


def critic_state_from_actor(o21_np):
    t = torch.as_tensor(o21_np, dtype=torch.float32).reshape(-1, ACTOR_OBS_DIM)
    return critic_state_from_actor_obs(t)


def eval_policy(pol, env_seed=1, seeds=range(8000, 8030), iters=30, deterministic=True):
    env = VisualServoEnv(seed=env_seed, randomize=True)
    errs = []; rets = []; succ = []; strict = []; steps = []; outs = []
    for k, sd in enumerate(seeds):
        obs = env.reset(seed=int(sd)); done = False; R = 0.0; vt = None; info = {}
        while not done:
            o21, vt = prep_obs(env, obs, vt)
            with torch.no_grad():
                o = torch.from_numpy(o21).unsqueeze(0)
                sol = pol(o, deterministic=deterministic, iters=iters)
                a = sol["a_raw"][0].numpy()
            a = np.clip(a, -1.0, 1.0).astype(np.float32)
            obs, r, done, info = env.step(a); R += r
        errs.append(float(info.get("final_err", 99.0))); rets.append(float(R))
        succ.append(bool(info.get("success", False))); strict.append(bool(info.get("strict_success", False)))
        steps.append(env.steps); outs.append(info.get("outcome", "?"))
    return {"n": len(errs), "success_lt_0_35": float(np.mean(succ)), "success_lt_0_22": float(np.mean(strict)),
            "final_err_mean": float(np.mean(errs)), "final_err_median": float(np.median(errs)),
            "final_err_max": float(np.max(errs)), "return_mean": float(np.mean(rets)),
            "steps_mean": float(np.mean(steps)), "timeouts": int(sum(o == "timeout" for o in outs)),
            "outcomes": {o: int(sum(x == o for x in outs)) for o in sorted(set(outs))}}


def predicted_rewards(x_pred, U, prev_a, h_des, desc, terminal_penalty=0.0):
    """Differentiable proxy of the environment dense+terminal reward on MPC predicted states.
    x_pred: (B,N+1,6); U: (B,N,3) physical m/s; prev_a: (B,3) normalized previous executed action."""
    B, N1, _ = x_pred.shape; N = N1 - 1
    a = U / ACTION_SCALE_T.to(U.device)               # normalized commands
    a_prev = torch.cat([prev_a.unsqueeze(1), a[:, :-1, :]], dim=1)
    e_cur = torch.linalg.norm(x_pred[:, :N, :2], dim=-1)
    h_cur = x_pred[:, :N, 2]
    k_idx = torch.arange(N, device=x_pred.device, dtype=x_pred.dtype)
    h_des_k = h_des.unsqueeze(1) - DESCENT_RATE * MPC_DT * desc.unsqueeze(1) * k_idx.unsqueeze(0)
    dense = (0.30 - 0.80 * torch.clamp(e_cur, max=1.5) - 0.60 * torch.clamp((h_cur - h_des_k).abs() / 0.5, max=1.0)
             - 0.04 * (a ** 2).sum(-1) - 0.08 * ((a - a_prev) ** 2).sum(-1))
    h_next = x_pred[:, 1:, 2]
    e_next = torch.linalg.norm(x_pred[:, 1:, :2], dim=-1)
    bonus = torch.where(e_next < 0.12, 16.0, torch.where(e_next < 0.22, 12.0, torch.where(e_next < 0.35, 7.0, torch.where(e_next < 0.55, 1.0, -6.0))))
    term = (h_next <= 2.06).float()
    r = dense + term * (bonus - terminal_penalty * e_next)
    # once terminal occurs, later predicted rewards are zero (episode ended) and done=1
    alive = torch.ones(B, device=x_pred.device, dtype=x_pred.dtype)
    rs = []; ds = []
    for k in range(N):
        r_k = r[:, k] * alive
        d_k = (1.0 - alive) + alive * term[:, k]
        rs.append(r_k); ds.append(d_k)
        alive = alive * (1.0 - term[:, k])
    return torch.stack(rs, dim=1), torch.stack(ds, dim=1)


def critic_state_from_pred(x_pred, k, vt_ref, h_des, desc):
    xt = x_pred[:, k, :]
    hd_k = h_des - DESCENT_RATE * MPC_DT * float(k) * desc
    return torch.stack([xt[:, 0] / 3.0, xt[:, 1] / 3.0, xt[:, 2] / 4.5, xt[:, 3] / 1.5, xt[:, 4] / 1.5, xt[:, 5] / 1.0,
                        vt_ref[:, 0] / 1.2, vt_ref[:, 1] / 1.2, hd_k / 4.5, desc], dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout-steps", type=int, default=1024)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--lr-actor", type=float, default=1e-4)
    ap.add_argument("--terminal-err-penalty", type=float, default=60.0)
    ap.add_argument("--lr-critic", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.001)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--mpve-coef", type=float, default=0.5)
    ap.add_argument("--mpve-horizon", type=int, default=4)
    ap.add_argument("--mpc-iters", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--std-init", type=float, default=0.22)
    ap.add_argument("--tag", type=str, default="acmpc")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); rng = np.random.default_rng(args.seed)
    t_start = time.time()
    H = args.mpve_horizon
    pol = ACMPCPolicy(init_log_std=math.log(args.std_init))
    critic = ValueCritic()
    opt_actor = torch.optim.Adam(list(pol.cost_map.parameters()) + [pol.log_std], lr=args.lr_actor)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=args.lr_critic)
    # save nominal ablation model before any updates
    torch.save({"policy_state_dict": pol.state_dict(), "critic_state_dict": critic.state_dict(),
                "actor_obs_dim": ACTOR_OBS_DIM, "critic_state_dim": CRITIC_STATE_DIM, "cost_hidden": 192, "critic_hidden": 256,
                "config": {"mpc_N": MPC_N, "mpc_dt": MPC_DT, "stage": "acmpc_nominal"}}, MODELS / "acmpc_nominal.pt")
    nom_eval = eval_policy(pol, seeds=range(8000, 8000 + args.eval_episodes), iters=args.mpc_iters)
    print("[nominal] " + json.dumps(nom_eval), flush=True)

    env = VisualServoEnv(seed=3, randomize=True)
    log_rows = []
    best = {"score": -1e9, "state": None, "critic": None, "iter": 0, "eval": None}
    # AC-MPC checkpoint selection: strict success + terminal hand-off precision primary,
    # raw return secondary (return is noisy and already includes tiered terminal bonus
    # that saturates below 0.12 m).  This selects a genuinely PPO-updated cost map that
    # improves precision over the nominal MPC initialisation when one exists.
    score0 = 20.0 * nom_eval["success_lt_0_22"] - 60.0 * nom_eval["final_err_mean"] + 0.10 * nom_eval["return_mean"]
    best.update(score=score0, state={k: v.detach().clone() for k, v in pol.state_dict().items()},
                critic={k: v.detach().clone() for k, v in critic.state_dict().items()}, iter=0, eval=nom_eval)
    log_rows.append({"iter": 0, "env_steps": 0, "eval_success": nom_eval["success_lt_0_35"], "eval_strict": nom_eval["success_lt_0_22"],
                     "eval_err": nom_eval["final_err_mean"], "eval_return": nom_eval["return_mean"],
                     "actor_loss": "", "critic_loss": "", "mpve_loss": "", "entropy": "", "std": "", "kl": "", "clipfrac": ""})

    ep_counter = 100
    obs = env.reset(seed=ep_counter); vt_state = None; prev_a = np.zeros(3, dtype=np.float32)
    total_steps = 0
    t_train = time.time()
    for it in range(1, args.iterations + 1):
        S = args.rollout_steps
        O = np.zeros((S, ACTOR_OBS_DIM), dtype=np.float32)
        A = np.zeros((S, 3), dtype=np.float32)
        LP = np.zeros(S, dtype=np.float32)
        V = np.zeros(S, dtype=np.float32)
        R = np.zeros(S, dtype=np.float32)
        D = np.zeros(S, dtype=np.float32)
        PX = np.zeros((S, MPC_N + 1, 6), dtype=np.float32)
        PU = np.zeros((S, MPC_N, 3), dtype=np.float32)
        PA = np.zeros((S, 3), dtype=np.float32)
        DS = np.zeros(S, dtype=np.float32)
        HD = np.zeros(S, dtype=np.float32)
        VT = np.zeros((S, 2), dtype=np.float32)
        for t in range(S):
            o21, vt_state = prep_obs(env, obs, vt_state)
            with torch.no_grad():
                o = torch.from_numpy(o21).unsqueeze(0)
                sol = pol(o, deterministic=False, iters=args.mpc_iters)
                val = critic(critic_state_from_actor_obs(o))[0]
            a_raw = sol["a_raw"][0].numpy().astype(np.float32)
            logp = float(sol["logp"][0].item())
            a_exec = np.clip(a_raw, -1.0, 1.0).astype(np.float32)
            O[t] = o21; A[t] = a_raw; LP[t] = logp; V[t] = float(val.item())
            PX[t] = sol["x_pred"][0].numpy(); PU[t] = sol["U"][0].numpy(); PA[t] = prev_a
            DS[t] = float(env.descending); HD[t] = float(env.h_des); VT[t] = vt_state
            next_obs, r, done, info = env.step(a_exec)
            # Reward shaping for precision: the original terminal bonus is tiered
            # (<0.12 m both 0.02 and 0.06 m get +16), so raw task reward gives PPO
            # little gradient to improve sub-0.12 m hand-off accuracy.  Add a
            # continuous terminal-error penalty to the *training* reward only.
            r_train = float(r) - (args.terminal_err_penalty * float(info.get("final_err", 0.0)) if done else 0.0)
            R[t] = float(r_train); D[t] = float(done)
            prev_a = a_exec; obs = next_obs
            if done:
                ep_counter += 1; obs = env.reset(seed=ep_counter); vt_state = None; prev_a = np.zeros(3, dtype=np.float32)
            total_steps += 1
        # bootstrap value of last state
        o21_last, _ = prep_obs(env, obs, vt_state) if not D[-1] else (None, None)
        if D[-1]:
            next_v = 0.0
        else:
            with torch.no_grad():
                next_v = float(critic(critic_state_from_actor_obs(torch.from_numpy(o21_last).unsqueeze(0)))[0].item())
        adv = np.zeros(S, dtype=np.float32); last_adv = 0.0; last_val = next_v
        for t in reversed(range(S)):
            nonterm = 1.0 - D[t]
            delta = R[t] + args.gamma * last_val * nonterm - V[t]
            last_adv = delta + args.gamma * args.lam * nonterm * last_adv
            adv[t] = last_adv; last_val = V[t]
        ret = adv + V
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        # tensors
        O_t = torch.from_numpy(O); A_t = torch.from_numpy(A); LP_old = torch.from_numpy(LP)
        ADV_t = torch.from_numpy(adv_n); RET_t = torch.from_numpy(ret)
        PX_t = torch.from_numpy(PX); PU_t = torch.from_numpy(PU); PA_t = torch.from_numpy(PA)
        DS_t = torch.from_numpy(DS); HD_t = torch.from_numpy(HD); VT_t = torch.from_numpy(VT)
        D_t = torch.from_numpy(D)
        # minibatch updates
        stats = {"actor_loss": [], "critic_loss": [], "mpve_loss": [], "entropy": [], "std": [], "kl": [], "clipfrac": []}
        for ep in range(args.epochs):
            perm = torch.randperm(S)
            for i in range(0, S, args.minibatch):
                idx = perm[i:i + args.minibatch]
                if len(idx) < 2:
                    continue
                o = O_t[idx]; a = A_t[idx]; old_lp = LP_old[idx]; advb = ADV_t[idx]; retb = RET_t[idx]
                sol = pol(o, deterministic=False, iters=args.mpc_iters, actions=a)
                mean = sol["a_mean"]; std = sol["std"]
                logp = (-0.5 * ((a - mean) / std) ** 2 - torch.log(std) - 0.5 * math.log(2 * math.pi)).sum(-1)
                ratio = torch.exp(logp - old_lp)
                surr1 = ratio * advb; surr2 = torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip) * advb
                actor_loss = -torch.min(surr1, surr2).mean()
                entropy = (0.5 * (1.0 + math.log(2 * math.pi)) + torch.log(std)).sum()
                # critic TD value loss
                s_act = critic_state_from_actor_obs(o)
                v_pred = critic(s_act)
                v_loss = F.mse_loss(v_pred, retb)
                # MPVE value expansion loss (paper2 eq. 9 / TD-k trick)
                px = PX_t[idx]; pu = PU_t[idx]; pa = PA_t[idx]; hd = HD_t[idx]; ds = DS_t[idx]; vt = VT_t[idx]
                r_pred, done_pred = predicted_rewards(px, pu, pa, hd, ds, args.terminal_err_penalty)
                s_list = torch.stack([critic_state_from_pred(px, k, vt, hd, ds) for k in range(H + 1)], dim=1)  # (B,H+1,10)
                v_preds = critic(s_list.reshape(-1, CRITIC_STATE_DIM)).reshape(len(idx), H + 1)
                T = [None] * (H + 1); T[H] = v_preds[:, H]
                for k in reversed(range(H)):
                    T[k] = r_pred[:, k] + args.gamma * (1.0 - done_pred[:, k]) * T[k + 1]
                T_t = torch.stack(T[:H], dim=1).detach()
                mpve_loss = ((v_preds[:, :H] - T_t) ** 2).mean()
                critic_loss = v_loss + args.mpve_coef * mpve_loss
                loss = actor_loss + args.vf_coef * critic_loss - args.ent_coef * entropy
                opt_actor.zero_grad(); opt_critic.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(pol.cost_map.parameters()) + [pol.log_std], 0.5)
                nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                opt_actor.step(); opt_critic.step()
                with torch.no_grad():
                    stats["actor_loss"].append(float(actor_loss.item())); stats["critic_loss"].append(float(critic_loss.item()))
                    stats["mpve_loss"].append(float(mpve_loss.item())); stats["entropy"].append(float(entropy.item()))
                    stats["std"].append(float(std.mean().item())); stats["kl"].append(float((old_lp - logp).mean().item()))
                    stats["clipfrac"].append(float(((ratio - 1.0).abs() > args.clip).float().mean().item()))
        if it % args.eval_every == 0 or it == args.iterations:
            ev = eval_policy(pol, seeds=range(8000, 8000 + args.eval_episodes), iters=args.mpc_iters)
            row = {"iter": it, "env_steps": total_steps, "eval_success": ev["success_lt_0_35"], "eval_strict": ev["success_lt_0_22"],
                   "eval_err": ev["final_err_mean"], "eval_return": ev["return_mean"],
                   "actor_loss": float(np.mean(stats["actor_loss"])), "critic_loss": float(np.mean(stats["critic_loss"])),
                   "mpve_loss": float(np.mean(stats["mpve_loss"])), "entropy": float(np.mean(stats["entropy"])),
                   "std": float(np.mean(stats["std"])), "kl": float(np.mean(stats["kl"])), "clipfrac": float(np.mean(stats["clipfrac"]))}
            log_rows.append(row)
            score = 20.0 * ev["success_lt_0_22"] - 60.0 * ev["final_err_mean"] + 0.10 * ev["return_mean"]
            (OUT / "checkpoints").mkdir(exist_ok=True)
            torch.save({"policy_state_dict": {k: v.detach().clone() for k, v in pol.state_dict().items()},
                        "critic_state_dict": {k: v.detach().clone() for k, v in critic.state_dict().items()},
                        "iter": it, "eval": ev}, OUT / "checkpoints" / f"actor_iter{it:02d}.pt")
            if score > best["score"]:
                best.update(score=score, state={k: v.detach().clone() for k, v in pol.state_dict().items()},
                            critic={k: v.detach().clone() for k, v in critic.state_dict().items()}, iter=it, eval=ev)
            print(f"  iter {it:02d}/{args.iterations} steps {total_steps:5d} eval succ={ev['success_lt_0_35']:.2f} strict={ev['success_lt_0_22']:.2f} err={ev['final_err_mean']:.4f} return={ev['return_mean']:.2f} | actor={row['actor_loss']:.4f} critic={row['critic_loss']:.3f} mpve={row['mpve_loss']:.3f} std={row['std']:.3f} kl={row['kl']:.4f} wall={time.time()-t_train:.0f}s", flush=True)
    # restore best SAC/PPO-updated state; if best is nominal, model still nominal (reported honestly)
    pol.load_state_dict(best["state"]); critic.load_state_dict(best["critic"])
    eval_iters = max(40, args.mpc_iters)
    final_eval = eval_policy(pol, seeds=range(9000, 9040), iters=eval_iters)
    nom_pol = ACMPCPolicy(); nom_critic = ValueCritic()
    ck = torch.load(MODELS / "acmpc_nominal.pt", map_location="cpu", weights_only=False)
    nom_pol.load_state_dict(ck["policy_state_dict"]); nom_pol.eval()
    nom_eval100 = eval_policy(nom_pol, seeds=range(9000, 9040), iters=eval_iters)
    meta = {"algorithm": "Actor-Critic MPC: neural cost map -> differentiable MPC (unrolled FISTA box-QP) -> PPO + MPVE",
            "paper": "Romero et al., IEEE T-RO 42, 2026, DOI 10.1109/TRO.2025.3644945",
            "actor_obs_dim": ACTOR_OBS_DIM, "critic_state_dim": CRITIC_STATE_DIM, "mpc_N": MPC_N, "mpc_dt": MPC_DT,
            "mpc_iters_eval": eval_iters, "mpc_iters_train": args.mpc_iters, "mpve_horizon": H,
            "cost_map_hidden": 192, "critic_hidden": 256,
            "hyperparams": vars(args), "best_iter": best["iter"], "best_is_nominal": bool(best["iter"] == 0),
            "eval_nominal_40": nom_eval100, "eval_acmpc_40": final_eval,
            "wall_seconds": time.time() - t_start, "env_steps": total_steps,
            "note": "feature-level visual observation; diagonal Q/R/P via sigmoid in [0.05,20]/[0.1,60]; linear p/r via tanh; box input constraints; PPO+MPVE implemented from scratch; nominal tracking-MPC cost initialisation."}
    torch.save({"policy_state_dict": pol.state_dict(), "critic_state_dict": critic.state_dict(),
                "actor_obs_dim": ACTOR_OBS_DIM, "critic_state_dim": CRITIC_STATE_DIM, "cost_hidden": 192, "critic_hidden": 256,
                "config": {"mpc_N": MPC_N, "mpc_dt": MPC_DT, "stage": "acmpc_ppo_mpve", "best_iter": best["iter"], "mpc_iters_eval": eval_iters},
                "meta": meta}, MODELS / "acmpc_policy.pt")
    (MODELS / "acmpc_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    (OUT / "eval.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    with open(OUT / "acmpc_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys())); w.writeheader()
        for r in log_rows: w.writerow(r)
    # curves
    its = [r["iter"] for r in log_rows]; ev_err = [r["eval_err"] for r in log_rows]; ev_ret = [r["eval_return"] for r in log_rows]
    ev_s = [r["eval_strict"] for r in log_rows]
    fig, axs = plt.subplots(2, 2, figsize=(11.6, 6.8))
    axs[0, 0].plot(its, ev_ret, "o-", color="#1f6feb"); axs[0, 0].set_title("(a) Eval return (30 held-out seeds)"); axs[0, 0].set_xlabel("PPO iteration")
    axs[0, 1].plot(its, ev_err, "o-", color="#e67e22"); axs[0, 1].set_title("(b) Mean final horizontal error at hand-off (m)"); axs[0, 1].set_xlabel("PPO iteration")
    axs[1, 0].plot(its, ev_s, "o-", color="#2e9d6f"); axs[1, 0].set_ylim(0, 1.02); axs[1, 0].set_title("(c) Strict success (<0.22 m)"); axs[1, 0].set_xlabel("PPO iteration")
    axs[1, 1].plot(its[1:], [r["mpve_loss"] for r in log_rows[1:]], "o-", color="#8e44ad", label="MPVE loss")
    axs[1, 1].plot(its[1:], [r["critic_loss"] for r in log_rows[1:]], "s--", color="#555", label="critic loss")
    axs[1, 1].set_title("(d) Critic TD + MPVE losses"); axs[1, 1].set_xlabel("PPO iteration"); axs[1, 1].legend(fontsize=8)
    for ax in axs.flat: ax.grid(alpha=.25)
    fig.suptitle("AC-MPC training (paper2): neural cost map + differentiable MPC, PPO actor-critic + MPVE", fontsize=11.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .95]); fig.savefig(OUT / "training_curves.png", dpi=170)
    print("[DONE] best_iter=%s best_is_nominal=%s nom_err=%.4f acmpc_err=%.4f nom_ret=%.2f acmpc_ret=%.2f wall=%.1fs" % (
        best["iter"], best["iter"] == 0, nom_eval100["final_err_mean"], final_eval["final_err_mean"], nom_eval100["return_mean"], final_eval["return_mean"], time.time() - t_start), flush=True)


if __name__ == "__main__":
    main()
