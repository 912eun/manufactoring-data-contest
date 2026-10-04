"""E4 강화학습 정책: python -m twin.rl [train|eval] [--sensors] [--steps=N] [--resume]

중간 저장: 25만 스텝마다 outputs/twin/rl_<tag>_ckpt/step_<N>.zip, latest.zip. 진행 로그는 rl_<tag>_progress.csv(5만 스텝마다).
끊기면 같은 명령에 --resume을 붙여 latest.zip에서 이어서 학습한다.

PPO (stable-baselines3), 학습 환경은 RAND_TRAIN 무작위화. 평가는 새 날들(RAND_TRAIN)과 범위 밖(RAND_TEST).
설정 (2026-10-04 고정): MlpPolicy 64×64, n_steps 2048 × 8 환경, total 3,000,000 스텝, gamma 0.995, seed 42.
결과: outputs/twin/rl_{base,sensors}.zip, e4_rl_eval.csv
"""
import sys
import time

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.config import OUT_DIR
from .env import TwinEnv
from .sim import RAND_TEST, RAND_TRAIN

OUT = OUT_DIR / "twin"
STEPS = 3_000_000


class ProgressLog(BaseCallback):
    """끝난 하루(에피소드)마다 결과를 모아 every 스텝마다 한 줄 출력 + CSV 저장, ckpt_every마다 체크포인트."""

    def __init__(self, tag: str, every=50_000, ckpt_every=250_000, start=0, rows=None):
        super().__init__()
        self.tag, self.every, self.ckpt_every, self.buf, self.rows = tag, every, ckpt_every, [], rows or []
        self.t0, self.start = time.time(), start
        self.next_log = (start // every + 1) * every
        self.next_ckpt = (start // ckpt_every + 1) * ckpt_every

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done and "cost" in info:
                self.buf.append(info)
        if self.num_timesteps >= self.next_log:
            self.next_log += self.every
            if self.buf:
                b = pd.DataFrame(self.buf)
                row = {"steps": self.num_timesteps, "min": round((time.time() - self.t0) / 60, 1),
                       "fps": int((self.num_timesteps - self.start) / (time.time() - self.t0)), "days": len(b),
                       "cost/day": b["cost"].mean(), "escaped/1000": 1000 * b["escaped"].sum() / b["shots"].sum(),
                       "inspect%": 100 * b["inspected"].sum() / b["shots"].sum(), "cleans/day": b["cleans"].mean(),
                       "dries/day": b["dries"].mean()}
                self.rows.append(row)
                pd.DataFrame(self.rows).to_csv(OUT / f"rl_{self.tag}_progress.csv", index=False)
                print(" | ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
                self.buf = []
        if self.num_timesteps >= self.next_ckpt:
            self.next_ckpt += self.ckpt_every
            ckpt_dir = OUT / f"rl_{self.tag}_ckpt"
            ckpt_dir.mkdir(exist_ok=True)
            self.model.save(ckpt_dir / f"step_{self.num_timesteps}")      # 단계별 보관 (복원·비교용)
            self.model.save(ckpt_dir / "latest")                           # --resume이 여기서 이어서 학습
            print(f"  체크포인트 저장: {ckpt_dir.name}/step_{self.num_timesteps}.zip", flush=True)
        return True


def train(sensors: bool, steps: int = STEPS, resume: bool = False) -> None:
    """steps = 목표 총 스텝. resume이면 rl_<tag>_ckpt/latest.zip과 진행 로그를 읽어 남은 스텝만 이어서 학습."""
    tag = "sensors" if sensors else "base"
    env = make_vec_env(lambda: TwinEnv(RAND_TRAIN, sensors), n_envs=8, seed=42, vec_env_cls=SubprocVecEnv)
    latest = OUT / f"rl_{tag}_ckpt" / "latest.zip"
    if resume and latest.exists():
        model = PPO.load(latest, env=env)
        prog = OUT / f"rl_{tag}_progress.csv"
        rows = pd.read_csv(prog).query("steps <= @model.num_timesteps").to_dict("records") if prog.exists() else []
        start = model.num_timesteps
        print(f"[{tag}] 체크포인트에서 이어서 학습: {start:,} → {steps:,} 스텝", flush=True)
    else:
        model = PPO("MlpPolicy", env, n_steps=2048, batch_size=1024, gamma=0.995, ent_coef=0.01, seed=42, verbose=0,
                    policy_kwargs=dict(net_arch=[64, 64]))
        rows, start = [], 0
        print(f"[{tag}] 학습 시작: {steps:,} 스텝, 기준 비용/일 — P3 07 파이프라인 약 508, P4(센서) 약 256, 규칙 최적 약 356 / 199", flush=True)
    if steps > start:
        model.learn(steps - start, callback=ProgressLog(tag, start=start, rows=rows), reset_num_timesteps=not resume)
    model.save(OUT / f"rl_{tag}")


def evaluate(sensors: bool, n_days=200) -> pd.DataFrame:
    model = PPO.load(OUT / f"rl_{'sensors' if sensors else 'base'}")
    rows = []
    for tag, ranges, seed in (("학습 범위 (새 날들)", RAND_TRAIN, 500), ("범위 밖 (더 빠른 막힘·잦은 이상)", RAND_TEST, 900)):
        env = TwinEnv(ranges, sensors, seed=seed)
        acts = np.zeros(5)
        for k in range(n_days):
            obs, _ = env.reset()
            done = False
            while not done:
                a, _ = model.predict(obs, deterministic=True)
                acts[int(a)] += 1
                obs, r, done, _, info = env.step(int(a))
            rows.append({"평가": tag, **info})
        print(f"  {tag} 행동 비율 (통과/검사/소급/청소/건조):", np.round(acts / acts.sum() * 100, 2))
    df = pd.DataFrame(rows)
    g = df.groupby("평가", sort=False)
    s = pd.DataFrame({"불량/1000샷": 1000 * g["defects"].sum() / g["shots"].sum(),
                      "유출/1000샷": 1000 * g["escaped"].sum() / g["shots"].sum(),
                      "검사율%": 100 * g["inspected"].sum() / g["shots"].sum(),
                      "검출률%": 100 * (1 - g["escaped"].sum() / g["defects"].sum()),
                      "청소/일": g["cleans"].mean(), "비용/일": g["cost"].mean(),
                      "비용 95%CI": g["cost"].apply(lambda c: f"{c.mean() - 1.96 * c.std() / np.sqrt(len(c)):.0f}~{c.mean() + 1.96 * c.std() / np.sqrt(len(c)):.0f}")})
    s.insert(0, "정책", f"RL PPO ({'센서' if sensors else '센서 없음'})")
    return s


if __name__ == "__main__":
    sensors = "--sensors" in sys.argv
    if "train" in sys.argv:
        steps = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--steps=")), STEPS))
        train(sensors, steps, resume="--resume" in sys.argv)
    else:
        out = evaluate(sensors)
        path = OUT / "e4_rl_eval.csv"
        prev = pd.read_csv(path, index_col=0) if path.exists() else None
        out = pd.concat([prev, out]) if prev is not None and not (prev["정책"] == out["정책"].iloc[0]).any() else out
        out.to_csv(path)
        pd.set_option("display.width", 250)
        print(out.round(1).to_string())
