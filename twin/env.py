"""강화학습 환경 (gymnasium): 하루 공정 = 한 에피소드, 한 스텝 = 한 샷.

관측 (모두 정책이 실제로 볼 수 있는 값. 벤트 막힘 V·수분 M·불량 여부는 직접 못 봄 → 부분 관측)
  [급변 점수/10(최대 3), 최근 10샷 경보 수/10, 세션 내 위치/300(최대 1), 냉간 기동 초기 여부,
   마지막 청소 후 샷/1000(최대 2), 최근 200샷 안 확인된 B형(가스·벤트 미성형) 불량 수/5, 최근 20샷 안 확인 불량 여부,
   최근 50샷 검사 비율] (+ 추가 센서 3개: 벤트 가스 압력, 이슬점, 캐비티 압력)
행동 0 통과 / 1 현재 샷 검사 / 2 현재 + 직전 10샷 소급 검사 / 3 벤트 청소(+현재 검사) / 4 건조기 점검(+현재 검사)
보상 = −(검사 비용 + 청소·점검 비용 + 유출 비용). 유출은 샷이 소급 가능 범위(10샷)를 벗어날 때 확정.
비용·불량 규칙은 sim.Params와 같다 (run_day와 같은 하루 진행 규칙).
"""
import gymnasium as gym
import numpy as np

from .sim import RAND_TRAIN, Params, defect_probs, episode_start_prob, generate_day, sample_params, sensors

B = (0, 1)


class TwinEnv(gym.Env):
    def __init__(self, ranges=RAND_TRAIN, use_sensors=False, seed=None, base: Params | None = None):
        self.ranges, self.use_sensors, self.base = ranges, use_sensors, base or Params()
        self.rng = np.random.default_rng(seed)
        self.observation_space = gym.spaces.Box(-5, 5, (8 + 3 * use_sensors,), np.float32)
        self.action_space = gym.spaces.Discrete(5)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        p = sample_params(self.rng, self.ranges, self.base) if self.ranges else self.base
        self.d = d = (options or {}).get("day") or generate_day(self.rng, p)
        self.p, self.n, self.t = d.p, len(d.score), 0
        self.V, self.ep_left, self.moist = d.v0, 0, d.moist.copy()
        self.defect = np.zeros((self.n, 5), bool)
        self.inspected = np.zeros(self.n, bool)
        self.found_b, self.found_t, self.last_clean, self.last_dry = [], -10 ** 9, -10 ** 9, -10 ** 9
        self.stats = dict(inspected=0, cleans=0, dries=0, escaped=0, cost=0.0)
        self._draw()
        return self._obs(), {}

    def _draw(self):
        d, t = self.d, self.t
        if self.ep_left == 0 and d.u[t, 5] < episode_start_prob(self.p, self.V):
            self.ep_left = int(d.ep_len[t])
        self.defect[t] = d.u[t, :5] < defect_probs(d, t, self.V, self.moist[t], self.ep_left)

    def _obs(self):
        d, t = self.d, self.t
        lo = max(0, t - 10)
        o = [min(d.score[t] / 10, 3), (d.score[lo:t] > 6).sum() / 10, min(d.pos[t] / 300, 1), float(d.cold[t] and d.pos[t] < 60),
             min((t - self.last_clean) / 1000, 2), min(len([x for x in self.found_b if t - x < 200]) / 5, 1),
             float(t - self.found_t < 20), self.inspected[max(0, t - 50):t].mean() if t else 0.0]
        if self.use_sensors:
            o += list(sensors(d, t, self.V, self.moist[t], self.ep_left))
        return np.array(o, np.float32)

    def _inspect(self, i):
        if self.inspected[i]:
            return 0.0
        self.inspected[i] = True
        self.stats["inspected"] += 1
        if self.defect[i].any():
            self.found_t = self.t
            if self.defect[i, list(B)].any():
                self.found_b.append(self.t)
        return self.p.c_inspect

    def step(self, a):
        p, t, cost = self.p, self.t, 0.0
        if a in (1, 2, 3, 4):
            cost += self._inspect(t)
        if a == 2:
            for i in range(max(0, t - p.retro_buffer), t):
                cost += self._inspect(i)
        if a == 3:
            self.V, self.ep_left, self.found_b = 0.0, 0, []
            self.last_clean = t
            self.stats["cleans"] += 1
            cost += p.c_clean
        if a == 4:
            end = t + 1
            while end < self.n and self.moist[end]:
                end += 1
            self.moist[t + 1:end] = False
            self.stats["dries"] += 1
            cost += p.c_dry
        # 소급 범위를 벗어난 샷의 유출 확정
        j = t - p.retro_buffer
        if j >= 0 and self.defect[j].any() and not self.inspected[j]:
            cost += p.c_escape
            self.stats["escaped"] += 1
        self.V += p.vent_rate
        self.ep_left = max(self.ep_left - 1, 0)
        self.t += 1
        done = self.t >= self.n
        if done:
            for j in range(max(0, self.n - p.retro_buffer), self.n):
                if self.defect[j].any() and not self.inspected[j]:
                    cost += p.c_escape
                    self.stats["escaped"] += 1
        else:
            self._draw()
        self.stats["cost"] += cost
        info = {}
        if done:
            info = dict(self.stats, defects=int(self.defect.any(1).sum()), shots=self.n)
        return (self._obs() if not done else np.zeros(self.observation_space.shape, np.float32)), -cost / 10, done, False, info
