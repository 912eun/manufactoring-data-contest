"""월드 모델 v10: v9 + 유지 확률의 문맥 사전값. python -m world.v10 [train|select|all]

v9b 결과 (2026-10-07, 처음 보는 설비 보류 흐름): 흔들림 1.26, 급변 1.43, 순변화 1.10 (기준 안), 구분 점수 0.30 (미통과).
  구분 원인 (특징 중요도): 생성은 변화 0 비율이 낮고(예: 형체 시간 0.44 vs 0.76) 변화 자기상관이 더 음수(−0.44 vs −0.12)
  → 처음 보는 흐름에서 '같은 값 유지'를 너무 적게 하고 한 칸 움직였다 돌아오는 깜빡임을 만듦
설계 (결과 보기 전 고정): 유지 로짓 = logit(clip(문맥 변화 0 비율, 0.02, 0.98)) + 학습된 보정  (경험적 베이즈식 사전값)
  나머지(구조, 학습 6,000회·DaD 2,000회 이후, 선택 후보·점수·보류 흐름 표본, 설정값 유지 규칙)는 v9b와 같음
결과: outputs/world/v10/
"""
import sys

import torch

from . import v9
from .model import D, OUT as WOUT


class WorldV10(v9.WorldV9):
    def forward(self, x, h=None):
        (logit, mu, ls, stay, ev, mu_e, ls_e), h = super().forward(x, h)
        z0 = x[..., 3 * D + 2:4 * D + 2].clamp(0.02, 0.98)
        stay = stay + torch.log(z0 / (1 - z0))
        return (logit, mu, ls, stay, ev, mu_e, ls_e), h


v9.WorldV9 = WorldV10
v9.OUT = WOUT / "v10"
v9.HOLD_CONST = True

if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("train", "all"):
        v9.train()
    if step in ("select", "all"):
        v9.select()
