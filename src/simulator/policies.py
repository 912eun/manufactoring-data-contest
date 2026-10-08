"""검사 정책 정의와 실행 (보고서 4.5.1). 시험장(src.simulator.testbed)이 가상 하루마다 같은 하루·같은 난수로 정책만 바꿔 실행한다.

정책 (2026-10-07, 결과 보기 전 고정)
  P0  무작위 검사 — 비교 기준. 각 정책과 같은 검사량 (bench.wm_lab에서 그 정책의 검사량으로 맞춤)
  P1  모델 경고 샷 + 앞뒤 10샷
  P2  P1 + 생산지시 교체·냉간 기동 후 30샷
  P3  P2 + 습도 가중 무작위 1% (1% × 1.30^그날 습도 z)
  P4  P3 + 추가 센서 경보 검사 (벤트 가스 압력 > 1.1 또는 캐비티 압력 < −0.5)
"""
import numpy as np

from src.simulator import mechanism as T
from src.simulator.day import run_day

RH_RR = 1.30
TYPES = T.DEFECT_TYPES
TYPE_KO = {"gas": "가스", "short_vent": "벤트 미성형", "short_machine": "설비 급변 미성형", "startup": "초기(기동·교체)", "sporadic": "산발"}
POL = {
    "P1 경고+앞뒤10": dict(retro_n=10),
    "P2 P1+교체·기동후30": dict(retro_n=10, startup_n=30),
    "P3 P2+습도가중 무작위1%": dict(retro_n=10, startup_n=30, r_rand=0.01, rand_rh=RH_RR),
    "P4 P3+추가 센서": dict(retro_n=10, startup_n=30, r_rand=0.01, rand_rh=RH_RR, sensor_insp=(1.1, -0.5)),
}


def run_pol(d, score, thr, pol, seed):
    d.score = score
    return run_day(d, {"thr": thr, **pol}, np.random.default_rng(seed))
