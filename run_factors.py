"""보고서 4.1③: 공정값 밖 요인과 물리식 검토. python run_factors.py   (run_world.py 1·2단계 결과를 읽음)

1. 습도      : 다른 제품 694로트 Poisson 회귀, 습도 1SD당 로트 불량 RR       → outputs/factors/humidity_lot_risk.csv   (src/world/lot_risk.py)
2. 생산지시 교체: 교체 직후 50샷의 공정 급변 집중 (그 밖의 운영 요소 포함)     → outputs/factors/order_change_*.csv     (src/world/factors2.py)
3. 물리식 회귀 : 충전 시간–사출속도 등 물리 형태 회귀, 달 제외 외삽 R²          → outputs/factors/physics_monthout.csv  (src/simulator/physics.py)
"""
import numpy as np

from src.config import SEED


def main() -> None:
    from src.world import factors2, lot_risk
    from src.simulator import physics
    lot_risk.lot_risk(np.random.default_rng(SEED))
    factors2.main()
    physics.monthout()


if __name__ == "__main__":
    main()
