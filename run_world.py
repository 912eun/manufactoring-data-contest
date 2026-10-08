"""보고서 4.2: 정상 공정값 월드 모델. python run_world.py [--retrain]

1. 공정 흐름 통합   : 같은 공장 사출기 13대 + CN7·RG3 샷 흐름 → outputs/world/shots.parquet  (src/world/data.py)
2. 외부 요소 테이블 : 기상(습도)·시각·운영 요소 → outputs/world/factors.parquet               (src/world/factors.py)
3. 월드 모델 학습   : 초기 월드 모델(급변 임계용) + 월드 모델 v10 (GRU 혼합·RevIN·이산화 우도·유지/이동 상태)
                      → outputs/world/v10/ckpt/                                                  (src/world/model.py, v4~v10)
4. 체크포인트 선택  : 처음 보는 설비를 흐름 단위로 반분해 A 절반에서 선택, B 절반에서 판정 → outputs/world/v10/split_select.csv
5. 현실성 판정      : 처음 보는 설비의 흔들림·구분 점수·급변 건수 → outputs/world/jumps/compare_dev.csv  (src/world/jumps2.py)
학습(3·4)은 체크포인트가 이미 있으면 건너뜁니다(--retrain이면 다시 학습, 노트북 기준 수 시간). 난수 시드는 모듈 안에 고정.
"""
import argparse

from src.config import OUT_DIR


def main(retrain: bool = False) -> None:
    from src.world import data, factors
    if retrain or not (OUT_DIR / "world" / "shots.parquet").exists():
        data.main()
    if retrain or not (OUT_DIR / "world" / "factors.parquet").exists():
        factors.build()
    if retrain or not (OUT_DIR / "world" / "v10" / "ckpt" / "iter_2000.pt").exists():
        from src.world import model
        model.train()
        import src.world.v10 as v10                                   # v9 설정을 v10으로 바꾼 뒤 학습
        v10.v9.train()
        v10.split_select()
    import src.world.v10  # noqa: F401
    from src.world import jumps2
    jumps2.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="보고서 4.2 정상 공정값 월드 모델")
    ap.add_argument("--retrain", action="store_true", help="결과·체크포인트가 있어도 처음부터 다시 만들고 학습 (수 시간)")
    main(ap.parse_args().retrain)
