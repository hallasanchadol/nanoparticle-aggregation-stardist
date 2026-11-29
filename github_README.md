# nanoparticle-aggregation-stardist

전자현미경(TEM·SEM) 사진 속 나노입자를 **StarDist**로 하나씩 찾아, 응집(aggregation)을 숫자로 나타내기 위한 모델 가중치입니다.
공개 사전학습 모델 `2D_versatile_fluo`(세포핵 사진)를 **DOPAD** 나노입자 TEM 데이터셋으로 미세조정(fine-tuning)했습니다.

> 나노입자공학 Case Study (주제 3: AI 기반 콜로이드 응집 정량화) 결과물

## 이 모델로 할 수 있는 것
검출된 입자 윤곽(마스크) 하나로 세 가지 분석을 함께 할 수 있습니다.

1. **입자 크기 분포**: 입자마다 면적·지름
2. **응집 정도**: 입자 수 분산 σ_N²(R) (Qu et al., 2021 방식)
3. **클러스터 크기·모양**: S₁, S₂, 종횡비(AR), Solidity, 프랙탈 차원 D_f (Murthy et al., 2015 방식)

## 파일
| 파일 | 내용 |
|---|---|
| `config.json` | 모델 구조 (StarDist2D, 32방향, grid (2, 2), U-Net 깊이 3, 입력 1채널) |
| `thresholds.json` | 판정 임계값 (prob 0.478, NMS 0.3) |
| `weights_best.h5` | 학습된 가중치 (검증 손실이 가장 낮았던 epoch) |

## 학습 조건
- 시작 모델: `2D_versatile_fluo` (StarDist 공식 사전학습 모델)
- 데이터: DOPAD 416×416 조각, 학습 9,238장 / 검증 1,053장 (중복 제거, 배율별 번호 블록 분할)
- 정답: DOPAD 박스 라벨을 박스에 내접하는 타원 마스크로 변환
- 설정: 패치 96×96, 배치 8, 학습률 1e-4, 102 epoch, Google Colab Tesla T4에서 약 8분
- 환경: TensorFlow 2.21 (tf-keras), stardist 0.9.2, csbdeep 0.8.2

## 성능
DOPAD 검증 조각 1,053장, 가장자리 입자 포함, 박스 IoU ≥ 0.5, 입자 크기는 정답 없이 추정

| | 사전학습 그대로 | 미세조정 (이 모델) |
|---|---|---|
| mAP | 0.820 | **0.911** |
| F1 | 0.847 | **0.905** |

Murthy et al. (2015) 보충자료의 수작업 계수와 비교 (80 nm 은 나노큐브 SEM, 클러스터 42개):
입자 수 정확 일치 40/42 (95.2%), AR 평균 오차 3.2%, Solidity 평균 오차 4.6%

## 사용법
```bash
git clone https://github.com/hallasanchadol/nanoparticle-aggregation-stardist.git
pip install stardist
```

```python
import numpy as np
from csbdeep.utils import normalize
from stardist.models import StarDist2D

# 저장소 폴더 자체가 모델 폴더입니다 (config.json, thresholds.json, weights_best.h5)
model = StarDist2D(None, name="nanoparticle-aggregation-stardist", basedir=".")

img = ...  # 회색조 이미지 (uint8)
x = 255 - img                    # TEM처럼 입자가 어두우면 명암 반전 (SEM처럼 밝으면 생략)
x = normalize(x, 1, 99.8)        # 1–99.8 백분위 정규화
# 입자 지름이 약 24 px이 되도록 이미지 크기를 먼저 맞추세요 (학습 조건)
labels, details = model.predict_instances(x)   # 큰 이미지는 n_tiles=(4, 4)처럼 나눠서 예측
```

**주의: 입력 크기 맞추기.** 학습 때 입자 지름을 약 24 px로 맞췄기 때문에, 새 사진도 입자가 24 px 정도가 되도록 줄이거나 키워야 잘 동작합니다.

## 한계
- 학습 데이터 DOPAD는 **구형 나노입자(실리카, 산화철) TEM 사진**입니다. 원형이나 큐브처럼 볼록한 입자에 맞춰져 있습니다.
- 막대·판상·가지 모양 입자는 해당 모양의 데이터로 추가 학습이 필요합니다.

## 출처
- DOPAD 데이터셋: E. Z. Qu, A. M. Jimenez, S. K. Kumar, K. Zhang, *Macromolecules* 54, 3034 (2021). https://dopad.github.io
- StarDist: U. Schmidt, M. Weigert, C. Broaddus, G. Myers, *Cell Detection with Star-convex Polygons*, MICCAI (2018). https://github.com/stardist/stardist
- 클러스터 지표 및 검증 데이터: C. R. Murthy, B. Gao, A. R. Tao, G. Arya, *Nanoscale* 7, 9793 (2015).
