"""소년범 평균연령 선형회귀 + 자가진단 분류 규칙 검증 (numpy, pandas 필요)"""
import numpy as np, pandas as pd
from collections import Counter

df = pd.read_csv("data/juvenile_gambling_age.csv")
x, y = df["year"].to_numpy(float), df["mean_age"].to_numpy(float)

b, a = np.polyfit(x, y, 1)
pred = a + b * x
r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
rmse = np.sqrt(((y - pred) ** 2).mean())

# Leave-One-Out 교차검증
errs = []
for i in range(len(x)):
    m = np.arange(len(x)) != i
    bb, aa = np.polyfit(x[m], y[m], 1)
    errs.append(y[i] - (aa + bb * x[i]))
errs = np.array(errs)

print(f"모델식: y = {a:.2f} + ({b:.2f}) * 연도")
print(f"R2 = {r2:.3f}, 훈련 RMSE = {rmse:.3f}, LOOCV RMSE = {np.sqrt((errs**2).mean()):.3f}, MAE = {abs(errs).mean():.3f}")
for yr in (2024, 2025):
    print(f"{yr}년 예측 평균연령: {a + b * yr:.2f}세")

# 자가진단(CPGI 구간) 규칙 검증: 0~27점 전부
def classify(score):
    return "비문제" if score == 0 else "저위험" if score <= 2 else "중위험" if score <= 7 else "문제성"
expected = {0: "비문제", 1: "저위험", 2: "저위험", **{s: "중위험" for s in range(3, 8)}, **{s: "문제성" for s in range(8, 28)}}
ok = sum(classify(s) == expected[s] for s in range(28))
print(f"규칙 분류 검증: {ok}/28 일치", dict(Counter(classify(s) for s in range(28))))
