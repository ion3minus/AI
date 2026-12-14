"""
붓꽃(iris) 50개 데이터를 퍼셉트론 및 로지스틱(시그모이드) 회귀로 학습·시뮬레이션하는 예제.

50개 실제 UCI Iris 샘플(Setosa 25개, Versicolor 25개)을 사용한다.
표준 라이브러리만 사용하므로 별도 패키지 설치 없이 바로 실행된다.

    python iris_perceptron_50.py
"""

from __future__ import annotations

import math
import random

# ---------------------------------------------------------------------------
# 1. 데이터  (품종, 꽃받침길이 SL, 꽃받침너비 SW, 꽃잎길이 PL, 꽃잎너비 PW)
#    정답 t 는 setosa = -1, versicolor = +1 (로지스틱 학습 시 0 / 1 변환)
#    총 50개: Setosa 25개 + Versicolor 25개 (UCI Iris 원본 데이터)
# ---------------------------------------------------------------------------

FEATURE_NAMES = ["꽃받침 길이 SL", "꽃받침 너비 SW", "꽃잎 길이 PL", "꽃잎 너비 PW"]

RAW_DATA = [
    ("setosa",       5.1,  3.5,  1.4,  0.2),  # --- Setosa (25개) ---
    ("setosa",       4.9,  3.0,  1.4,  0.2),
    ("setosa",       4.7,  3.2,  1.3,  0.2),
    ("setosa",       5.0,  3.6,  1.4,  0.2),
    ("setosa",       5.4,  3.9,  1.7,  0.4),
    ("setosa",       4.6,  3.1,  1.5,  0.2),
    ("setosa",       4.6,  3.4,  1.4,  0.3),
    ("setosa",       5.0,  3.4,  1.5,  0.2),
    ("setosa",       4.4,  2.9,  1.4,  0.2),
    ("setosa",       4.9,  3.1,  1.5,  0.1),
    ("setosa",       5.4,  3.7,  1.5,  0.2),
    ("setosa",       4.8,  3.4,  1.6,  0.2),
    ("setosa",       4.8,  3.0,  1.4,  0.1),
    ("setosa",       4.3,  3.0,  1.1,  0.1),
    ("setosa",       5.8,  4.0,  1.2,  0.2),
    ("setosa",       5.7,  4.4,  1.5,  0.4),
    ("setosa",       5.4,  3.9,  1.3,  0.4),
    ("setosa",       5.1,  3.5,  1.4,  0.3),
    ("setosa",       5.7,  3.8,  1.7,  0.3),
    ("setosa",       5.1,  3.8,  1.5,  0.3),
    ("setosa",       5.4,  3.4,  1.7,  0.2),
    ("setosa",       5.1,  3.7,  1.5,  0.4),
    ("setosa",       4.6,  3.6,  1.0,  0.2),
    ("setosa",       5.1,  3.3,  1.7,  0.5),
    ("setosa",       4.8,  3.4,  1.9,  0.2),
    ("versicolor",   7.0,  3.2,  4.7,  1.4),  # --- Versicolor (25개) ---
    ("versicolor",   6.4,  3.2,  4.5,  1.5),
    ("versicolor",   6.9,  3.1,  4.9,  1.5),
    ("versicolor",   5.5,  2.3,  4.0,  1.3),
    ("versicolor",   6.5,  2.8,  4.6,  1.5),
    ("versicolor",   5.7,  2.8,  4.5,  1.3),
    ("versicolor",   6.3,  3.3,  4.7,  1.6),
    ("versicolor",   4.9,  2.4,  3.3,  1.0),
    ("versicolor",   6.6,  2.9,  4.6,  1.3),
    ("versicolor",   5.2,  2.7,  3.9,  1.4),
    ("versicolor",   5.0,  2.0,  3.5,  1.0),
    ("versicolor",   5.9,  3.0,  4.2,  1.5),
    ("versicolor",   6.0,  2.2,  4.0,  1.0),
    ("versicolor",   6.1,  2.9,  4.7,  1.4),
    ("versicolor",   5.6,  2.9,  3.6,  1.3),
    ("versicolor",   6.7,  3.1,  4.4,  1.4),
    ("versicolor",   5.6,  3.0,  4.5,  1.5),
    ("versicolor",   5.8,  2.7,  4.1,  1.0),
    ("versicolor",   6.2,  2.2,  4.5,  1.5),
    ("versicolor",   5.6,  2.5,  3.9,  1.1),
    ("versicolor",   5.9,  3.2,  4.8,  1.8),
    ("versicolor",   6.1,  2.8,  4.0,  1.3),
    ("versicolor",   6.3,  2.5,  4.9,  1.5),
    ("versicolor",   6.1,  2.8,  4.7,  1.2),
    ("versicolor",   6.4,  2.9,  4.3,  1.3),
]

LABEL_OF = {"setosa": -1, "versicolor": +1}

# 엑셀 '붓꽃 분류' / '붓꽃 시뮬레이션' 시트에서 도출한 가중치·편향
EXCEL_OPTIMAL_W = [-0.11, -0.57, 0.77, 0.42]   # 4특성 최대 마진 최적해 (S6)
EXCEL_OPTIMAL_B = -0.08
EXCEL_BASE_W = [0.0, 0.0, 1.0, 1.0]        # PL·PW 기반 기본 시나리오 (S1)
EXCEL_BASE_B = -4.0


def load_data(feature_idx=(0, 1, 2, 3)):
    """(X, t, 품종이름) 을 돌려준다. feature_idx 로 쓸 특징을 고를 수 있다."""
    X, t, names = [], [], []
    for row in RAW_DATA:
        species, values = row[0], row[1:]
        X.append([values[i] for i in feature_idx])
        t.append(LABEL_OF[species])
        names.append(species)
    return X, t, names


# ---------------------------------------------------------------------------
# 2. 퍼셉트론
# ---------------------------------------------------------------------------


class Perceptron:
    """s = w·x + b 를 계산하고 계단 함수로 -1 / +1 을 내놓는 퍼셉트론."""

    def __init__(
        self,
        n_features: int,
        lr: float = 0.01,
        seed: int | None = 0,
        w: list[float] | None = None,
        b: float | None = None,
    ):
        if w is not None:
            if len(w) != n_features:
                raise ValueError(f"가중치 길이({len(w)})가 특징 수({n_features})와 다릅니다.")
            self.w = list(w)
        else:
            rng = random.Random(seed)
            self.w = [rng.uniform(-0.5, 0.5) for _ in range(n_features)]
        self.b = 0.0 if b is None else float(b)
        self.lr = lr
        self.history: list[int] = []  # 에폭마다 틀린 개수

    # --- 앞 절반: 선형회귀와 같은 부분 -------------------------------------
    def net_input(self, x) -> float:
        """가중합 s = ω₁x₁ + ... + ωₙxₙ + b"""
        return sum(wi * xi for wi, xi in zip(self.w, x)) + self.b

    # --- 뒤 절반: 활성화 함수 ---------------------------------------------
    @staticmethod
    def step(s: float) -> int:
        """계단 함수. s >= 0 이면 +1, 아니면 -1"""
        return 1 if s >= 0 else -1

    def predict(self, x) -> int:
        return self.step(self.net_input(x))

    # --- 학습 --------------------------------------------------------------
    def fit(self, X, t, epochs: int = 100, verbose: bool = True):
        """퍼셉트론 학습 규칙으로 w, b 를 수정한다.

            틀렸을 때만:  w ← w + η(t - y)x ,  b ← b + η(t - y)
            맞혔으면 t - y = 0 이라 아무것도 바뀌지 않는다.
        """
        for epoch in range(1, epochs + 1):
            errors = 0
            for xi, ti in zip(X, t):
                yi = self.predict(xi)
                delta = self.lr * (ti - yi)
                if delta != 0.0:  # 틀린 경우에만 수정
                    self.w = [w + delta * x for w, x in zip(self.w, xi)]
                    self.b += delta
                    errors += 1
            self.history.append(errors)

            if verbose:
                print(
                    f"  에폭 {epoch:3d}  |  틀린 개수 {errors:2d}  |  "
                    f"w = [{', '.join(f'{v:+.3f}' for v in self.w)}]  b = {self.b:+.3f}"
                )

            if errors == 0:  # 멈춤 조건: 전부 맞히면 더 고칠 것이 없다
                if verbose:
                    print(f"  → {epoch} 에폭 만에 수렴")
                return self
        if verbose:
            print("  → 최대 에폭까지 수렴하지 못했다 (직선으로 나뉘지 않는 데이터일 수 있다)")
        return self

    def accuracy(self, X, t) -> float:
        hit = sum(1 for xi, ti in zip(X, t) if self.predict(xi) == ti)
        return hit / len(t)


# ---------------------------------------------------------------------------
# 3. 로지스틱(시그모이드) 퍼셉트론
# ---------------------------------------------------------------------------


class LogisticPerceptron:
    """시그모이드 활성화 함수와 배치 경사하강법으로 학습하는 로지스틱 분류기.

    - loss_mode="mse": logistic_and_ex_1.m 방식
        u_w += (y_est * (1 - y_est) * (y_est - y)) * x
    - loss_mode="ce" : logistic_and_ex_2.m 방식 (교차 엔트로피 기울기)
        u_w += (y_est - y) * x
    """

    def __init__(self, n_features: int, lr: float = 0.1, loss_mode: str = "ce"):
        if loss_mode not in ("mse", "ce"):
            raise ValueError("loss_mode 는 'mse' 또는 'ce' 여야 합니다.")
        self.w = [0.0] * n_features
        self.b = 0.0
        self.lr = lr
        self.loss_mode = loss_mode
        self.mse_history: list[float] = []

    def net_input(self, x) -> float:
        return sum(wi * xi for wi, xi in zip(self.w, x)) + self.b

    @staticmethod
    def sigmoid(s: float) -> float:
        s_clamped = max(-500.0, min(500.0, s))
        return 1.0 / (1.0 + math.exp(-s_clamped))

    def predict_proba(self, x) -> float:
        return self.sigmoid(self.net_input(x))

    def predict(self, x) -> int:
        """확률 >= 0.5 이면 +1 (versicolor), 아니면 -1 (setosa)"""
        return 1 if self.predict_proba(x) >= 0.5 else -1

    def fit(self, X, t, epochs: int = 1000, log_every: int = 200, verbose: bool = True):
        # 정답 라벨을 -1/+1 → 0.0/1.0 으로 변환
        y_bin = [1.0 if ti > 0 else 0.0 for ti in t]
        n = len(X)
        d = len(self.w)

        for epoch in range(1, epochs + 1):
            u_w = [0.0] * d
            u_b = 0.0
            sq_err_sum = 0.0

            for xi, yi in zip(X, y_bin):
                y_est = self.predict_proba(xi)
                err = y_est - yi
                sq_err_sum += err * err

                if self.loss_mode == "mse":
                    # logistic_and_ex_1.m: 시그모이드 미분 y_est*(1-y_est) 포함
                    grad = y_est * (1.0 - y_est) * err
                else:
                    # logistic_and_ex_2.m: 교차 엔트로피 미분으로 (y_est - y)만 남음
                    grad = err

                for j in range(d):
                    u_w[j] += grad * xi[j]
                u_b += grad

            for j in range(d):
                self.w[j] -= self.lr * (u_w[j] / n)
            self.b -= self.lr * (u_b / n)

            mse = sq_err_sum / n
            self.mse_history.append(mse)

            if verbose and (epoch == 1 or epoch % log_every == 0 or epoch == epochs):
                acc = self.accuracy(X, t) * 100
                print(
                    f"  에폭 {epoch:4d}  |  MSE {mse:.6f}  |  정확도 {acc:5.1f}%  |  "
                    f"w = [{', '.join(f'{v:+.3f}' for v in self.w)}]  b = {self.b:+.3f}"
                )
        return self

    def accuracy(self, X, t) -> float:
        hit = sum(1 for xi, ti in zip(X, t) if self.predict(xi) == ti)
        return hit / len(t)


# ---------------------------------------------------------------------------
# 4. 출력 도우미
# ---------------------------------------------------------------------------


def print_table(model: Perceptron, X, t, names, feature_idx, max_rows: int | None = None):
    head = ["No", "품종"] + [FEATURE_NAMES[i].split()[-1] for i in feature_idx]
    head += ["s", "y(예측)", "정답", "일치"]
    widths = [4, 12] + [6] * len(feature_idx) + [8, 8, 6, 5]

    print("  " + "".join(h.ljust(w) for h, w in zip(head, widths)))
    print("  " + "-" * sum(widths))

    total = len(X)
    indices = list(range(total))
    if max_rows is not None and total > max_rows:
        half = max_rows // 2
        indices = list(range(half)) + [-1] + list(range(total - half, total))

    for idx in indices:
        if idx == -1:
            print(f"  ... (중간 {total - max_rows}개 샘플 생략 — 전체 {total}개 평가 완료) ...")
            continue
        xi, ti, name = X[idx], t[idx], names[idx]
        s = model.net_input(xi)
        y = model.step(s)
        cells = [f"{idx + 1:02d}", name] + [f"{v:.1f}" for v in xi]
        cells += [f"{s:+.3f}", f"{y:+d}", f"{ti:+d}", "O" if y == ti else "X"]
        print("  " + "".join(c.ljust(w) for c, w in zip(cells, widths)))


def print_equation(model, feature_idx):
    terms = " + ".join(
        f"({model.w[k]:+.3f})·{FEATURE_NAMES[i].split()[-1]}"
        for k, i in enumerate(feature_idx)
    )
    print(f"  s(x) = {terms} + ({model.b:+.3f})")
    print("  s(x) >= 0 이면 versicolor (+1), s(x) < 0 이면 setosa (-1)")


# ---------------------------------------------------------------------------
# 5. 실행 함수
# ---------------------------------------------------------------------------


def run(feature_idx, title, lr=0.01, epochs=100, seed=0, show_all_rows=False):
    print("=" * 82)
    print(title)
    print("=" * 82)

    X, t, names = load_data(feature_idx)
    model = Perceptron(n_features=len(feature_idx), lr=lr, seed=seed)

    print(f"\n[학습]  샘플 수 = {len(t)}개,  학습률 η = {lr},  최대 에폭 = {epochs}")
    model.fit(X, t, epochs=epochs)

    print("\n[학습된 결정식]")
    print_equation(model, feature_idx)

    print("\n[각 샘플의 결과]")
    print_table(model, X, t, names, feature_idx, max_rows=None if show_all_rows else 10)

    hits = sum(1 for xi, ti in zip(X, t) if model.predict(xi) == ti)
    print(f"\n[정확도]  {model.accuracy(X, t) * 100:.1f}%  ({hits} / {len(t)})")
    print()
    return model


def verify_excel_weights():
    print("=" * 82)
    print("엑셀 시뮬레이션 가중치 검증 — 붓꽃 50개 (특징 4개: SL, SW, PL, PW)")
    print("=" * 82)

    X, t, names = load_data((0, 1, 2, 3))

    # (A) 엑셀 S6: 최대 마진 최적해
    excel_model = Perceptron(n_features=4, w=EXCEL_OPTIMAL_W, b=EXCEL_OPTIMAL_B)
    hits_opt = sum(1 for xi, ti in zip(X, t) if excel_model.predict(xi) == ti)
    s_set = [excel_model.net_input(x) for x, ti in zip(X, t) if ti == -1]
    s_ver = [excel_model.net_input(x) for x, ti in zip(X, t) if ti == +1]

    print("\n[시나리오 S6 — 엑셀 '붓꽃 분류' 시트 적용 최적 가중치]")
    print_equation(excel_model, (0, 1, 2, 3))
    print(f"  Setosa s 범위    : [{min(s_set):+.3f}, {max(s_set):+.3f}]")
    print(f"  Versicolor s 범위: [{min(s_ver):+.3f}, {max(s_ver):+.3f}]")
    print(f"  [정확도] {excel_model.accuracy(X, t) * 100:.1f}%  ({hits_opt} / {len(t)})")

    # (B) 엑셀 S1: PL·PW만 사용하는 기본 가중치
    base_model = Perceptron(n_features=4, w=EXCEL_BASE_W, b=EXCEL_BASE_B)
    hits_base = sum(1 for xi, ti in zip(X, t) if base_model.predict(xi) == ti)
    print("\n[시나리오 S1 — 기존 기본값 w=[0, 0, 1, 1], b=-4.0 검증]")
    print(f"  [정확도] {base_model.accuracy(X, t) * 100:.1f}%  ({hits_base} / {len(t)})")
    print()
    return excel_model


def run_logistic_comparison(lr=0.1, epochs=1000):
    print("=" * 82)
    print("로지스틱(시그모이드) 경사하강법 비교 — logistic_and_ex_1.m vs ex_2.m 방식")
    print("=" * 82)

    X, t, _ = load_data((0, 1, 2, 3))

    print(f"\n[방식 1: MSE 기울기 (logistic_and_ex_1.m)]  α = {lr},  에폭 = {epochs}")
    model_mse = LogisticPerceptron(n_features=4, lr=lr, loss_mode="mse")
    model_mse.fit(X, t, epochs=epochs, log_every=250)

    print(f"\n[방식 2: 교차엔트로피 기울기 (logistic_and_ex_2.m)]  α = {lr},  에폭 = {epochs}")
    model_ce = LogisticPerceptron(n_features=4, lr=lr, loss_mode="ce")
    model_ce.fit(X, t, epochs=epochs, log_every=250)

    print("\n[두 방식 최종 비교 (50개 샘플)]")
    print(
        f"  MSE 기울기 방식 : 최종 MSE = {model_mse.mse_history[-1]:.6f},  "
        f"정확도 = {model_mse.accuracy(X, t) * 100:.1f}% ({int(model_mse.accuracy(X, t) * len(t))}/{len(t)})"
    )
    print(
        f"  CE  기울기 방식 : 최종 MSE = {model_ce.mse_history[-1]:.6f},  "
        f"정확도 = {model_ce.accuracy(X, t) * 100:.1f}% ({int(model_ce.accuracy(X, t) * len(t))}/{len(t)})"
    )
    print()
    return model_ce


def main():
    # (1) 특징 4개를 모두 사용 (전체 50개 샘플 표 출력)
    model = run(
        feature_idx=(0, 1, 2, 3),
        title="붓꽃 50개 퍼셉트론 — 특징 4개 (SL, SW, PL, PW)",
        lr=0.01,
        epochs=100,
        show_all_rows=True,
    )

    # (2) 꽃잎 정보 2개만 사용해도 완벽히 나뉜다
    run(
        feature_idx=(2, 3),
        title="붓꽃 50개 퍼셉트론 — 꽃잎 정보 2개만 (PL, PW)",
        lr=0.01,
        epochs=100,
        show_all_rows=False,
    )

    # (3) 꽃받침 정보 2개만 사용 (SL, SW)
    run(
        feature_idx=(0, 1),
        title="붓꽃 50개 퍼셉트론 — 꽃받침 정보 2개만 (SL, SW)",
        lr=0.01,
        epochs=100,
        show_all_rows=False,
    )

    # (4) 엑셀 시뮬레이션에서 찾은 최적 가중치·편향 적용 검증
    excel_model = verify_excel_weights()

    # (5) 참고 MATLAB 코드 기반 로지스틱(시그모이드) 경사하강법 비교
    logistic_model = run_logistic_comparison(lr=0.1, epochs=1000)

    # (6) 학습이 끝난 모델들로 새 꽃 판정하기
    print("=" * 82)
    print("새로운 꽃 판정하기 (퍼셉트론 학습 모델 / 엑셀 최적 가중치 / 로지스틱 확률)")
    print("=" * 82)
    new_flowers = [
        ("A", [5.2, 3.4, 1.5, 0.2]),
        ("B", [6.3, 2.9, 4.4, 1.4]),
        ("C", [5.8, 3.0, 3.0, 0.9]),  # 경계 근처
    ]
    for label, x in new_flowers:
        s_p = model.net_input(x)
        sp_p = "versicolor" if model.step(s_p) > 0 else "setosa"

        s_e = excel_model.net_input(x)
        sp_e = "versicolor" if excel_model.step(s_e) > 0 else "setosa"

        prob = logistic_model.predict_proba(x)
        sp_l = "versicolor" if prob >= 0.5 else "setosa"

        print(f"  꽃 {label}  {x}")
        print(f"    - 퍼셉트론 학습 모델 : s = {s_p:+.3f}  →  {sp_p}")
        print(f"    - 엑셀 최적 가중치   : s = {s_e:+.3f}  →  {sp_e}")
        print(f"    - 로지스틱(시그모이드): p = {prob:.3f}  →  {sp_l}")
    print()


if __name__ == "__main__":
    main()
