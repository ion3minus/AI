"""
계산 그래프와 연쇄법칙:  f = wᵀx + b

그래프 구조
    w, x ──▶ [ Dot ] ──▶ g ──▶ [ Add ] ──▶ f
                                 ▲
                          b ─────┘

각 노드는 forward(순방향 계산)와 backward(역방향 미분)만 안다.
전체 미분은 국소 미분을 곱해 가며 얻는다.
"""


class Dot:
    """곱셈(내적) 노드.  g = wᵀx"""

    def forward(self, w, x):
        self.w, self.x = w, x                      # 역방향에서 쓰려고 보관
        return sum(wi * xi for wi, xi in zip(w, x))

    def backward(self, dout):
        # 곱셈 노드는 '상대편 입력'을 곱해서 돌려보낸다
        dw = [dout * xi for xi in self.x]          # ∂f/∂w = dout · x
        dx = [dout * wi for wi in self.w]          # ∂f/∂x = dout · w
        return dw, dx


class Add:
    """덧셈 노드.  f = g + b"""

    def forward(self, g, b):
        return g + b

    def backward(self, dout):
        # 덧셈 노드는 들어온 기울기를 양쪽에 '그대로' 넘긴다
        return dout, dout                          # ∂f/∂g = ∂f/∂b = 1 × dout


def forward_backward(w, x, b):
    dot, add = Dot(), Add()

    # ---- 순방향 ----
    g = dot.forward(w, x)
    f = add.forward(g, b)

    # ---- 역방향 ----
    df = 1.0                                       # 씨앗: ∂f/∂f = 1
    dg, db = add.backward(df)                      # 덧셈 → 그대로 전달
    dw, dx = dot.backward(dg)                      # 곱셈 → 바꿔서 곱함

    return f, g, {"f": df, "g": dg, "b": db, "w": dw, "x": dx}


def numeric_grad(w, x, b, eps=1e-6):
    """수치 미분으로 검산: 입력을 아주 조금 밀었을 때 f가 몇 배로 반응하나"""
    def f_of(w, x, b):
        return sum(wi * xi for wi, xi in zip(w, x)) + b

    base = f_of(w, x, b)
    dw = [(f_of(w[:i] + [w[i] + eps] + w[i + 1:], x, b) - base) / eps
          for i in range(len(w))]
    dx = [(f_of(w, x[:i] + [x[i] + eps] + x[i + 1:], b) - base) / eps
          for i in range(len(x))]
    db = (f_of(w, x, b + eps) - base) / eps
    return dw, dx, db


if __name__ == "__main__":
    w, x, b = [2.0, 4.0], [3.0, 5.0], 5.0

    f, g, grad = forward_backward(w, x, b)
    print(f"입력      w={w}  x={x}  b={b}")
    print(f"순방향    g = wᵀx = {g}      f = g + b = {f}\n")

    print("역방향 (연쇄법칙)")
    print(f"  ∂f/∂f = {grad['f']}        ← 씨앗")
    print(f"  ∂f/∂g = {grad['g']}        ← 덧셈: 그대로")
    print(f"  ∂f/∂b = {grad['b']}        ← 덧셈: 그대로")
    print(f"  ∂f/∂w = {grad['w']}   ← 곱셈: x가 그대로 나옴")
    print(f"  ∂f/∂x = {grad['x']}   ← 곱셈: w가 그대로 나옴\n")

    nw, nx, nb = numeric_grad(w, x, b)
    print("수치 미분으로 검산")
    print(f"  ∂f/∂w ≈ {[round(v, 6) for v in nw]}")
    print(f"  ∂f/∂x ≈ {[round(v, 6) for v in nx]}")
    print(f"  ∂f/∂b ≈ {round(nb, 6)}\n")

    print("b를 1 올리면?  f:", f, "→", forward_backward(w, x, b + 1)[0], " (+1)")
    print("w₁을 1 올리면? f:", f, "→",
          forward_backward([w[0] + 1, w[1]], x, b)[0], f" (+{x[0]} = x₁)")
