# %% [markdown]
# # Module 2.1 — 独立练习：实现梯度检查工具
#
# ## 问题陈述
#
# 深度学习框架的 autograd 让我们不再需要手动推公式——但我们如何**验证 autograd 给出的梯度是正确的**？
#
# ### 任务
#
# 实现一个 `gradient_check(f, x, eps)` 函数，用**有限差分法**验证 autograd 的梯度精度。
#
# ### 背景
#
# 对于标量函数 $f: \mathbb{R}^n \to \mathbb{R}$，第 $i$ 个分量的偏导数可以用中心差分近似：
#
# $$\frac{\partial f}{\partial x_i} \approx \frac{f(\mathbf{x} + \epsilon \cdot \mathbf{e}_i) - f(\mathbf{x} - \epsilon \cdot \mathbf{e}_i)}{2\epsilon}$$
#
# 其中 $\mathbf{e}_i$ 是第 $i$ 个标准基向量。
#
# ### 要求
#
# - 对每个参数分量计算有限差分梯度
# - 与 autograd 梯度对比，使用**相对误差**：$\text{rel\_err} = \frac{|\text{analytical} - \text{numerical}|}{\max(|\text{analytical}|, |\text{numerical}|, 1)}$
# - 当 `eps` 取值合理时（如 $10^{-4} \sim 10^{-7}$），相对误差应小于 $10^{-3}$
#
# ### 为什么这很重要
#
# 在自定义 RL loss、物理约束 loss、或手写 CUDA kernel 时，梯度检查是**调试的第一道防线**。VLA/RL 训练发散的一个常见原因就是某个自定义组件传回了错误的梯度。
#
# > 预计完成时间：45 分钟

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

torch.manual_seed(42)


# %% [markdown]
# ---
#
# ## Part A: 实现梯度检查函数 (30 分)
#
# ### 约束
#
# - 输入 `f` 是一个 Python 可调用对象，接受一个 `torch.Tensor` 并返回一个标量 `torch.Tensor`
# - 输入 `x` 是一个 `torch.Tensor`，可以是任意形状
# - 返回 `max_rel_error`（标量 float）：所有分量相对误差的**最大值**
# - 时间复杂度：$O(n)$ 次 f 的前向调用（$n$ 为参数总数）
#
# ### 提示
#
# 1. 用 `torch.zeros_like(x)` 创建偏移向量
# 2. 对每个分量分别施加 $+\epsilon$ 和 $-\epsilon$ 扰动
# 3. 计算中心差分梯度后与 `x.grad` 对比

# %%
def gradient_check(f, x, eps=1e-5):
    """
    用中心有限差分验证 autograd 的梯度
    
    Args:
        f: callable, f(x) -> scalar Tensor
        x: torch.Tensor (requires_grad=True), 输入参数
        eps: float, 有限差分步长
    
    Returns:
        max_rel_error: float, 所有分量中最大的相对误差
    
    Raises:
        ValueError: 如果 x.requires_grad 为 False
    """
    if not x.requires_grad:
        raise ValueError("x must have requires_grad=True")
    
    # Step 1: 获取 autograd 梯度
    # TODO: f(x) → backward → x.grad (detach copy)
    analytical = None  # 替换: shape 与 x 相同
    
    # Step 2: 对每个分量进行有限差分
    numerical = torch.zeros_like(x)
    x_flat = x.detach().view(-1)
    
    for i in range(x_flat.numel()):
        # TODO: 对第 i 个分量做 ±eps 扰动
        # 构建偏移向量 e_i (one-hot at position i, reshaped to x.shape)
        # f_plus = f(x + eps * e_i)
        # f_minus = f(x - eps * e_i)
        # numerical.view(-1)[i] = (f_plus - f_minus) / (2 * eps)
        pass
    
    # Step 3: 计算最大相对误差
    # TODO: rel_err = |analytical - numerical| / max(|analytical|, |numerical|, 1)
    max_rel_error = 0.0  # 替换
    
    return max_rel_error


# %% [markdown]
# ---
#
# ## Part B: 测试用例 (20 分)
#
# 用以下测试用例验证你的 `gradient_check` 实现。预期：所有用例的最大相对误差 < 1e-3。

# %%
def test_quadratic():
    """Test 1: f(x) = x² 在 x=3 的梯度应为 6"""
    x = torch.tensor([3.0], requires_grad=True)
    f = lambda x: x**2
    err = gradient_check(f, x)
    assert err < 1e-3, f"Quadratic test failed: err={err:.2e}"
    print(f"✅ Quadratic: max_rel_error = {err:.2e}")

def test_sin():
    """Test 2: f(x) = sin(x) 在 x=π/4 的梯度应为 cos(π/4) = √2/2"""
    x = torch.tensor([math.pi / 4], requires_grad=True)
    f = lambda x: torch.sin(x)
    err = gradient_check(f, x)
    assert err < 1e-3, f"Sin test failed: err={err:.2e}"
    print(f"✅ Sin: max_rel_error = {err:.2e}")

def test_multivariate():
    """Test 3: f(x) = x₀² + 3x₀x₁ + x₁², 梯度应为 [2x₀+3x₁, 3x₀+2x₁]"""
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    f = lambda x: x[0]**2 + 3*x[0]*x[1] + x[1]**2
    err = gradient_check(f, x)
    assert err < 1e-3, f"Multivariate test failed: err={err:.2e}"
    print(f"✅ Multivariate: max_rel_error = {err:.2e}")

def test_high_dim():
    """Test 4: f(x) = ||x||² 在高维 (100维) 随机输入"""
    torch.manual_seed(123)
    x = torch.randn(100, requires_grad=True)
    f = lambda x: torch.sum(x**2)
    err = gradient_check(f, x)
    assert err < 1e-3, f"High-dim test failed: err={err:.2e}"
    print(f"✅ High-dim (n=100): max_rel_error = {err:.2e}")

def test_nn_layer():
    """Test 5: 一个小型 Linear 层的梯度"""
    torch.manual_seed(42)
    layer = nn.Linear(5, 3, bias=False)
    x = torch.randn(2, 5, requires_grad=False)
    w = layer.weight.detach().requires_grad_(True)
    
    def loss_fn(w_flat):
        w_reshaped = w_flat.view_as(w)
        out = x @ w_reshaped.T
        return torch.sum(out**2)
    
    err = gradient_check(loss_fn, w.view(-1).detach().requires_grad_(True))
    assert err < 1e-3, f"NN layer test failed: err={err:.2e}"
    print(f"✅ NN Layer: max_rel_error = {err:.2e}")

# 取消注释以下行来运行测试
# test_quadratic()
# test_sin()
# test_multivariate()
# test_high_dim()
# test_nn_layer()
# print("\n🎉 All tests passed!")


# %% [markdown]
# ---
#
# ## Part C: 分析与思考 (Bonus, 10 分)
#
# ### C.1 eps 的选择
#
# 保持其他条件不变，尝试不同的 `eps` 值：`1e-3`, `1e-4`, `1e-5`, `1e-6`, `1e-7`, `1e-8`, `1e-9`。
#
# 在下面的 cell 中写代码探索：**什么范围的 eps 给出最好的精度？为什么 eps 太小或太大都会增加误差？**

# %%
# TODO: 探索 eps 对梯度检查精度的影响
eps_values = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9]
# 对每个 eps 计算 test_quadratic 的误差
# 绘制 eps vs rel_error 的 log-log 图

# ... your code here ...

# %% [markdown]
# ### C.2 复杂度优化 (思考题)
#
# 上面的实现对 $n$ 个参数各做 2 次前向调用，共 $2n$ 次。这在实际的大模型（数百万参数）中不现实。
#
# 思考并写出：**如何利用随机投影将梯度检查的复杂度从 $O(n)$ 降到 $O(1)$？**
#
# 提示：考虑以下恒等式
#
# $$\frac{f(\mathbf{x} + \epsilon \mathbf{v}) - f(\mathbf{x})}{\epsilon} \approx \nabla f(\mathbf{x})^\top \mathbf{v}$$
#
# 其中 $\mathbf{v}$ 是一个随机方向向量。
#
# ```
# # 在此写你的分析（可以用 Markdown 或注释）
#
# ```

# %% [markdown]
# ---
#
# ## 评分标准
#
# | 部分 | 分值 | 要求 |
# |------|------|------|
# | A — gradient_check 实现 | 30 | 正确计算中心差分梯度，与 autograd 对比 |
# | B — 所有 5 个测试通过 | 20 | max_rel_error < 1e-3 |
# | C — eps 分析 | 5 | 代码 + 简要分析原因 |
# | C — 随机投影思考 | 5 | 写出 O(1) 方案的核心思路 |
#
# > 完成本练习后，你应该能自信地回答："我怎么知道我的 autograd 用对了？"
