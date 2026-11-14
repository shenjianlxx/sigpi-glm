# sigpi-glm

面向保险定价的高速 GLM 拟合引擎，目标是拟合速度不逊于 WTW Emblem。
Rust 内核 + Python 接口（PyO3 / maturin）。

## 设计目标（已确认）

| 项 | 取值 |
|---|---|
| 数据规模 | 1000 万行，30 个分类因子，每个因子 ≤10 个水平（p ≈ 150–270） |
| 技术栈 | Rust 内核（rayon 并行）+ Python 接口 |
| 范围 | 只做拟合引擎，不做 UI |
| 模型 | 最基础的 GLM：截距 + one-hot 因子，权重、offset；**不做正则化** |
| 测试机器 | Apple M5（4 性能核 + 6 能效核，16GB），速度以这台机器的实测为准 |
| 速度目标 | 1000 万行 Poisson 完整拟合 **< 1 秒** |
| 数据 | 无真实数据，全部用模拟数据（见下文） |

## 当前进展（2026-11-14）

### 已完成

- **模拟数据生成器** [`bench/gen_data.py`](bench/gen_data.py)：车险保单风格的数据
  - 30 个因子，2–10 个水平；水平频率长尾，含占比约 0.05% 的稀疏水平
  - 高斯 copula 生成相关因子（如年龄与 NCD 相关）
  - 故意设置的陷阱：`region_group` 由 `region` 完全决定（外在混叠）；`occupation` 第 8 个水平为空；0.5% 的行权重为 0；`noise1/noise2` 对响应无影响
  - 暴露量：70% 为整年，30% 在 (0,1) 之间
  - 响应变量由已知的真实系数生成（保存在 `meta.json`）：Poisson 频率、Gamma 案均、复合 Poisson-Gamma 纯保费（用于 Tweedie）、续保（Binomial）、连续指标（Normal）
- **Rust 内核** [`crates/glm-core`](crates/glm-core/src)
  - 分布：Normal、Poisson、Gamma、Binomial、Tweedie(p)；连接函数：identity、log、logit
  - 不构造设计矩阵：因子按 `u8` 编码逐行存储；η 通过查表求和得到；X'WX 通过往"激活列对"上累加工作权重得到
  - 每轮迭代只扫一遍数据，同时得到梯度、Hessian、deviance、Pearson χ²；数据按行分块用 rayon 并行，线程内局部累加后归约
  - 稠密 Cholesky（p 只有几百），用于求解方程，同时检测混叠（与 R 规则一致：后面的列若是前面列的线性组合，则剔除）；空水平直接标记为混叠
  - 基准水平：默认取权重最大的水平（与 Emblem 习惯一致）
  - 标准误、离散度（Pearson χ² / 残差自由度）
- **Python 接口** [`python/sigpi_glm`](python/sigpi_glm/__init__.py)：`sigpi_glm.fit(codes, y, weight=, offset=, family=, link=)`，可按因子输出系数和相对数
- **对拍测试** [`tests/test_vs_statsmodels.py`](tests/test_vs_statsmodels.py)：在 10 万行数据上，5 种分布与 statsmodels 对比，系数误差小于 1e-7，deviance 相对误差小于 1e-9，标准误相对误差小于 1e-5；另外验证混叠检测。**6 个测试全部通过。**

### 关键技术决策

1. **收敛判据用 Newton 减量 gᵀΔ**，不用 deviance 变化量。在最优点附近 deviance 是平的，两次 deviance 相减会被浮点误差淹没，导致迭代提前停下，稀疏水平的系数只能精确到 1e-6 左右。gᵀΔ 是"预测的 deviance 下降量"，没有相减抵消的误差。满足判据后还会再走完最后一步。
2. **非典型连接（Gamma 和 Tweedie 用 log 连接）改用真 Newton（观测信息矩阵）**。Fisher scoring 在这种情况下只有线性收敛（statsmodels 跑 Gamma 要 22 轮）。log 连接下幂方差族的观测信息是 (p−1)yμ^(1−p) + (2−p)μ^(2−p)，在 1≤p≤2 时恒为正，所以可以安全使用。改完后 Gamma 只需 4–5 轮，最终梯度残差 5e-12。**最后一遍用期望信息矩阵算标准误**，与 R/statsmodels 口径一致。
3. **步长减半**：deviance 非有限值或上升时把步长减半；最后那一小步跳过这项检查（此时 deviance 的变化已经低于舍入噪声）。
4. **混叠集合在第一轮迭代时确定**，之后固定不变。

### 实测性能（M5，p=146，三次取最快）

| 模型 | 行数 | 迭代轮数 | 单线程 | 10 线程 |
|---|---|---|---|---|
| Poisson 频率 | 1000 万 | 4 | 8.20 秒 | **1.27 秒** |
| Gamma 案均 | 63 万 | 4 | 0.55 秒 | **0.09 秒** |
| Tweedie 纯保费 | 1000 万 | 3 | 7.70 秒 | **1.28 秒** |

- 解方程只要约 3 毫秒，时间几乎全在扫数据上：10 线程每遍约 250 毫秒，其中大部分花在累加 Hessian（每行约 470 次累加）。
- 10 线程只比单线程快 6.5 倍，因为 6 个能效核比性能核慢。

### 已知限制

- 因子数 ≤255，每个因子水平数 ≤256（`u8` 编码），参数总数 < 65535
- 编码必须是 C 连续的 `uint8` 数组；缺失值需要作为一个单独的水平编码进去
- 还没有 DataFrame 输入、predict、热启动
- 还没有 Rust 单元测试，目前只有 Python 端的对拍测试

## 下一步计划

按优先级排列：

1. **与 glum、statsmodels 做跑分对比**：写 `bench/compare.py`，先用 100 万行，再尝试 1000 万行（glum 需要 pandas 的分类变量 DataFrame，注意 16GB 内存的限制）。
2. **优化到 1 秒以内**（必须在 M5 上实测）
   - **Hessian 复用**：前 1–2 轮算完整 Hessian，之后的轮次只算梯度（每遍约 30 毫秒，对比现在的约 250 毫秒），最后一遍再算期望信息用于标准误。预计 Poisson 能降到约 0.5 秒。最有把握，最先做。
   - **大小核调度**：调整分块大小，或给能效核分小块，减少线程等待。
   - 用 `samply` 或 Instruments 做 profiling，再决定要不要做这些：Hessian 写入的访存局部性、更紧凑的编码、用 Accelerate/AMX 的 SYRK 计算 Hessian。
3. **健壮性**：Rust 单元测试；非法输入的报错；未收敛时的处理；Binomial 比例数据加权重；Tweedie p 的边界情况。
4. **接口易用性**：直接接收 pandas/polars DataFrame（自动编码、保留因子名和水平名）；输出相对数表；`predict()`。
5. **交互式建模所需（Emblem 风格）**：热启动；增删因子后增量重拟合；水平合并/分组；variate（多项式）；交互项。

## 开发

### 环境

- Rust：版本由 `rust-toolchain.toml` 固定（1.100.0），rustup 会自动安装
- Python ≥3.10，推荐用 uv 管理

```bash
uv venv --python 3.12 .venv
```

```bash
uv pip install --python .venv numpy pandas scipy statsmodels glum maturin pytest
```

### 构建（编译 Rust 扩展并安装进 .venv）

```bash
VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --uv --release
```

注意：直接 `cargo build` 时 glm-py 的链接会失败（Python 扩展模块需要由 maturin 链接），只编译内核可以用 `cargo build -p glm-core --release`。

### 测试

```bash
.venv/bin/python -m pytest tests -q
```

测试数据 `data/small` 不在仓库中，测试运行时会自动生成（约 3 秒）。

### 跑分

```bash
.venv/bin/python bench/gen_data.py --n 10000000 --out data/large --seed 11
```

```bash
RAYON_NUM_THREADS=10 .venv/bin/python bench/quick_bench.py data/large
```

## 目录结构

```
crates/glm-core/   Rust 内核：family.rs（分布与连接函数）、fit.rs（IRLS 迭代与数据扫描）、linalg.rs（Cholesky 与混叠检测）
crates/glm-py/     PyO3 绑定，导出 sigpi_glm._core.fit_codes
python/sigpi_glm/  Python 接口 fit() / GLMResult
bench/             数据生成器与跑分脚本
tests/             与 statsmodels 的对拍测试
data/              生成的数据（git 忽略）
```
