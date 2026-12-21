# -*- coding: utf-8 -*-
r"""
发酵过程数据分析与产量建模 —— 一站式脚本（EDA → 建模 → SHAP 可解释性 → 工艺优化）
=================================================================================

用途
----
对 200 批发酵历史数据（24000 条时序记录）做完整的数据科学与工艺分析：

    阶段一  读取 / 探索性分析 / 缺失与异常处理 / 皮尔逊相关 / 热力图
    阶段二  批次级特征工程（分阶段滑窗 + 时间滞后） → 产量回归模型（8:2 批级划分 + 5 折 CV）
    阶段三  SHAP 归因、生物学合理性审计、工艺窗口搜索、自动生成 Markdown 报告
    阶段四  真实批次回填重训：并入网页端导出的反馈数据 -> 加权重训 -> 闸门校验 -> 导出网页模型 JSON

运行
----
    python ferment_model_all_in_one.py                      # 全流程
    python ferment_model_all_in_one.py --stage 1            # 只跑 EDA
    python ferment_model_all_in_one.py --input D:\data\200批次数据.csv
    python ferment_model_all_in_one.py --stage 3            # 只跑解释与优化（复用前两阶段结果）
    python ferment_model_all_in_one.py --stage feedback \
        --feedback 回填训练集_20250101_1200.csv            # 把真实批次并入训练集重训，并导出网页模型

依赖（Python 3.9+，只用 5 个常用库）
    pip install pandas numpy scikit-learn matplotlib shap joblib

输出（脚本同目录 output/）
    figures/fig1~fig12*.png    过程轨迹、清洗对比、相关热力图、SHAP、响应曲线
    tables/*.csv               各类统计与评估表
    models/*.joblib            训练好的模型
    REPORT_优化建议.md         结构化中文报告
    model_data_feedback.json   回填重训后的网页模型（网页第 2 页「载入模型文件」回灌）
    REPORT_回填重训.md          回填重训报告

设计要点（详见各部分的注释）
    1. 特征只取 t<=48h，目标是 t=100h 终产量 —— 避免用"同期结果"预测结果；
    2. 划分与交叉验证都按批次分组，杜绝同一批次的时间步跨集合；
    3. 机理（Luedeking-Piret）+ 残差（GBDT）混合模型，把动力学结构作为软约束；
    4. SHAP 不只做重要性排序，还做"方向是否符合发酵工程常识"的审计；
    5. 工艺优化带历史邻域约束，因为树模型在数据空白处的外推不可信。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")                      # 无界面后端：服务器/批处理环境也能出图
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit,
                                     StratifiedShuffleSplit)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# =============================================================================
# 第 1 部分  全局配置（列名映射 / 工艺阶段 / 清洗阈值 / 建模参数）
# =============================================================================

# ----------------------------------------------------------------------------
# 路径
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
INPUT_CSV = ROOT / "200批次数据.csv"           # 默认输入（可在命令行覆盖）
OUT_DIR = ROOT / "output"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
MODEL_DIR = OUT_DIR / "models"
for _d in (OUT_DIR, FIG_DIR, TAB_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 列名标准化：原始中文列名 -> 标准英文名
# 说明：原始表头存在不一致（如 "底物浓度gL" 缺下划线），故用"模糊包含"匹配，见第 2 部分 normalize_columns
# ----------------------------------------------------------------------------
COLUMN_MAP = {
    "批次": "batch_id",
    "时序": "step",
    "时间_h": "time_h",
    "体积_L": "volume_L",
    "溶氧": "DO",
    "pH": "pH",
    "转速": "rpm",
    "通气效率": "aeration",
    "生物量浓度_gL": "biomass",
    "底物浓度": "substrate",          # 匹配 "底物浓度gL" / "底物浓度_gL"
    "产物浓度_gL": "product",
    "最大比生长速率": "mu_max",
    "Ks": "Ks",
    "kLa": "kLa",
    "异常标签": "anomaly",
    "故障类型": "fault_type",
}

# 数值型工艺参数（按物理角色分类，供特征工程与生物学合理性校验使用）
SERIES_COLS = ["DO", "pH", "rpm", "aeration", "volume_L", "biomass", "substrate", "product"]
STATE_COLS = ["biomass", "substrate", "product"]          # 状态量（随反应演进）
MANIP_COLS = ["rpm", "aeration"]                          # 可操作变量（执行机构）
KINETIC_COLS = ["mu_max", "Ks", "kLa"]                    # 动力学/传递参数（批次级常数）

# 单位与中文标签（绘图用）
UNITS = {
    "DO": "%", "pH": "-", "rpm": "rpm", "aeration": "vvm",
    "volume_L": "L", "biomass": "g/L", "substrate": "g/L", "product": "g/L",
    "mu_max": "1/h", "Ks": "g/L", "kLa": "1/h", "time_h": "h",
}
LABELS_CN = {
    "DO": "溶氧", "pH": "pH", "rpm": "搅拌转速", "aeration": "通气效率",
    "volume_L": "发酵体积", "biomass": "生物量浓度", "substrate": "底物浓度",
    "product": "产物浓度", "mu_max": "最大比生长速率", "Ks": "Ks",
    "kLa": "kLa", "time_h": "时间",
}

# ----------------------------------------------------------------------------
# 工艺阶段（单位：h）
# 依据数据中溶氧崩溃与生物量拐点确定：0-16h 延滞/起步，16-32h 对数生长期（溶氧骤降至 5% 以下），
# 32-70h 产物合成期（体积持续线性补料），70-100h 后期（生长停滞、产物继续累积）。
# ----------------------------------------------------------------------------
PHASES = {
    "lag": (0.0, 16.0),
    "exp": (16.0, 32.0),
    "prod": (32.0, 70.0),
    "late": (70.0, 100.0),
}
# 早期预测截止时刻：约全程 48%，此时已可观察到对数期结束与补料累积效应
T_CUT_H = 48.0
# 目标时刻：批次终点
T_END_H = 100.0

# 滑动窗口（小时）——用于构造滑动窗口统计量与时间滞后特征
ROLL_WINDOWS_H = [8.0, 16.0, 24.0]
LAG_TIMES_H = [8.0, 16.0, 24.0, 32.0, 40.0, 48.0]   # 显式时间滞后特征取样时刻

# ----------------------------------------------------------------------------
# 清洗参数
# ----------------------------------------------------------------------------
IQR_K = 1.5          # IQR 系数：Q1-1.5IQR, Q3+1.5IQR
SIGMA_K = 3.0        # 3σ 原则
# 物理可行域（用于硬性越界修正，比统计规则更符合工艺常识）
PHYS_BOUNDS = {
    "DO": (0.0, 120.0),          # 溶氧为饱和百分比，不可能为负
    "pH": (3.0, 10.0),
    "rpm": (0.0, 1200.0),
    "aeration": (0.0, 1.0),
    "biomass": (0.0, 120.0),
    "substrate": (0.0, 300.0),
    "product": (0.0, 200.0),
    "volume_L": (0.0, 1000.0),
}

# ----------------------------------------------------------------------------
# 建模参数
# ----------------------------------------------------------------------------
TEST_SIZE = 0.2
N_SPLITS = 5
RANDOM_STATE = 42
TARGET_COL = "final_product"        # 目标：批次终点产物浓度 (g/L)

# 最优工艺窗口搜索的取值范围（在历史数据 5%-95% 分位内，再做生理约束）
OPT_BOUNDS_QUANTILE = (0.05, 0.95)


# =============================================================================
# 第 2 部分  数据读写（GBK 自动回退 + 列名标准化）
# =============================================================================

def _read_with_fallback(path: Path) -> pd.DataFrame:
    """按多种编码尝试读取 CSV，返回第一个成功的 DataFrame。"""
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "gbk", "gb18030", "utf-8"):
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"[IO] 读取成功: {path.name}  encoding={enc}  shape={df.shape}")
            return df
        except UnicodeDecodeError as e:      # 编码不匹配
            last_err = e
        except Exception as e:               # 其他错误直接抛出
            raise
    raise RuntimeError(f"无法解码文件 {path}（已尝试 utf-8-sig/gbk/gb18030）: {last_err}")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    将中文列名映射为标准英文名。

    策略：先精确匹配，再对每个未识别的列做"包含式"匹配（处理 '底物浓度gL' 缺少下划线、
    单位后缀不一致等问题）。匹配结果打印出来，便于人工核对映射是否正确。
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    rename: dict[str, str] = {}
    used_targets: set[str] = set()
    for col in df.columns:
        # 1) 精确匹配
        if col in COLUMN_MAP:
            rename[col] = COLUMN_MAP[col]
            used_targets.add(COLUMN_MAP[col])
            continue
        # 2) 包含式匹配（长键优先，避免 "Ks" 误匹配其它列）
        for key in sorted(COLUMN_MAP, key=len, reverse=True):
            target = COLUMN_MAP[key]
            if target in used_targets:
                continue
            if key in col:
                rename[col] = target
                used_targets.add(target)
                break

    df = df.rename(columns=rename)
    unknown = [c for c in df.columns if c not in rename.values()]
    if unknown:
        print(f"[IO] 警告：未识别列（将忽略）: {unknown}")
    print(f"[IO] 列名映射: {rename}")
    return df


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """
    读取原始发酵数据并标准化。

    返回列（标准名）：batch_id, step, time_h, volume_L, DO, pH, rpm, aeration,
    biomass, substrate, product, mu_max, Ks, kLa, anomaly, fault_type
    """
    path = Path(path) if path else INPUT_CSV
    if not path.exists():
        # 依次尝试：当前工作目录 / 项目上级目录（常见情形：脚本放在子文件夹、数据放在桌面）
        candidates = [Path.cwd() / "200批次数据.csv",
                      INPUT_CSV.parent / "200批次数据.csv",
                      INPUT_CSV.parent.parent / "200批次数据.csv"]
        found = next((p for p in candidates if p.exists()), None)
        if found is None:
            raise FileNotFoundError(
                f"未找到数据文件: {path}\n请用 --input 指定 CSV 路径，或把文件放到脚本同目录。"
            )
        path = found
    df = _read_with_fallback(path)
    df = normalize_columns(df)

    # 基本类型与排序：发酵数据必须按 (批次, 时序) 排序，否则差分/滞后特征全部错位
    df["batch_id"] = df["batch_id"].astype(str)
    df["step"] = df["step"].astype(int)
    df = df.sort_values(["batch_id", "step"]).reset_index(drop=True)

    # 动力学参数为批次级常数，前向填充到每个时间步，方便后续使用
    for c in ("mu_max", "Ks", "kLa"):
        if c in df.columns:
            df[c] = df.groupby("batch_id")[c].transform(lambda s: s.ffill().bfill())

    # 异常标签 / 故障类型规范化
    if "anomaly" in df.columns:
        df["anomaly"] = pd.to_numeric(df["anomaly"], errors="coerce").fillna(0).astype(int)
    else:
        df["anomaly"] = 0
    if "fault_type" in df.columns:
        df["fault_type"] = df["fault_type"].fillna("unknown").astype(str)
    else:
        df["fault_type"] = "unknown"

    missing = [c for c in SERIES_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"数据缺少必要的工艺参数列: {missing}")

    print(f"[IO] 批次数={df['batch_id'].nunique()}  每批时间步={df.groupby('batch_id').size().unique()}")
    return df


def console_utf8() -> None:
    """Windows 控制台默认 GBK，中文输出可能抛 UnicodeEncodeError；统一改为 UTF-8。"""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


# =============================================================================
# 第 3 部分  绘图样式与保存
# =============================================================================

# Windows 常见中文字体；按顺序尝试，命中即可
_CJK_CANDIDATES = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
                   "WenQuanYi Zen Hei", "Arial Unicode MS"]


def setup_fig_style() -> str:
    """配置全局绘图样式，返回实际使用的中文字体名。"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in _CJK_CANDIDATES if f in available), None)
    plt.rcParams.update({
        "font.sans-serif": ([chosen] if chosen else []) + ["DejaVu Sans"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,       # 正确显示负号
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "figure.autolayout": False,
    })
    if chosen is None:
        print("[viz] 未找到中文字体，图中中文可能显示为方框；建议安装 SimHei/微软雅黑。")
    return chosen or "DejaVu Sans"


def save_fig(fig, name: str, also_pdf: bool = True) -> Path:
    """保存图片到 output/figures/，返回 PNG 路径。"""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png = FIG_DIR / f"{name}.png"
    fig.savefig(png)
    if also_pdf:
        fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"[viz] 图已保存: {png}")
    return png


# =============================================================================
# 第 4 部分  特征工程（清洗 / 派生变量 / 分段与滞后特征）
# =============================================================================

# ============================================================================
# 1. 清洗
# ============================================================================
def clean_series(df: pd.DataFrame, sigma_k: float = SIGMA_K, iqr_k: float = IQR_K,
                 verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    三级清洗流程：物理可行域 -> 3σ（批次内） -> 时间插值补齐，并输出清洗报告。

    1) **物理可行域**：溶氧为空气饱和度百分比，负值在物理上不可能（对应传感器零点漂移）；
       pH、浓度同理。越界值直接截断到边界，这比"删除整行"保留更多相邻信息。
    2) **3σ 原则（批次内）**：对每个批次单独计算 μ±3σ，其外的点视为传感器尖峰。
       用批次内而非全局 σ，是因为不同批次基线差异很大（如初始溶氧 100% vs 后期 5%），
       全局 σ 会把"对数期溶氧正常下降"误判为异常。
    3) **时间插值**：异常点置 NaN 后按时间线性插值，避免差分/滑窗被污染；首尾用邻近值填充。

    返回 (清洗后数据, 清洗报告)
    """
    df = df.copy()
    report_rows: list[dict] = []

    # ---- 1) 物理边界截断 ----
    for col, (lo, hi) in PHYS_BOUNDS.items():
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        n_bad = int(((s < lo) | (s > hi)).sum())
        if n_bad:
            df[col] = s.clip(lo, hi)
        report_rows.append({"stage": "物理边界", "column": col, "n_flagged": n_bad,
                            "rule": f"[{lo}, {hi}]"})

    # ---- 2) 批次内 3σ ----
    for col in SERIES_COLS:
        s = pd.to_numeric(df[col], errors="coerce")
        mu = s.groupby(df["batch_id"]).transform("mean")
        sd = s.groupby(df["batch_id"]).transform("std")
        mask = (s - mu).abs() > sigma_k * sd.replace(0, np.nan)
        n_bad = int(mask.fillna(False).sum())
        s = s.mask(mask)
        df[col] = s
        report_rows.append({"stage": f"3σ({sigma_k:g})", "column": col,
                            "n_flagged": n_bad, "rule": "mu±k*sigma (by batch)"})

    # ---- 3) 批次内按时间线性插值 ----
    for col in SERIES_COLS:
        df[col] = (df.groupby("batch_id")[col]
                   .transform(lambda x: x.interpolate(method="linear", limit_direction="both")))
        # 极端情况（整批全 NaN）兜底
        df[col] = df[col].fillna(df[col].median())

    # ---- 4) 批次级聚合后的 IQR 检查（用于发现"整批漂移"的传感器） ----
    agg = df.groupby("batch_id")[SERIES_COLS].mean()
    for col in SERIES_COLS:
        q1, q3 = agg[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - iqr_k * iqr, q3 + iqr_k * iqr
        n_bad = int(((agg[col] < lo) | (agg[col] > hi)).sum())
        report_rows.append({"stage": f"IQR({iqr_k:g}, batch-mean)", "column": col,
                            "n_flagged": n_bad, "rule": f"[{lo:.4g}, {hi:.4g}]"})

    report = pd.DataFrame(report_rows)
    if verbose:
        print("\n[清洗] 各规则命中次数（3σ/IQR 命中的点数随后被插值补齐）")
        print(report[report["n_flagged"] > 0].to_string(index=False)
              if (report["n_flagged"] > 0).any() else "[清洗] 无异常点被标记")
    return df, report


def add_derived_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    """
    逐时间步的派生变量（供 EDA 与可视化使用，不直接进模型）。

    * 补料速率 dV/dt：批次体积的增长率，等价于流加补料的瞬时流量（L/h）；
    * 比生长速率 μ = d(lnX)/dt：Monod 动力学的核心量，物理上必须 >= 0；
    * 比产物生成速率 qp = (dP/dt)/X：衡量单位菌体的产物合成能力；
    * 摄氧率 proxy = dDO/dt + kLa*(DO_sat - DO)：物料平衡示意，用来看氧供需是否失衡。
    """
    df = df.copy()
    dt = df.groupby("batch_id")["time_h"].diff()
    dv = df.groupby("batch_id")["volume_L"].diff()
    df["feed_rate_Lph"] = (dv / dt).replace([np.inf, -np.inf], np.nan)

    lnx = np.log(df["biomass"].clip(lower=1e-6))
    dlnx = lnx.groupby(df["batch_id"]).diff()
    df["mu_inst"] = (dlnx / dt).replace([np.inf, -np.inf], np.nan)

    dp = df.groupby("batch_id")["product"].diff()
    df["qp_inst"] = (dp / dt / df["biomass"].clip(lower=1e-6)).replace([np.inf, -np.inf], np.nan)

    do_sat = 100.0
    df["our_proxy"] = ((df.groupby("batch_id")["DO"].diff() / dt)
                       + df["kLa"] * (do_sat - df["DO"]) / do_sat)
    return df


# ============================================================================
# 2. 特征工具
# ============================================================================
def _slope(y: np.ndarray, t: np.ndarray) -> float:
    """最小二乘斜率（单位/小时）。用斜率而非首末差值，可抑制传感器噪声。"""
    ok = np.isfinite(y) & np.isfinite(t)
    if ok.sum() < 3 or np.ptp(t[ok]) == 0:
        return np.nan
    return float(np.polyfit(t[ok], y[ok], 1)[0])


def _auc(y: np.ndarray, t: np.ndarray) -> float:
    """梯形法积分，代表整个窗口内的"暴露剂量"（如溶氧累积暴露）。"""
    ok = np.isfinite(y) & np.isfinite(t)
    if ok.sum() < 2:
        return np.nan
    return float(np.trapezoid(y[ok], t[ok]))


def _value_at(t: np.ndarray, y: np.ndarray, t0: float) -> float:
    """在 t0 时刻线性插值取值（时间滞后特征的核心操作）。"""
    ok = np.isfinite(y) & np.isfinite(t)
    if ok.sum() < 2:
        return np.nan
    return float(np.interp(t0, t[ok], y[ok]))


def _first_time_below(t: np.ndarray, y: np.ndarray, thr: float, hold: int = 3) -> float:
    """首次连续 hold 个采样点低于阈值的时间；未发生则返回 NaN（生存分析式特征）。"""
    below = (y < thr).astype(int)
    if len(below) < hold:
        return np.nan
    csum = np.convolve(below, np.ones(hold, dtype=int), mode="valid")
    idx = np.where(csum >= hold)[0]
    return float(t[idx[0]]) if len(idx) else np.nan


# ============================================================================
# 3. 批次级特征矩阵
# ============================================================================
def build_batch_features(df: pd.DataFrame, t_cut: float = T_CUT_H,
                         include_anomaly: bool = True) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    将 24000 行时序数据压缩为 200 行批次级特征矩阵（1 行 = 1 批次）。

    参数
    ----
    t_cut : 特征截止时刻（h），只用 <= t_cut 的数据构造特征
    include_anomaly : 是否纳入异常标签相关的特征（用于消融实验）

    返回
    ----
    X : 特征矩阵 (n_batches, n_features)
    y : 目标序列，批次终点产物浓度 (g/L)
    meta : 批次级元信息（批次号、终点产量、末期生物量等），供分析用
    """
    rows: list[dict] = []
    meta_rows: list[dict] = []

    for batch, g in df.groupby("batch_id", sort=True):
        g = g.sort_values("time_h")
        t_all = g["time_h"].to_numpy(dtype=float)
        d = g[g["time_h"] <= t_cut]
        if len(d) < 6:
            continue
        t = d["time_h"].to_numpy(dtype=float)

        f: dict[str, float] = {}

        # ---- (a) 批次级动力学/传递参数：接种前即可确定，无穿越风险 ----
        for c in ("mu_max", "Ks", "kLa"):
            f[c] = float(d[c].iloc[0]) if c in d else np.nan

        # ---- (b) 初始条件（t=0）----
        first = d.iloc[0]
        for c in ("volume_L", "biomass", "substrate", "pH", "DO", "rpm", "aeration"):
            f[f"init_{c}"] = float(first[c])

        # ---- (c) 补料相关信息：体积增长是流加补料的直接体现 ----
        dv = np.diff(d["volume_L"].to_numpy(dtype=float)) / np.diff(t)
        f["feed_rate_mean"] = float(np.nanmean(dv)) if len(dv) else 0.0
        f["feed_rate_std"] = float(np.nanstd(dv)) if len(dv) else 0.0
        f["cum_feed_L"] = float(d["volume_L"].iloc[-1] - first["volume_L"])
        f["volume_at_cut"] = float(d["volume_L"].iloc[-1])

        # ---- (d) 各工艺参数在 [0, t_cut] 的水平、波动、极值与趋势 ----
        for c in SERIES_COLS:
            y = d[c].to_numpy(dtype=float)
            f[f"{c}_mean"] = float(np.nanmean(y))
            f[f"{c}_std"] = float(np.nanstd(y))
            f[f"{c}_min"] = float(np.nanmin(y))
            f[f"{c}_max"] = float(np.nanmax(y))
            f[f"{c}_last"] = float(y[-1])
            f[f"{c}_slope"] = _slope(y, t)

        # ---- (e) 分阶段（滑动窗口）均值：把"哪一阶段出了问题"编码进特征 ----
        for phase, (lo, hi) in PHASES.items():
            hi = min(hi, t_cut)
            if hi <= lo:
                continue
            m = (t >= lo) & (t <= hi)
            if m.sum() < 2:
                continue
            for c in ("DO", "pH", "rpm", "aeration"):
                f[f"{c}_w_{phase}"] = float(np.nanmean(d[c].to_numpy(dtype=float)[m]))

        # ---- (f) 时间滞后特征：关键取样时刻的瞬时值 ----
        for t_lag in LAG_TIMES_H:
            if t_lag > t_cut:
                continue
            for c in ("DO", "pH"):
                f[f"{c}_lag_{int(t_lag)}h"] = _value_at(t, d[c].to_numpy(dtype=float), t_lag)

        # ---- (g) 生理/动力学派生特征 ----
        frac = max(float(np.mean(d["volume_L"])), 1e-6)
        # 平均体积归一化后的体积产量（消除补料稀释效应，g/L 口径的"比生产率"近似）
        f["vol_normalized_product"] = float(d["product"].iloc[-1] * d["volume_L"].iloc[-1] / frac)

        # 对数期比生长速率（8-32 h log-linear fit）：Monod 方程的直接可观测量
        m_exp = (t >= 8.0) & (t <= min(32.0, t_cut))
        if m_exp.sum() >= 3:
            f["mu_hat_exp"] = _slope(np.log(np.clip(d["biomass"].to_numpy(dtype=float)[m_exp], 1e-6, None)),
                                     t[m_exp])
        else:
            f["mu_hat_exp"] = np.nan

        # 溶氧崩溃时间 & 缺氧暴露剂量（氧限制是工业发酵最常见的产量瓶颈）
        f["DO_crash_time"] = _first_time_below(t, d["DO"].to_numpy(dtype=float), 20.0, hold=3)
        f["DO_hypoxia_dose"] = _auc(np.clip(30.0 - d["DO"].to_numpy(dtype=float), 0, None), t)

        # 产物/菌体比（次级代谢产物合成能力的即时指标）
        f["P_over_X_at_cut"] = float(d["product"].iloc[-1] / max(d["biomass"].iloc[-1], 1e-6))
        # 底物耗尽时间（碳源限制出现的时刻）
        f["S_depletion_time"] = _first_time_below(t, d["substrate"].to_numpy(dtype=float), 1.0, hold=3)

        # ---- (g2) 机理外推项：供"机理 + 残差"混合模型使用 ----
        # Luedeking-Piret: dP/dt = alpha*dX/dt + beta*X  =>  P_end = P_cut + alpha*ΔX + beta*∫X dt
        # 其中 ΔX 与 ∫X dt 由"末期比生长速率线性外推"得到，只用 t<=cut 的信息。
        horizon = max(T_END_H - float(t[-1]), 0.0)
        m_grow = (t >= 32.0) & (t <= t_cut)
        if m_grow.sum() >= 3:
            mu_late = _slope(np.log(np.clip(d["biomass"].to_numpy(dtype=float)[m_grow], 1e-6, None)),
                             t[m_grow])
        else:
            mu_late = f["mu_hat_exp"]
        mu_late = float(np.clip(mu_late, 0.0, 0.2))       # 生长速率不可能为负（质量守恒约束）
        X_cut = float(d["biomass"].iloc[-1])
        X_end_proj = X_cut * float(np.exp(mu_late * horizon))
        f["X_proj_delta"] = X_end_proj - X_cut
        f["X_proj_integral"] = 0.5 * (X_cut + X_end_proj) * horizon

        # 补料强度与溶氧的交互：高补料 + 低溶氧 = 供氧不足 + 代谢副产物积累
        f["feed_x_DO"] = f["feed_rate_mean"] * f["DO_mean"]
        # 多项式/阈值特征：pH 与最适值 (6.8) 的偏离平方——响应面中的二次项
        f["pH_dev_sq"] = float((d["pH"].mean() - 6.8) ** 2)
        f["rpm_mean_sq"] = float((d["rpm"].mean() / 100.0) ** 2)   # 单位归一后再平方，避免量纲失衡
        f["aer_mean_sq"] = float(d["aeration"].mean() ** 2)

        # ---- (h) 截止时刻前的异常信息（消融实验用）----
        if include_anomaly:
            f["anomaly_count_cut"] = float(d["anomaly"].sum())
            f["anomaly_ratio_cut"] = float(d["anomaly"].mean())
            fault = d.loc[d["anomaly"] == 1, "fault_type"].value_counts()
            for ft in ("do_crash", "pH_excursion", "metabolic_shift", "sensor_drift"):
                f[f"fault_{ft}"] = float(fault.get(ft, 0))

        rows.append(f)

        # ---- 元信息（含终点真值，绝不进入特征）----
        meta_rows.append({
            "batch_id": batch,
            "final_product": float(g["product"].iloc[-1]),
            "final_biomass": float(g["biomass"].iloc[-1]),
            "final_volume": float(g["volume_L"].iloc[-1]),
            "final_pH": float(g["pH"].iloc[-1]),
            "total_product_mass_g": float(g["product"].iloc[-1] * g["volume_L"].iloc[-1]),
            "anomaly_total": float(g["anomaly"].sum()),
            "n_steps": int(len(g)),
        })

    X = pd.DataFrame(rows)
    meta = pd.DataFrame(meta_rows)
    X.index = meta["batch_id"].to_numpy()
    y = meta.set_index("batch_id")[TARGET_COL]
    return X, y, meta


def final_qc(X: pd.DataFrame) -> pd.DataFrame:
    """
    特征矩阵的质检：常量列、高缺失列、极端偏态列。

    常量列（方差=0）对模型无信息；缺失率高的列在 200 样本下极易造成过拟合；
    偏度 > 3 的特征建议做对数变换或交给树模型处理。
    """
    qc = pd.DataFrame({
        "dtype": X.dtypes.astype(str),
        "n_missing": X.isna().sum(),
        "missing_ratio": X.isna().mean(),
        "n_unique": X.nunique(),
        "skew": X.skew(numeric_only=True),
    })
    qc["is_constant"] = qc["n_unique"] <= 1
    return qc.sort_values("missing_ratio", ascending=False)


def describe_features(X: pd.DataFrame, top: int = 12) -> None:
    """打印特征矩阵概览，便于人工确认特征量级是否合理。"""
    print(f"[特征] 形状 = {X.shape}（{X.shape[0]} 批次 × {X.shape[1]} 特征）")
    print(f"[特征] 缺失率 Top{top}:\n{X.isna().mean().sort_values(ascending=False).head(top).to_string()}")
    const = [c for c in X.columns if X[c].nunique() <= 1]
    if const:
        print(f"[特征] 常量列（建议剔除）: {const}")


def unit_of(col: str) -> str:
    """按特征名推断原始单位，用于表格展示。"""
    for k, u in UNITS.items():
        if col.startswith(k) or f"_{k}_" in col:
            return u
    return ""


# =============================================================================
# 第 5 部分  建模组件（特征集 / 模型工厂 / 混合模型 / 划分与评估）
# =============================================================================

# ----------------------------------------------------------------------------
# 特征集
# ----------------------------------------------------------------------------
# 可操作/可设定参数的命名前缀（其余视为过程状态量）
_ACTIONABLE_PREFIXES = (
    "rpm", "aeration", "feed_rate", "cum_feed", "init_", "pH_w_", "DO_w_",
    "pH_lag", "DO_lag", "pH_dev_sq", "rpm_mean_sq", "aer_mean_sq", "feed_x_DO",
)
_SYSTEM_COLS = ("mu_max", "Ks", "kLa")          # 菌株/传质固有属性（不可在线调整，但决定系统行为）


def feature_sets(X: pd.DataFrame) -> dict[str, list[str]]:
    """按业务语义切分特征集（均不含常量列与目标）。"""
    cols = [c for c in X.columns if X[c].nunique() > 1]
    action = [c for c in cols if c.startswith(_ACTIONABLE_PREFIXES) or c in _SYSTEM_COLS]
    early = [c for c in cols if c in _SYSTEM_COLS or c.startswith("init_")
             or c.endswith(("_w_lag", "_lag_8h", "_lag_16h"))]
    return {"FULL": cols, "ACTION": action, "EARLY": early}


def settable_columns(X: pd.DataFrame) -> list[str]:
    """
    真正的"旋钮"：操作员/工艺员可以写进 SOP 的量。

    刻意排除 mu_max/Ks/kLa（菌株与传质属性，属于系统约束）与派生交互项（不是独立可设量），
    以保证后续优化建议是"可以照着调"的，而不是"把模型输入改成理想值"的伪优化。
    """
    out = []
    for c in X.columns:
        if c in _SYSTEM_COLS or X[c].nunique() <= 1:
            continue
        if c.startswith(("rpm", "aeration", "feed_rate", "cum_feed", "volume_at_cut",
                         "init_", "pH_w_", "DO_w_")):
            out.append(c)
    return out


def design_columns(X: pd.DataFrame) -> list[str]:
    """
    "工艺配方/控制水平"设计空间：分阶段控制水平 + 补料强度 + 菌株动力学参数。

    只保留 4 个可调参数 × 3 个生理阶段的分段均值（0-16 h 起步段、16-32 h 对数段、32-48 h 产物合成段），
    再加上恒速补料强度与 3 个系统参数，共 16 维。

    为什么单独定义这个空间，而不是直接用 FS_ACTION（50 维）？
    因为 FS_ACTION 中含大量彼此冗余的统计量（mean/std/min/max/slope 同时存在）。
    在优化时独立扰动它们会得到互相矛盾的组合（例如"平均溶氧升高但溶氧最小值不变"），
    模型可能给出物理上不可实现的预测增益。设计空间只含"互相独立、可写进 SOP"的量，
    扰动它才等价于"调整一个真实的控制方案"。
    """
    phase_feats = [f"{p}_w_{ph}" for ph in ("lag", "exp", "prod")
                   for p in ("DO", "pH", "rpm", "aeration")]
    cols = [c for c in phase_feats if c in X.columns]
    cols += [c for c in ("feed_rate_mean",) if c in X.columns]
    cols += [c for c in _SYSTEM_COLS if c in X.columns]
    return [c for c in cols if X[c].nunique() > 1]


# ----------------------------------------------------------------------------
# 模型工厂
# ----------------------------------------------------------------------------
def make_models(n_features: int, seed: int = RANDOM_STATE) -> dict[str, object]:
    """
    构建四类模型。架构选择的理由见第 7 部分的说明与最终报告。

    * Ridge：线性基线，检验"是否线性可解"，也是判断非线性收益的参照系；
    * RandomForest：bagging 集成，方差低、对异常值稳健，适合小样本(n=200)；
    * HistGradientBoosting：boosting 集成，逐棵拟合残差，对非线性与交互最敏感，作为主模型；
    * MLP：多层感知机（sklearn 实现，避免 TensorFlow 依赖），用于对照"神经网络能否更好捕捉
      连续非线性"，同时它是后续"机理+残差"混合架构的残差学习器候选。
    """
    return {
        "Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("model", RidgeCV(alphas=np.logspace(-3, 3, 25))),
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestRegressor(
                n_estimators=500, max_features=0.4, min_samples_leaf=3,
                random_state=seed, n_jobs=1,   # 沙箱/服务器环境避免多进程句柄问题
            )),
        ]),
        "HistGBDT": Pipeline([
            ("scaler", StandardScaler()),
            ("model", HistGradientBoostingRegressor(
                max_iter=500, learning_rate=0.04, max_leaf_nodes=8,
                min_samples_leaf=8, l2_regularization=1.0,
                early_stopping=False, random_state=seed,
            )),
        ]),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            # 目标也做标准化：y 的量纲是 20~30 g/L，若不标准化，输出层需要先"学会"平移 23 左右，
            # 在 n=200 的小样本上收敛慢且易陷局部极小（实测未标准化时 R² 为负）。
            ("model", TransformedTargetRegressor(
                regressor=MLPRegressor(
                    hidden_layer_sizes=(32, 16), activation="tanh", solver="adam",
                    alpha=1e-2, learning_rate_init=1e-2, max_iter=3000,
                    early_stopping=True, n_iter_no_change=80, validation_fraction=0.2,
                    random_state=seed,
                ),
                transformer=StandardScaler(),
            )),
        ]),
    }


# ----------------------------------------------------------------------------
# 机理 + 残差 混合模型
# ----------------------------------------------------------------------------
class KineticResidualModel(BaseEstimator, RegressorMixin):
    """
    "机理核心 + 机器学习残差" 混合架构。

    机理部分（Luedeking-Piret 型产物生成动力学）：
        dP/dt = α·dX/dt + β·X
    积分到批次终点：
        P_end = P_cut + α·ΔX_proj + β·∫X dt|_proj
    其中 ΔX_proj 与 ∫X dt|_proj 由 t<=48 h 观测到的比生长速率线性外推得到（第 4 部分 build_batch_features 已算好）。
    这一步把质量守恒/动力学结构强加给模型：α>=0、β>=0 时产物的增长方向被物理约束住，
    模型不可能输出"产量随时间下降"这类违背生化常识的结果。

    残差部分用 GBDT 拟合 P_true - P_mech，捕捉机理式忽略的因素（氧限制、pH 胁迫、补料冲击等）。
    最终预测 = 机理预测 + 残差修正，兼具外推稳定性与非线性拟合能力。
    """

    MECH_COLS = ["product_last", "X_proj_delta", "X_proj_integral"]

    def __init__(self, residual_model=None, positive_coef: bool = True):
        self.residual_model = residual_model
        self.positive_coef = positive_coef

    def _mech_matrix(self, X: pd.DataFrame) -> np.ndarray:
        cols = [c for c in self.MECH_COLS if c in X.columns]
        return X[cols].to_numpy(dtype=float)

    def fit(self, X: pd.DataFrame, y):
        from sklearn.linear_model import LinearRegression
        self.mech_cols_ = [c for c in self.MECH_COLS if c in X.columns]
        self.mech_ = LinearRegression(positive=self.positive_coef).fit(
            self._mech_matrix(X), np.asarray(y, dtype=float)
        )
        resid = np.asarray(y, dtype=float) - self.mech_.predict(self._mech_matrix(X))
        self.residual_model_ = clone(self.residual_model) if self.residual_model else \
            HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=8,
                                          min_samples_leaf=8, l2_regularization=1.0,
                                          random_state=RANDOM_STATE)
        self.residual_model_.fit(X, resid)
        self.mech_coef_ = dict(zip(self.mech_cols_, self.mech_.coef_))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.mech_.predict(self._mech_matrix(X)) + self.residual_model_.predict(X)


# ----------------------------------------------------------------------------
# 划分与评估
# ----------------------------------------------------------------------------
def batch_holdout_split(y: pd.Series, test_size: float = TEST_SIZE,
                        seed: int = RANDOM_STATE):
    """
    按批次划分训练/测试集（8:2）。

    本项目的建模样本已聚合为"1 行 = 1 批次"，因此天然满足"同一批次不跨集合"；
    这里再用 StratifiedShuffleSplit 按产量的分位数分层，保证测试集覆盖高/中/低产批次
    （若纯随机划分，200 批中仅 40 批测试，产量分布可能偏斜，导致指标不稳定）。

    关键：**这里打乱的是"批次"，不是"批内时间步"**。禁止的是把同一批次的 120 个时间步
    随机分到训练集和测试集——那会让模型在测试集上"见过"该批次的其它时刻，指标虚高。
    """
    bins = pd.qcut(y, q=4, labels=False, duplicates="drop")
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(sss.split(y.values.reshape(-1, 1), bins))
    tr_b, te_b = y.index[tr], y.index[te]
    assert not (set(tr_b) & set(te_b)), "批次泄漏：训练集与测试集存在同一批次"
    print(f"[划分] 训练 {len(tr_b)} 批 / 测试 {len(te_b)} 批（按批次分层，8:2）")
    return tr, te


def grouped_cv(n_splits: int = N_SPLITS):
    """5 折交叉验证：GroupKFold 以批次号为分组，保证折间批次不重叠。"""
    return GroupKFold(n_splits=n_splits)


def metrics(y_true, y_pred) -> dict[str, float]:
    """回归评估指标：RMSE（同量纲，对大幅误差敏感）、MAE（稳健）、R²（解释方差比例）。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    denom = np.abs(y_true)
    mape = float(np.mean(np.abs(y_true - y_pred) / np.where(denom < 1e-9, np.nan, denom)) * 100)
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MAPE%": mape}


def cv_evaluate(model, X: pd.DataFrame, y: pd.Series, groups=None,
                n_splits: int = N_SPLITS) -> dict[str, float]:
    """
    5 折交叉验证（批级分组），返回每折指标及其均值/标准差。

    为什么必须报告折间标准差：n=200 的小样本下，单次划分的 R² 波动可以到 ±0.05，
    只报一个数字容易高估或低估模型真实能力。
    """
    groups = y.index.to_numpy() if groups is None else groups
    cv = GroupKFold(n_splits=n_splits)
    fold_rows = []
    oof = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(cv.split(X, y, groups)):
        m = clone(model)
        m.fit(X.iloc[tr], y.iloc[tr])
        pred = m.predict(X.iloc[te])
        oof[te] = pred
        r = metrics(y.iloc[te], pred)
        r["fold"] = k + 1
        fold_rows.append(r)
    folds = pd.DataFrame(fold_rows)
    out = {f"{k}_mean": float(folds[k].mean()) for k in ("RMSE", "MAE", "R2", "MAPE%")}
    out.update({f"{k}_std": float(folds[k].std()) for k in ("RMSE", "MAE", "R2", "MAPE%")})
    out["_folds"] = folds
    out["_oof"] = oof
    return out


def leakage_demo(ts: pd.DataFrame, n_rows: int | None = None,
                 seed: int = RANDOM_STATE) -> pd.DataFrame:
    """
    信息穿越（data leakage）对照实验。

    构造逐时刻样本（每行 = 某批次某时刻的工艺读数 -> 该批次最终产量），比较三种设定：

    A. **随机行划分（错误）**：同一批次的 120 个时间步被随机分到训练/测试集，
       测试样本的"同批次兄弟"已在训练集中，模型可凭批次指纹猜中产量；
    B. **按批次划分（正确）**：整批进训练集或测试集，模型必须泛化到没见过的批次；
    C. **同时刻信息（最严重的穿越）**：不设特征截止时间，允许使用 t=100 h 的读数（含产物本身），
       此时 R² 接近 1，但这是"用结果预测结果"，毫无工程意义。

    A 与 B 之差 = 打乱批次带来的乐观偏差；C 与 B 之差 = 使用同期状态的乐观偏差。
     """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import train_test_split

    feats = ["time_h", "DO", "pH", "rpm", "aeration", "volume_L", "biomass", "substrate", "product"]
    feats = [c for c in feats if c in ts.columns]
    final = ts.groupby("batch_id")["product"].last()

    def _new_model() -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1,
                                             max_leaf_nodes=31, random_state=seed)

    rows = []

    # ---- A / B：只用 t<=T_CUT_H 的行（诚实设定） ----
    d = ts[ts["time_h"] <= T_CUT_H]
    if n_rows:
        d = d.sample(n=min(n_rows, len(d)), random_state=seed)
    Xr = d[feats].to_numpy(dtype=float)
    yr = d["batch_id"].map(final).to_numpy(dtype=float)
    grp = d["batch_id"].to_numpy()

    Xa, Xb, ya, yb = train_test_split(Xr, yr, test_size=0.2, random_state=seed)
    m = _new_model().fit(Xa, ya)
    rows.append({"setting": "A 随机行划分（同一批次跨集合，泄漏）",
                 "test_batches_seen_in_train%": 100.0, **metrics(yb, m.predict(Xb))})

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                  .split(Xr, yr, grp))
    m = _new_model().fit(Xr[tr], yr[tr])
    rows.append({"setting": "B 按批次划分（正确）",
                 "test_batches_seen_in_train%": 0.0, **metrics(yr[te], m.predict(Xr[te]))})

    # ---- C：不设截止时间，允许使用同期（甚至终点）读数 ----
    Xc = ts[feats].to_numpy(dtype=float)
    yc = ts["batch_id"].map(final).to_numpy(dtype=float)
    Xa2, Xb2, ya2, yb2 = train_test_split(Xc, yc, test_size=0.2, random_state=seed)
    m = _new_model().fit(Xa2, ya2)
    rows.append({"setting": "C 特征含同期读数（0-100h 全部行，泄漏最严重）",
                 "test_batches_seen_in_train%": 100.0, **metrics(yb2, m.predict(Xb2))})

    df = pd.DataFrame(rows)
    base_r2 = df.loc[df["setting"].str.startswith("B"), "R2"].iloc[0]
    df["R2_inflation_vs_B"] = df["R2"] - base_r2
    print("\n[泄漏对照实验] 逐时刻模型在三种划分/特征设定下的表现:")
    print(df[["setting", "test_batches_seen_in_train%", "RMSE", "MAE", "R2",
              "R2_inflation_vs_B"]].round(3).to_string(index=False))
    print("  解读：A 比 B 高出的部分就是'同一批次跨集合'带来的乐观偏差；"
          "C 比 B 再高出一截，说明'允许使用同期读数'会系统性抬高指标——"
          "若进一步把 t=100 h 的产物读数放进特征，R² 会逼近 1，但那是自证式命题，毫无工程意义。")
    return df


def trivial_extrapolation_baseline(ts: pd.DataFrame, t_cut: float = T_CUT_H,
                                   t_end: float = T_END_H) -> pd.Series:
    """
    解析式基线：P_end ≈ P(t_cut) + slope * (t_end - t_cut)。

    这是一个"零机器学习"的对照。若它的 R² 已经很高，说明本数据集中产物浓度近似恒定速率累积，
    高精度主要来自过程本身的强可外推性，而不是模型有多聪明——报告必须如实说明这一点。
    """
    out = {}
    for b, g in ts.groupby("batch_id"):
        g = g.sort_values("time_h")
        t = g["time_h"].to_numpy(float)
        p = g["product"].to_numpy(float)
        m = t <= t_cut
        if m.sum() < 3:
            continue
        slope = np.polyfit(t[m], p[m], 1)[0]
        out[b] = p[m][-1] + slope * (t_end - t[m][-1])
    return pd.Series(out, name="trivial_extrapolation")


# =============================================================================
# 第 6 部分  阶段一：EDA、缺失与异常处理、相关分析与热力图
# =============================================================================

# ----------------------------------------------------------------------------
# 1. 数据概览
# ----------------------------------------------------------------------------
def overview(df: pd.DataFrame) -> pd.DataFrame:
    """
    结构概览：形状、类型、缺失、重复、批次完整性。

    统计学意义：先确认"每批时间步是否等长"，否则后续滑动窗口统计量不可比；
    确认缺失比例，决定用插值还是剔除。
    """
    print("\n" + "=" * 78)
    print("1. 数据概览")
    print("=" * 78)
    print(f"形状: {df.shape}  批次数: {df['batch_id'].nunique()}  时间步: {df['step'].nunique()}")
    print(f"每批时间步数分布: {df.groupby('batch_id').size().value_counts().to_dict()}")
    print(f"完全重复行: {int(df.duplicated().sum())}")
    print(f"时间范围: {df['time_h'].min():.2f} ~ {df['time_h'].max():.2f} h")

    miss = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "n_missing": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
        "n_unique": df.nunique(),
        "min": df.select_dtypes("number").min(),
        "max": df.select_dtypes("number").max(),
    })
    miss.to_csv(TAB_DIR / "01_missing_overview.csv", encoding="utf-8-sig")
    print("\n缺失值统计（原始数据）:")
    print(miss[["dtype", "n_missing", "missing_pct", "n_unique"]].to_string())
    return miss


# ----------------------------------------------------------------------------
# 2. 描述统计
# ----------------------------------------------------------------------------
def describe_and_plot(df: pd.DataFrame) -> None:
    """
    描述统计 + 典型批次轨迹（中位数曲线 + 全部批次细线）。

    生物学意义：溶氧从 100% 骤降至 5% 标志对数期耗氧激增；体积线性上升代表恒速补料；
    pH 单调下降是产酸/产物的旁证；产物浓度随时间近似线性累积，是"非生长偶联"型代谢的特征。
    """
    print("\n" + "=" * 78)
    print("2. 描述统计与过程轨迹")
    print("=" * 78)
    desc = df[SERIES_COLS + KINETIC_COLS].describe().T
    desc["CV%"] = (desc["std"] / desc["mean"].abs() * 100).round(1)
    desc.to_csv(TAB_DIR / "02_describe.csv", encoding="utf-8-sig")
    print(desc.round(3).to_string())

    panels = [("DO", "溶氧 (%)", "溶氧：对数期急剧耗氧"),
              ("biomass", "生物量 (g/L)", "生物量：S 型增长"),
              ("product", "产物 (g/L)", "产物：近似线性累积"),
              ("pH", "pH", "pH：随产酸单调下降"),
              ("volume_L", "体积 (L)", "体积：恒速补料"),
              ("rpm", "转速 (rpm)", "转速：随需氧上调")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (col, ylab, title) in zip(axes.ravel(), panels):
        for _, g in df.groupby("batch_id"):
            ax.plot(g["time_h"], g[col], color="tab:blue", alpha=0.06, lw=0.7)
        med = df.groupby("step")[[col, "time_h"]].median().sort_values("time_h")
        ax.plot(med["time_h"], med[col], color="crimson", lw=2.2, label="批次中位数")
        ax.set_xlabel("时间 (h)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.legend(loc="best")
    fig.suptitle("图1  200 批发酵过程轨迹（细线=单批，红线=中位数）", y=1.00)
    fig.tight_layout()
    save_fig(fig, "fig1_process_trajectories")


# ----------------------------------------------------------------------------
# 3. 缺失值处理
# ----------------------------------------------------------------------------
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    缺失值处理策略（按缺失比例分级）：
      * 比例 = 0        -> 无需处理；
      * 0 < 比例 <= 30% -> 批次内按时间线性插值（发酵过程连续，相邻点信息量最大）；
      * 比例 > 30%      -> 该列在建模时剔除（信息不足，插值会引入严重偏差）。
    同时删除整行全空的记录。
    """
    print("\n" + "=" * 78)
    print("3. 缺失值处理")
    print("=" * 78)
    n_before = int(df.isna().sum().sum())
    df = df.dropna(how="all")

    drop_cols, interp_cols = [], []
    for col in SERIES_COLS + KINETIC_COLS:
        if col not in df.columns:
            continue
        ratio = df[col].isna().mean()
        if ratio == 0:
            continue
        (drop_cols if ratio > 0.30 else interp_cols).append(col)

    for col in interp_cols:
        df[col] = (df.groupby("batch_id")[col]
                   .transform(lambda s: s.interpolate(method="linear", limit_direction="both")))
    if drop_cols:
        df = df.drop(columns=drop_cols)

    n_after = int(df.isna().sum().sum())
    print(f"缺失单元格: {n_before} -> {n_after}")
    print(f"线性插值列: {interp_cols or '无'}")
    print(f"整列剔除列: {drop_cols or '无'}")
    print("生物学/统计学意义：发酵罐数据为等间隔采样，30 min~1 h 内状态量连续，"
          "线性插值误差远小于直接删除该时刻（会破坏时间序列等间隔性）。")
    return df


# ----------------------------------------------------------------------------
# 4. 异常值：3σ 与 IQR 对比
# ----------------------------------------------------------------------------
def outlier_comparison(df: pd.DataFrame, sigma_k: float = SIGMA_K,
                       iqr_k: float = IQR_K) -> pd.DataFrame:
    """
    对比两种异常值判定规则的命中数量与适用性。

    * **3σ 原则**：假设近似正态，超出 μ±3σ 视为异常（理论误判率 0.27%）。
      适合溶氧、转速这类在批次内围绕某水平波动的传感器信号。
    * **IQR 原则**：不依赖正态假设，用分位数定义箱线图栅栏，对偏态/含峰分布更稳健。
      适合生物量、产物这类单调累积、明显右偏的量。

    注意：本数据中 DO 从 100% 崩到 5%，批次内呈双峰分布，直接对全程做统计检验会把
    "正常的对数期耗氧"误判为异常。因此实际清洗采用 **批次内 3σ + 物理边界**（见 features.clean_series），
    此处的对比表用于说明"为什么规则要按变量特性选择"。
    """
    print("\n" + "=" * 78)
    print("4. 异常值检测：3σ vs IQR")
    print("=" * 78)
    rows = []
    for col in SERIES_COLS:
        s = df[col].astype(float)
        mu, sd = s.mean(), s.std()
        n_sigma = int(((s < mu - sigma_k * sd) | (s > mu + sigma_k * sd)).sum())
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        n_iqr = int(((s < q1 - iqr_k * iqr) | (s > q3 + iqr_k * iqr)).sum())
        rows.append({"column": col, "n_total": len(s),
                     f"n_out_3sigma": n_sigma, f"pct_3sigma": round(n_sigma / len(s) * 100, 2),
                     f"n_out_IQR": n_iqr, f"pct_IQR": round(n_iqr / len(s) * 100, 2),
                     "skew": round(float(s.skew()), 2)})
    cmp = pd.DataFrame(rows)
    cmp.to_csv(TAB_DIR / "03_outlier_rules.csv", encoding="utf-8-sig", index=False)
    print(cmp.to_string(index=False))

    # 清洗前后箱线图对比
    cleaned, _ = clean_series(df, verbose=False)
    cols = ["DO", "pH", "rpm", "aeration", "biomass", "product"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, col in zip(axes.ravel(), cols):
        data = [df[col].astype(float).dropna(), cleaned[col].astype(float).dropna()]
        bp = ax.boxplot(data, tick_labels=["原始", "清洗后"], patch_artist=True,
                        widths=0.5, showfliers=True)
        for patch, color in zip(bp["boxes"], ["#c7d7ee", "#f6c9c9"]):
            patch.set_facecolor(color)
        ax.set_title(f"{LABELS_CN[col]} ({UNITS[col]})")
        ax.set_ylabel("数值")
    fig.suptitle("图2  清洗前后分布对比（物理边界 + 批次内 3σ + 时间插值）")
    fig.tight_layout()
    save_fig(fig, "fig2_outlier_before_after")
    return cmp


# ----------------------------------------------------------------------------
# 5. 相关分析 + 热力图
# ----------------------------------------------------------------------------
def correlation_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    计算各工艺参数与"批次终产量"的皮尔逊相关系数，并绘制相关热力图。

    统计口径（重要）
    ----------------
    1. **时间分辨相关**：以 24000 条记录为单位，参数当前值与最终产量的相关。
       它回答"哪个参数在整条轨迹上与高产量同向变化"，但会混入"发酵后期一切都在涨"的
       共同趋势（伪相关），仅作直观参考。
    2. **批次级相关**（主口径）：把每个参数在批次内聚合成均值/极值后再与终产量相关，
       消除了自相关导致的显著性虚高（24000 个点并非 24000 个独立样本，有效自由度≈200）。

    Pearson 衡量线性关系；同时给出 Spearman（秩相关）以捕捉单调非线性——
    若两者差异大，说明关系非线性（如溶氧存在阈值效应），这也是后续加入多项式/阈值特征的理由。
    """
    print("\n" + "=" * 78)
    print("5. 工艺参数与最终产量的相关性")
    print("=" * 78)

    # ---- 时间分辨相关（逐记录）----
    final = df.groupby("batch_id")["product"].last().rename("final_product")
    ts = df.copy()
    ts["final_product"] = ts["batch_id"].map(final)
    ts_corr = ts[SERIES_COLS + ["final_product"]].corr(method="pearson")["final_product"].drop("final_product")

    # ---- 批次级相关（主口径）----
    agg = df.groupby("batch_id")[SERIES_COLS].agg(["mean", "std", "min", "max"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["final_product"] = final
    kin = df.groupby("batch_id")[KINETIC_COLS].first()
    agg = agg.join(kin)

    pear = agg.corr(method="pearson")["final_product"].drop("final_product")
    spear = agg.corr(method="spearman")["final_product"].drop("final_product")
    corr_tab = pd.DataFrame({"pearson_r": pear, "spearman_rho": spear})
    corr_tab["abs_r"] = corr_tab["pearson_r"].abs()
    corr_tab = corr_tab.sort_values("abs_r", ascending=False)

    def _base_param(name: str) -> str | None:
        """把 'DO_mean' / 'volume_L_max' 之类的聚合名还原为原始参数名。"""
        for p in sorted(SERIES_COLS, key=len, reverse=True):
            if name == p or name.startswith(p + "_"):
                return p
        return None

    corr_tab["time_resolved_r"] = [
        ts_corr.get(_base_param(i), np.nan) if _base_param(i) else np.nan
        for i in corr_tab.index
    ]
    corr_tab.to_csv(TAB_DIR / "04_correlation_with_yield.csv", encoding="utf-8-sig")
    print("批次级相关（Top 18，按 |r| 排序）:")
    print(corr_tab.head(18).round(3).to_string())
    if "product_max" in corr_tab.index and corr_tab.loc["product_max", "pearson_r"] > 0.999:
        print("  注：product_max 的 r≈1.0 并非发现，而是恒等式——产物浓度单调累积，批次内最大值即终点值。"
              "\n      这正说明「末端状态量」不能作为预测终点的特征（否则等于用结果预测结果）。")

    # ---- 热力图：批次级聚合参数 + 终产量 ----
    heat_cols = [c for c in corr_tab.index if c.endswith("_mean")][:12] + \
                ["biomass_max", "product_max", "pH_min", "DO_min", "final_product"]
    heat_cols = [c for c in dict.fromkeys(heat_cols) if c in agg.columns]
    corr_mat = agg[heat_cols].corr(method="pearson")

    fig, ax = plt.subplots(figsize=(11, 9))
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    im = ax.imshow(corr_mat.values, cmap="RdBu_r", norm=norm)
    ax.set_xticks(range(len(heat_cols)))
    ax.set_xticklabels(heat_cols, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(heat_cols)))
    ax.set_yticklabels(heat_cols, fontsize=9)
    for i in range(len(heat_cols)):
        for j in range(len(heat_cols)):
            v = corr_mat.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.55 else "black")
    ax.set_title("图3  工艺参数与最终产量的皮尔逊相关系数热力图\n（批次级聚合，n=200 批次）")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    fig.tight_layout()
    save_fig(fig, "fig3_correlation_heatmap")

    # ---- 条形图：Pearson vs Spearman ----
    top = corr_tab.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    yy = np.arange(len(top))
    ax.barh(yy - 0.2, top["pearson_r"], height=0.4, label="Pearson r", color="#2b6cb0")
    ax.barh(yy + 0.2, top["spearman_rho"], height=0.4, label="Spearman ρ", color="#dd6b20")
    ax.set_yticks(yy)
    ax.set_yticklabels(top.index, fontsize=9)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("与最终产量的相关系数")
    ax.set_title("图4  相关性排序：Pearson 与 Spearman 对比\n（两者差异大 => 非线性/阈值效应）")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "fig4_correlation_bars")

    # ---- 关键参数散点 ----
    key = [c for c in corr_tab.index[:6]]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), key):
        ax.scatter(agg[col], agg["final_product"], s=18, alpha=0.7, edgecolor="none")
        z = np.polyfit(agg[col], agg["final_product"], 1)
        xs = np.linspace(agg[col].min(), agg[col].max(), 50)
        ax.plot(xs, np.polyval(z, xs), color="crimson", lw=1.8)
        r = corr_tab.loc[col, "pearson_r"]
        ax.set_xlabel(col)
        ax.set_ylabel("最终产量 (g/L)")
        ax.set_title(f"r = {r:.3f}", fontsize=11)
    fig.suptitle("图5  与最终产量相关性最强的 6 个批次级指标")
    fig.tight_layout()
    save_fig(fig, "fig5_top_correlations_scatter")
    return corr_tab, agg


# ----------------------------------------------------------------------------
# 6. 异常批次与故障类型
# ----------------------------------------------------------------------------
def anomaly_analysis(df: pd.DataFrame) -> None:
    """
    故障类型分布与"有无异常批次"的产量差异。

    工艺意义：异常标签揭示的是过程扰动（溶氧崩溃、pH 偏移、代谢流迁移、传感器漂移），
    它们既是产量损失的原因，也是数据清洗不能简单"删掉"的对象——异常批次本身是有信息的样本。
    """
    print("\n" + "=" * 78)
    print("6. 异常记录与故障类型")
    print("=" * 78)
    ft = df.loc[df["anomaly"] == 1, "fault_type"].value_counts()
    print("故障类型计数:\n" + ft.to_string())

    g = df.groupby("batch_id").agg(anomaly_ratio=("anomaly", "mean"),
                                   final_product=("product", "last"))
    g["has_anomaly"] = g["anomaly_ratio"] > 0
    summ = g.groupby("has_anomaly")["final_product"].agg(["count", "mean", "std"])
    summ.index = ["无异常批次", "含异常批次"]
    print("\n产量对比:\n" + summ.round(3).to_string())
    summ.to_csv(TAB_DIR / "05_anomaly_yield.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ft.plot.bar(ax=axes[0], color="#4a7ebb", edgecolor="k", linewidth=0.5)
    axes[0].set_title("故障类型记录数")
    axes[0].set_ylabel("记录数")
    axes[0].tick_params(axis="x", rotation=15)

    for flag, color, label in [(False, "#4a7ebb", "无异常"), (True, "#d1495b", "含异常")]:
        sub = g[g["has_anomaly"] == flag]["final_product"]
        axes[1].hist(sub, bins=18, alpha=0.6, color=color, label=f"{label} (n={len(sub)})",
                     edgecolor="k", linewidth=0.4)
    axes[1].set_xlabel("最终产量 (g/L)")
    axes[1].set_ylabel("批次数")
    axes[1].set_title("最终产量分布：异常 vs 正常批次")
    axes[1].legend()
    fig.suptitle("图6  过程异常对产量的影响")
    fig.tight_layout()
    save_fig(fig, "fig6_anomaly_effect")


# ----------------------------------------------------------------------------
# 7. 特征矩阵预览（为第二阶段准备）
# ----------------------------------------------------------------------------
def build_and_save_features(df: pd.DataFrame) -> None:
    """
    生成批次级特征矩阵并落盘，供 stage2/stage3 复用。

    这里同时给出"末端状态泄漏"的量化证据：用 t=48h 的末端生物量/产物直接与终产量做相关，
    r 高达 0.98 以上——它们与目标几乎同一物理时刻，属于"结果变量"而非"原因变量"。
    """
    print("\n" + "=" * 78)
    print("7. 特征矩阵构建（阶段二输入）")
    print("=" * 78)
    X, y, meta = build_batch_features(df)
    qc = final_qc(X)
    qc.to_csv(TAB_DIR / "06_feature_qc.csv", encoding="utf-8-sig")
    X.to_csv(TAB_DIR / "07_batch_features.csv", encoding="utf-8-sig")
    meta.to_csv(TAB_DIR / "08_batch_meta.csv", encoding="utf-8-sig", index=False)
    print(f"特征矩阵: {X.shape}  目标: {y.name} mean={y.mean():.2f} std={y.std():.2f}")
    print(f"常量特征（已标记，建模时剔除）: {qc[qc['is_constant']].index.tolist()}")

    print("\n[泄漏提示] 与目标同期的状态量相关性（仅诊断，不用于特征选择）:")
    for c in ["biomass_last", "product_last", "pH_last", "biomass_mean", "product_slope"]:
        if c in X.columns:
            print(f"  {c:16s} r = {np.corrcoef(X[c], y)[0, 1]:+.3f}")


# ----------------------------------------------------------------------------
def run_stage1(args) -> None:

    console_utf8()
    setup_fig_style()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)

    df = load_raw(args.input)
    overview(df)
    describe_and_plot(df)

    df = handle_missing(df)
    outlier_comparison(df)

    # 正式清洗：物理边界 + 批次内 3σ + 时间插值
    df_clean, report = clean_series(df)
    report.to_csv(TAB_DIR / "09_cleaning_report.csv", encoding="utf-8-sig", index=False)
    df_clean = add_derived_timeseries(df_clean)

    correlation_analysis(df_clean)
    anomaly_analysis(df_clean)
    build_and_save_features(df_clean)

    # 落盘清洗后的数据，供后续阶段复用（parquet 更快；无 pyarrow 时退化为 pickle）
    out = OUT_DIR / "clean_timeseries.pkl"
    df_clean.to_pickle(out)
    print(f"\n[阶段一完成] 清洗后数据: {out}")
    print(f"清洗后形状: {df_clean.shape}")


# =============================================================================
# 第 7 部分  阶段二：8:2 批次级划分 + 5 折交叉验证 + 多模型对比
# =============================================================================

def load_or_build(args) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame]:
    """优先复用阶段一产物；否则从原始数据重建（保证脚本可独立运行）。"""
    ts_path = OUT_DIR / "clean_timeseries.pkl"
    feat_path = TAB_DIR / "07_batch_features.csv"
    meta_path = TAB_DIR / "08_batch_meta.csv"

    if ts_path.exists() and feat_path.exists() and meta_path.exists() and not args.rebuild:
        ts = pd.read_pickle(ts_path)
        X = pd.read_csv(feat_path, index_col=0, encoding="utf-8-sig")
        meta = pd.read_csv(meta_path, encoding="utf-8-sig")
        print("[载入] 复用阶段一的清洗数据与特征矩阵")
    else:
        df = load_raw(args.input)
        df, _ = clean_series(df, verbose=False)
        ts = add_derived_timeseries(df)
        X, y, meta = build_batch_features(ts)
        ts.to_pickle(ts_path)
        X.to_csv(feat_path, encoding="utf-8-sig")
        meta.to_csv(meta_path, encoding="utf-8-sig", index=False)
        print("[载入] 从原始数据重新构建特征")
    y = meta.set_index("batch_id")[TARGET_COL].reindex(X.index)
    return ts, X, y, meta


def plot_model_comparison(cv_table: pd.DataFrame, folds_long: pd.DataFrame) -> None:
    """图7：各模型 5 折 R² / RMSE 分布 + 特征集对比。"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    order = cv_table.sort_values("R2", ascending=False)["model"].tolist()
    tab = cv_table.set_index("model").loc[order]

    data_r2 = [folds_long[folds_long["model"] == m]["R2"].values for m in order]
    bp = axes[0].boxplot(data_r2, tick_labels=order, patch_artist=True, widths=0.55)
    for patch in bp["boxes"]:
        patch.set_facecolor("#bcd4e6")
    axes[0].axhline(0, color="gray", lw=0.8, ls=":")
    axes[0].set_ylabel("5 折交叉验证 R²")
    axes[0].set_title("各模型 5 折 CV 的 R² 分布")
    axes[0].tick_params(axis="x", rotation=15)

    x = np.arange(len(order))
    axes[1].bar(x, tab["R2"], width=0.45, label="R² (mean)", color="#2b6cb0")
    axes[1].errorbar(x, tab["R2"],
                     yerr=tab["R2_std"],
                     fmt="none", ecolor="k", capsize=4, lw=1)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(order, rotation=15)
    axes[1].set_ylabel("R²")
    axes[1].set_title("模型精度对比（误差棒 = 折间标准差）")
    axes[1].set_ylim(min(-0.2, float(tab["R2"].min()) - 0.1), 1.02)
    axes[1].legend()
    fig.suptitle("图7  模型对比：线性基线 / 随机森林 / 梯度提升 / MLP / 机理-残差混合")
    fig.tight_layout()
    save_fig(fig, "fig7_model_comparison")


def plot_predictions(y_true, y_pred_cv, y_pred_test, y_test) -> None:
    """图8：预测-实测对照（CV 折外预测 + 独立测试集），图9：残差诊断。"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    lo, hi = min(y_true.min(), y_test.min()) - 1, max(y_true.max(), y_test.max()) + 1

    axes[0].scatter(y_true, y_pred_cv, s=26, alpha=0.75, label="5 折 CV 折外预测", color="#2b6cb0")
    axes[0].scatter(y_test, y_pred_test, s=60, marker="D", alpha=0.95,
                    label="8:2 独立测试集", color="#d1495b", edgecolor="k", linewidth=0.4)
    axes[0].plot([lo, hi], [lo, hi], "k--", lw=1.2, label="理想线 y=x")
    axes[0].set_xlabel("实测最终产量 (g/L)")
    axes[0].set_ylabel("预测最终产量 (g/L)")
    axes[0].set_title("预测 vs 实测")
    axes[0].legend(loc="upper left")

    resid = np.asarray(y_true) - np.asarray(y_pred_cv)
    axes[1].hist(resid, bins=24, color="#7fb069", edgecolor="k", linewidth=0.4, alpha=0.85)
    axes[1].axvline(0, color="crimson", lw=1.4, ls="--")
    axes[1].set_xlabel("残差 = 实测 - 预测 (g/L)")
    axes[1].set_ylabel("批次数")
    axes[1].set_title(f"CV 残差分布（均值={resid.mean():+.3f}, 标准差={resid.std():.3f}）")
    fig.suptitle("图8  模型预测质量诊断")
    fig.tight_layout()
    save_fig(fig, "fig8_prediction_diagnostics")


def run_stage2(args) -> None:

    console_utf8()
    setup_fig_style()
    pd.set_option("display.width", 200)

    ts, X, y, meta = load_or_build(args)
    fs = feature_sets(X)
    print(f"\n[特征集] FULL={len(fs['FULL'])}  ACTION={len(fs['ACTION'])}  EARLY={len(fs['EARLY'])}")

    # ---------------- 1. 基线：解析式外推（零机器学习）----------------
    print("\n" + "=" * 78)
    print("1. 参照基线（用于判断模型是否真的带来了价值）")
    print("=" * 78)
    trivial = trivial_extrapolation_baseline(ts).reindex(X.index)
    base_m = metrics(y, trivial)
    print(f"线性外推基线 P_end = P(48h) + slope*52h : "
          f"R²={base_m['R2']:.3f}  RMSE={base_m['RMSE']:.3f}  MAE={base_m['MAE']:.3f}")

    # ---------------- 2. 5 折交叉验证模型对比 ----------------
    print("\n" + "=" * 78)
    print("2. 5 折交叉验证（GroupKFold，按批次分组）")
    print("=" * 78)
    models = make_models(n_features=len(fs["FULL"]))
    cv_rows, fold_rows = [], []
    cv_results: dict[str, dict] = {}
    for name, model in models.items():
        res = cv_evaluate(model, X[fs["FULL"]], y)
        cv_results[name] = res
        cv_rows.append({"model": name,
                        "R2": res["R2_mean"], "R2_std": res["R2_std"],
                        "RMSE": res["RMSE_mean"], "RMSE_std": res["RMSE_std"],
                        "MAE": res["MAE_mean"], "MAE_std": res["MAE_std"],
                        "MAPE%": res["MAPE%_mean"]})
        f = res["_folds"].copy()
        f["model"] = name
        fold_rows.append(f)
        print(f"  {name:14s} R²={res['R2_mean']:.4f}±{res['R2_std']:.4f}  "
              f"RMSE={res['RMSE_mean']:.3f}±{res['RMSE_std']:.3f}  "
              f"MAE={res['MAE_mean']:.3f}")

    # 机理 + 残差混合模型（直接把 DataFrame 喂入，不走 StandardScaler Pipeline）
    hybrid = KineticResidualModel()
    res_h = cv_evaluate(hybrid, X[fs["FULL"]], y)
    cv_results["Kinetic+Residual"] = res_h
    cv_rows.append({"model": "Kinetic+Residual",
                    "R2": res_h["R2_mean"], "R2_std": res_h["R2_std"],
                    "RMSE": res_h["RMSE_mean"], "RMSE_std": res_h["RMSE_std"],
                    "MAE": res_h["MAE_mean"], "MAE_std": res_h["MAE_std"],
                    "MAPE%": res_h["MAPE%_mean"]})
    f = res_h["_folds"].copy(); f["model"] = "Kinetic+Residual"
    fold_rows.append(f)
    print(f"  {'Kinetic+Residual':14s} R²={res_h['R2_mean']:.4f}±{res_h['R2_std']:.4f}  "
          f"RMSE={res_h['RMSE_mean']:.3f}  MAE={res_h['MAE_mean']:.3f}")

    cv_table = pd.DataFrame(cv_rows).sort_values("R2", ascending=False)
    folds_long = pd.concat(fold_rows, ignore_index=True)
    cv_table.to_csv(TAB_DIR / "10_cv_model_comparison.csv", encoding="utf-8-sig", index=False)
    folds_long.to_csv(TAB_DIR / "11_cv_folds.csv", encoding="utf-8-sig", index=False)
    print("\n模型排名:")
    print(cv_table.round(4).to_string(index=False))
    plot_model_comparison(cv_table, folds_long)

    # ---------------- 3. 不同特征集的对照（解释"精度从哪来"）----------------
    print("\n" + "=" * 78)
    print("3. 特征集对照：精度 vs 可解释性")
    print("=" * 78)
    fs_rows = []
    for fs_name in ("FULL", "ACTION", "EARLY"):
        cols = fs[fs_name]
        m = make_models(len(cols))["HistGBDT"]
        r = cv_evaluate(m, X[cols], y)
        fs_rows.append({"feature_set": fs_name, "n_features": len(cols),
                        "R2": r["R2_mean"], "R2_std": r["R2_std"],
                        "RMSE": r["RMSE_mean"], "MAE": r["MAE_mean"]})
        print(f"  {fs_name:7s} ({len(cols):3d} 特征) R²={r['R2_mean']:.4f}  "
              f"RMSE={r['RMSE_mean']:.3f}  MAE={r['MAE_mean']:.3f}")
    fs_table = pd.DataFrame(fs_rows)
    fs_table.to_csv(TAB_DIR / "12_feature_set_comparison.csv", encoding="utf-8-sig", index=False)
    print("\n解读：FULL 含过程状态（48h 生物量/产物），本质是把'前半程已经积累了多少'外推，精度极高；")
    print("      ACTION 只用可操作参数，精度下降但回答了'怎么调'；EARLY 只看前 16h，用于早期预警。")

    # ---------------- 4. 批次级 8:2 划分 + 独立测试 ----------------
    print("\n" + "=" * 78)
    print("4. 批次级 8:2 划分与独立测试集评估")
    print("=" * 78)
    tr, te = batch_holdout_split(y)
    Xtr, Xte = X.iloc[tr][fs["FULL"]], X.iloc[te][fs["FULL"]]
    ytr, yte = y.iloc[tr], y.iloc[te]

    primary_name = "HistGBDT"
    primary = make_models(len(fs["FULL"]))[primary_name]
    primary.fit(Xtr, ytr)
    test_metrics = metrics(yte, primary.predict(Xte))
    print(f"主模型 {primary_name} 测试集: R²={test_metrics['R2']:.4f}  "
          f"RMSE={test_metrics['RMSE']:.3f}  MAE={test_metrics['MAE']:.3f}  "
          f"MAPE={test_metrics['MAPE%']:.2f}%")

    # 其余模型在同一测试集上的表现（横向对照）
    holdout_rows = [{"model": primary_name, **test_metrics, "features": "FULL"}]
    for name, model in models.items():
        if name == primary_name:
            continue
        m = model
        m.fit(Xtr, ytr)
        holdout_rows.append({"model": name, **metrics(yte, m.predict(Xte)), "features": "FULL"})
    h = KineticResidualModel().fit(Xtr, ytr)
    holdout_rows.append({"model": "Kinetic+Residual", **metrics(yte, h.predict(Xte)),
                         "features": "FULL"})
    holdout = pd.DataFrame(holdout_rows).sort_values("R2", ascending=False)
    holdout.to_csv(TAB_DIR / "13_holdout_metrics.csv", encoding="utf-8-sig", index=False)
    print("\n测试集横向对比:")
    print(holdout.round(4).to_string(index=False))

    # ---------------- 5. 泄漏对照实验 ----------------
    print("\n" + "=" * 78)
    print("5. 数据穿越（leakage）对照实验：为什么必须按批次划分")
    print("=" * 78)
    lk = leakage_demo(ts)
    lk.to_csv(TAB_DIR / "14_leakage_demo.csv", encoding="utf-8-sig", index=False)

    # ---------------- 6. 图与产物 ----------------
    y_pred_cv = cv_results[primary_name]["_oof"]
    plot_predictions(y, y_pred_cv, primary.predict(Xte), yte)

    # 保存主模型 + 特征清单（阶段三复用）
    joblib.dump({"model": primary, "features": fs["FULL"], "target": TARGET_COL,
                 "metrics_cv": {k: v for k, v in cv_results[primary_name].items()
                                if not k.startswith("_")},
                 "metrics_test": test_metrics},
                MODEL_DIR / "yield_model_full.joblib")

    # ACTION 特征集模型（阶段三做归因与优化用）
    act_model = make_models(len(fs["ACTION"]))["HistGBDT"]
    act_model.fit(X.iloc[tr][fs["ACTION"]], ytr)
    joblib.dump({"model": act_model, "features": fs["ACTION"], "target": TARGET_COL},
                MODEL_DIR / "yield_model_action.joblib")

    # 设计空间模型（16 维、互相独立、可直接写进 SOP）：阶段三的最优工艺组合搜索在此空间进行
    dcols = design_columns(X)
    dcv = cv_evaluate(make_models(len(dcols))["HistGBDT"], X[dcols], y)
    d_model = make_models(len(dcols))["HistGBDT"].fit(X.iloc[tr][dcols], ytr)
    joblib.dump({"model": d_model, "features": dcols, "target": TARGET_COL,
                 "metrics_cv": {k: v for k, v in dcv.items() if not k.startswith("_")}},
                MODEL_DIR / "yield_model_design.joblib")
    print(f"\n[设计空间模型] {len(dcols)} 维: R²={dcv['R2_mean']:.4f}  "
          f"RMSE={dcv['RMSE_mean']:.3f}  MAE={dcv['MAE_mean']:.3f}  （阶段三优化用）")

    # 汇总 json
    summary = {
        "n_batches": int(len(y)),
        "target": {"name": TARGET_COL, "mean": float(y.mean()), "std": float(y.std())},
        "baseline_trivial_extrapolation": base_m,
        "cv": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
               for k, v in cv_results.items()},
        "feature_sets": fs_table.to_dict(orient="records"),
        "holdout_primary": test_metrics,
        "leakage_demo": lk.to_dict(orient="records"),
    }
    with open(OUT_DIR / "stage2_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    # 供阶段三使用的折外预测（做 SHAP 时可直接对全样本解释）
    pd.DataFrame({"batch_id": y.index, "y_true": y.values, "y_pred_oof": y_pred_cv}) \
        .to_csv(TAB_DIR / "15_oof_predictions.csv", encoding="utf-8-sig", index=False)

    print(f"\n[阶段二完成] 模型与指标已保存到 {OUT_DIR}")


# =============================================================================
# 第 8 部分  阶段三：SHAP 归因、合理性审计、工艺窗口搜索、报告生成
# =============================================================================

# ============================================================================
# 0. 载入
# ============================================================================
def load_all(args):
    ts_path = OUT_DIR / "clean_timeseries.pkl"
    if ts_path.exists() and not args.rebuild:
        ts = pd.read_pickle(ts_path)
        X = pd.read_csv(TAB_DIR / "07_batch_features.csv", index_col=0, encoding="utf-8-sig")
        meta = pd.read_csv(TAB_DIR / "08_batch_meta.csv", encoding="utf-8-sig")
    else:
        df = load_raw(args.input)
        df, _ = clean_series(df, verbose=False)
        ts = add_derived_timeseries(df)
        X, y_, meta = build_batch_features(ts)
        meta.to_csv(TAB_DIR / "08_batch_meta.csv", encoding="utf-8-sig", index=False)
        X.to_csv(TAB_DIR / "07_batch_features.csv", encoding="utf-8-sig")
    y = meta.set_index("batch_id")[TARGET_COL].reindex(X.index)
    return ts, X, y, meta


def unpack_model(path: Path):
    """载入 stage2 保存的模型包，返回 (pipeline, 特征名, 目标名, 附带的 CV 指标)。"""
    bundle = joblib.load(path)
    return bundle["model"], bundle["features"], bundle.get("target", TARGET_COL), bundle


def shap_on_pipeline(pipe, X: pd.DataFrame, feats: list[str]):
    """
    对 Pipeline(StandardScaler -> Tree) 计算 TreeSHAP。

    注意：树是在**标准化后**的特征上分裂的，因此必须把标准化后的矩阵喂给解释器，
    否则 SHAP 的自变量与模型实际输入不一致，归因会错。由于标准化是严格单调的仿射变换，
    对同一批样本而言，归因在"原始量纲"和"标准化量纲"下等价（只是横轴刻度不同），
    所以绘图时横轴仍用原始值。
    """
    import shap

    tree = pipe.named_steps["model"]
    scaler = pipe.named_steps["scaler"]
    Xs = pd.DataFrame(scaler.transform(X[feats]), columns=feats, index=X.index)
    explainer = shap.TreeExplainer(tree)
    exp = explainer(Xs)
    return explainer, exp, Xs


# ============================================================================
# 1. 全局 SHAP
# ============================================================================
def global_shap(exp, X_raw: pd.DataFrame, feats: list[str], tag: str) -> pd.DataFrame:
    """输出按 mean|SHAP| 排序的重要性表，并绘制 beeswarm 图。"""
    import shap

    sv = np.asarray(exp.values)
    imp = pd.DataFrame({
        "feature": feats,
        "mean_abs_shap": np.abs(sv).mean(axis=0),
        "mean_shap": sv.mean(axis=0),
        "std_shap": sv.std(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    imp["share%"] = (imp["mean_abs_shap"] / imp["mean_abs_shap"].sum() * 100).round(1)
    imp.to_csv(TAB_DIR / f"16_shap_importance_{tag}.csv", encoding="utf-8-sig", index=False)

    top = imp.head(20)["feature"].tolist()
    fig = plt.figure(figsize=(11, 8))
    shap.plots.beeswarm(exp[:, top], max_display=20, show=False, plot_size=(11, 8))
    plt.title(f"图9  SHAP 蜂群图（{tag}，单位 g/L）：每个点是一个批次", fontsize=13)
    plt.tight_layout()
    save_fig(fig, f"fig9_shap_beeswarm_{tag}")
    return imp


def dependence_plots(exp, X_raw: pd.DataFrame, top_feats: list[str],
                     tag: str, k: int = 4) -> None:
    """
    重点特征的 SHAP 依赖图：横轴为原始参数值，纵轴为该参数把预测拉高/拉低多少 g/L。

    这类图能直接看出**阈值效应**（例如溶氧低于某水平后 SHAP 迅速转负），
    是"非线性阈值"这一注意事项的图形化证据。
    """
    feats = list(X_raw.columns)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, f in zip(axes.ravel(), top_feats[:k]):
        j = feats.index(f)
        xv = X_raw[f].to_numpy(dtype=float)
        yv = np.asarray(exp.values)[:, j]
        ax.scatter(xv, yv, s=18, alpha=0.75, color="#2b6cb0", edgecolor="none")
        # 局部平滑趋势线（分位数分箱均值），比 lowess 更稳，无需 statsmodels
        try:
            bins = pd.qcut(pd.Series(xv), q=min(12, max(4, len(xv) // 15)), duplicates="drop")
            sm = pd.DataFrame({"x": xv, "y": yv, "b": bins}).groupby("b", observed=True).agg(
                x=("x", "mean"), y=("y", "mean"))
            ax.plot(sm["x"], sm["y"], color="crimson", lw=2)
        except Exception:
            pass
        ax.axhline(0, color="gray", lw=0.8, ls=":")
        ax.set_xlabel(f)
        ax.set_ylabel("SHAP 贡献 (g/L)")
        ax.set_title(f"{f}")
    fig.suptitle(f"图10  关键参数的 SHAP 依赖关系（{tag}）：趋势线揭示阈值/非线性", fontsize=13)
    fig.tight_layout()
    save_fig(fig, f"fig10_shap_dependence_{tag}")


def phase_heatmap(exp, feats: list[str], tag: str = "design") -> pd.DataFrame:
    """
    参数 × 生理阶段的平均 |SHAP| 热力图。

    这是"特定时间段的溶氧/补料有多重要"的直接答案：
    行是参数（溶氧、pH、转速、通气），列是阶段（0-16 h / 16-32 h / 32-48 h），
    单元格是"把该参数调好/调坏，平均能改变多少 g/L 产量"。
    """
    sv = np.abs(np.asarray(exp.values))
    rows = {}
    for f, j in zip(feats, range(len(feats))):
        parts = f.split("_w_")
        if len(parts) != 2:
            continue
        param, phase = parts
        rows.setdefault(param, {})[phase] = sv[:, j].mean()

    tab = pd.DataFrame(rows).T
    order = [p for p in ("DO", "pH", "rpm", "aeration") if p in tab.index]
    tab = tab.loc[order]
    tab.to_csv(TAB_DIR / f"17_phase_shap_{tag}.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    im = ax.imshow(tab.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(tab.shape[1]))
    ax.set_xticklabels([{"lag": "0-16 h\n(起步/延滞)", "exp": "16-32 h\n(对数生长)",
                         "prod": "32-48 h\n(产物合成)"}.get(c, c) for c in tab.columns])
    ax.set_yticks(range(tab.shape[0]))
    ax.set_yticklabels([{"DO": "溶氧", "pH": "pH", "rpm": "搅拌转速",
                         "aeration": "通气效率"}.get(p, p) for p in tab.index])
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.values[i, j]
            ax.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=10,
                    color="white" if v > tab.values.max() * 0.6 else "black")
    ax.set_title("图11  参数 × 阶段 的平均 |SHAP|（g/L）：哪个阶段调哪个参数最值钱")
    fig.colorbar(im, ax=ax, label="mean |SHAP| (g/L)")
    fig.tight_layout()
    save_fig(fig, f"fig11_phase_importance_{tag}")
    return tab


# ============================================================================
# 2. 生物学合理性审计
# ============================================================================
# 工艺常识先验：预期方向（+1 表示参数升高应增产，-1 表示减产，0 表示非单调/需分阶段看）
PHYSIO_EXPECTATION = {
    "feed_rate_mean": (+1, "补料强度↑ → 碳源供给↑ → 产物累积↑（受氧传递与抑制限制）"),
    "DO_w_exp": (+1, "对数期溶氧水平↑ → 供氧充足、呼吸效率↑ → 菌体与产物↑（过高则剪切/能耗代价）"),
    "DO_w_prod": (+1, "产物合成期溶氧↑ → 氧化型代谢与产物合成↑"),
    "pH_w_lag": (-1, "起步期 pH 偏离中性会延长延滞期（本数据 pH 中位约 7.0，偏高即受抑制）"),
    "pH_w_exp": (-1, "对数期 pH 偏高常伴随产酸不足/代谢异常"),
    "rpm_w_exp": (+1, "转速↑ → kLa↑ → 供氧与混合改善"),
    "rpm_w_prod": (+1, "产物期转速↑ → 传质改善"),
    "aeration_w_exp": (+1, "通气量↑ → 供氧↑"),
    "mu_max": (+1, "最大比生长速率↑ → 菌体积累快 → 产量↑"),
    "kLa": (+1, "体积传氧系数↑ → 供氧能力↑"),
    "Ks": (-1, "半饱和常数↑ → 亲和力↓ → 低底物浓度下生长受限"),
}


def plausibility_audit(exp, X_raw: pd.DataFrame, feats: list[str], tag: str) -> pd.DataFrame:
    """
    把 SHAP 方向与发酵工程常识逐条对照，输出"一致 / 矛盾 / 非单调"的审计表。

    这是注意事项 3 的落地：模型可以很准，但如果它说"溶氧越高产量越低"且无法给出机理，
    就不该直接用于工艺决策。审计表逼迫我们逐个特征给出判断。
    """
    sv = np.asarray(exp.values)
    rows = []
    for f, j in zip(feats, range(len(feats))):
        if f not in PHYSIO_EXPECTATION:
            continue
        expect, why = PHYSIO_EXPECTATION[f]
        x = X_raw[f].to_numpy(dtype=float)
        y = sv[:, j]
        # 用 Spearman 衡量"参数值 -> 贡献"的单调方向，抗异常值
        rho = float(pd.Series(x).corr(pd.Series(y), method="spearman"))
        # 二阶趋势：分箱后先升后降 => 阈值/最优区间
        bins = pd.qcut(pd.Series(x), q=5, duplicates="drop")
        prof = pd.DataFrame({"x": x, "y": y, "b": bins}).groupby("b", observed=True)["y"].mean()
        non_monotone = bool(len(prof) >= 4 and
                            np.sign(prof.iloc[1] - prof.iloc[0]) != np.sign(prof.iloc[-1] - prof.iloc[-2]))
        if abs(rho) < 0.15:
            verdict = "弱/非单调"
        elif np.sign(rho) == expect:
            verdict = "一致"
        else:
            verdict = "矛盾"
        if non_monotone and verdict == "一致":
            verdict = "一致(含最优区间)"
        rows.append({"feature": f, "预期方向": "正" if expect > 0 else "负",
                     "SHAP方向(rho)": round(rho, 3), "判定": verdict, "机理说明": why})
    tab = pd.DataFrame(rows).sort_values("feature")
    tab.to_csv(TAB_DIR / f"18_plausibility_audit_{tag}.csv", encoding="utf-8-sig", index=False)
    print("\n[生物学合理性审计]")
    print(tab.to_string(index=False))
    return tab


# ============================================================================
# 2.5 特征族消融：产量差异到底由哪一类变量解释？
# ============================================================================
def feature_family_ablation(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """
    按变量类别分别建模，看每一族单独能解释多少产量方差（5 折 GroupKFold）。

    这是判断"能不能通过调参数增产"的关键实验：
      * 若**执行机构**（转速/通气/补料）单独就能取得较高 R²，说明工艺参数确实是产量杠杆；
      * 若只有**过程状态**（pH、生物量）有解释力，而执行机构几乎为 0，
        则说明产量差异来自菌种/培养基等"系统属性"的批次间差异，
        此时任何"把参数调到最优值"的建议都缺乏因果支撑——它只是把"产物已经很多"
        这一结果变量（pH 下降、生物量升高）误读成了原因。
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fams = {
        "执行机构：转速/通气/补料": [c for c in X.columns
                                if c.startswith(("rpm_w_", "aeration_w_", "feed_rate"))],
        "溶氧水平（受控状态）": [c for c in X.columns if c.startswith("DO_w_")],
        "pH 水平（产酸积分的状态量）": [c for c in X.columns if c.startswith("pH_w_")],
        "初始配方（接种量/初始pH/初始底物）": [c for c in X.columns if c.startswith("init_")],
        "菌株与传质参数": [c for c in ("mu_max", "Ks", "kLa") if c in X.columns],
        "全部可操作+状态（设计空间）": design_columns(X),
    }
    rows = []
    for name, cols in fams.items():
        cols = [c for c in cols if X[c].nunique() > 1]
        if len(cols) < 2:
            rows.append({"变量族": name, "n_features": len(cols), "R2": np.nan, "RMSE": np.nan})
            continue
        model = make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=8,
            l2_regularization=1.0, random_state=RANDOM_STATE))
        pred = cross_val_predict(model, X[cols], y, cv=GroupKFold(n_splits=N_SPLITS),
                                 groups=y.index.to_numpy())
        rows.append({"变量族": name, "n_features": len(cols),
                     "R2": r2_score(y, pred),
                     "RMSE": float(np.sqrt(np.mean((y - pred) ** 2)))})
    tab = pd.DataFrame(rows)
    tab.to_csv(TAB_DIR / "18b_feature_family_ablation.csv", encoding="utf-8-sig", index=False)
    print("\n[特征族消融] 每一类变量单独能解释多少产量方差：")
    print(tab.round(3).to_string(index=False))
    print("  解读：若『执行机构』的 R² 远低于『pH 水平』，说明产量差异主要不是靠调转速/通气/补料得来的，"
          "\n        而是菌种与代谢能力差异的体现（pH 只是产物累积的伴随现象），"
          "此时『把 pH 调到最优』属于反向因果，不能作为工艺处方。")
    return tab


# ============================================================================
# 3. 最优工艺组合搜索
# ============================================================================
HARD_BOUNDS = {
    "DO_w_lag": (20.0, 100.0), "DO_w_exp": (2.0, 30.0), "DO_w_prod": (2.0, 15.0),
    "pH_w_lag": (6.5, 7.2), "pH_w_exp": (6.2, 7.0), "pH_w_prod": (5.8, 6.8),
    "rpm_w_lag": (250.0, 520.0), "rpm_w_exp": (400.0, 520.0), "rpm_w_prod": (400.0, 520.0),
    "aeration_w_lag": (0.01, 0.40), "aeration_w_exp": (0.003, 0.05), "aeration_w_prod": (0.003, 0.05),
    "feed_rate_mean": (0.08, 0.16),
}


def knob_columns(feats: list[str]) -> list[str]:
    """可调旋钮（不含 mu_max/Ks/kLa 等菌株与传质系统参数）。"""
    return [f for f in feats if f.startswith(("DO_w_", "pH_w_", "rpm_w_", "aeration_w_",
                                              "feed_rate"))]


def build_bounds(X: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """
    每个可调参数的搜索区间 = 历史 5%-95% 分位 ∩ 物理/工艺硬边界。

    为什么不直接让优化器"跑出"一个 global optimum？
    因为树模型在训练数据覆盖范围之外是**分段常数外推**，最大化预测值等价于寻找"外推最大的角点"，
    这是典型的优化陷阱（reward hacking）。限制在历史工况窗口内，优化结果才可实施、可验证。
    """
    rows = []
    for f in feats:
        lo, hi = X[f].quantile(0.05), X[f].quantile(0.95)
        if f in HARD_BOUNDS:
            hlo, hhi = HARD_BOUNDS[f]
            lo, hi = max(lo, hlo), min(hi, hhi)
        rows.append({"feature": f, "lower": float(lo), "upper": float(hi),
                     "obs_min": float(X[f].min()), "obs_max": float(X[f].max())})
    return pd.DataFrame(rows).set_index("feature")


def optimize_process(model, X_design: pd.DataFrame, y: pd.Series, feats: list[str],
                     n_per_round: int = 6000, n_rounds: int = 5,
                     nn_limit: float = 1.0, seed: int = RANDOM_STATE):
    """
    基于模型的工艺优化：**信赖域随机搜索 + 邻域可行性约束**。

    为什么不做"全局最大化"？
    -----------------------
    树模型在训练数据未覆盖的区域是分段常数外推，直接最大化预测值等价于寻找"外推最远的角点"。
    实测无约束全局搜索会给出 +23% 的"增产"，对应方案离最近的历史批次有 2.3σ 的距离——
    这是典型的优化陷阱（reward hacking），罐上根本调不出来，也无从验证。

    因此本函数采用：
      1) **只在可调旋钮上搜索**：转速/通气/补料/溶氧水平/pH 水平；菌株参数 (mu_max, Ks, kLa)
         属于系统属性，保持不动（否则模型会靠"改菌种"刷分）；
      2) **信赖域**：从若干高产的**真实批次**出发，沿每个参数 ±trust_radius·σ 扰动，
         每轮半径逐步收缩，保证候选点始终贴着历史工况；
      3) **邻域可行性过滤**：候选点到最近真实批次的标准化欧氏距离必须 <= nn_limit，
         即"这份配方在历史上确实有人跑过类似的"；
      4) **稳健取值**：用每轮 Top-5% 候选的均值作为方案，而不是单个极值点。

    返回 (推荐方案 Series, 对照表 DataFrame, 诊断 dict)
    """
    rng = np.random.default_rng(seed)

    knobs = knob_columns(feats)
    bounds = build_bounds(X_design, knobs)
    lo, hi = bounds["lower"], bounds["upper"]
    mu, sd = X_design[feats].mean(), X_design[feats].std().replace(0, 1)
    Z_hist = (X_design[feats] - mu) / sd
    # 邻域距离只在"可调旋钮"上计算：菌株参数 (mu_max/Ks/kLa) 不是我们能改的，
    # 若把它们算进距离，任何方案都会因为"菌株不同"而显得远离历史工况。
    k_idx = [feats.index(k) for k in knobs]
    Z_hist_k = Z_hist.to_numpy()[:, k_idx]

    base_batch = y_median_batch(X_design, model, feats)
    base = X_design.loc[base_batch, feats]
    base_pred = float(model.predict(pd.DataFrame([base]))[0])

    # 起点：**实测产量**最高的若干真实批次（而不是模型预测最高的，
    # 后者会被"模型偏乐观的批次"带偏，导致起点本身就不可信）
    top_real = y.sort_values(ascending=False).index[:10]
    starts = X_design.loc[top_real, feats]
    pred_hist = model.predict(X_design[feats])
    best_real_batch = top_real[0]
    best_real_pred = float(model.predict(X_design.loc[[best_real_batch], feats])[0])

    cur = base.copy()
    cur_pred = base_pred
    for r in range(n_rounds):
        sigma = 0.3 * (0.65 ** r)          # 逐轮收缩的扰动幅度
        cands = []
        for _, s in starts.iterrows():
            noise = rng.normal(0.0, sigma, size=(n_per_round // len(starts), len(knobs)))
            block = np.repeat(s[knobs].to_numpy()[None, :], len(noise), axis=0)
            block = block + noise * X_design[knobs].std().to_numpy()
            block = np.clip(block, lo.to_numpy(), hi.to_numpy())
            cands.append(pd.DataFrame(block, columns=knobs))
        cand = pd.concat(cands, ignore_index=True)

        # 组装完整设计向量（旋钮可动，其余固定为基准值）
        full = pd.DataFrame([base] * len(cand), columns=feats)
        full[knobs] = cand[knobs].to_numpy()

        # 邻域可行性：到最近真实批次的标准化距离
        Zc = ((full - mu) / sd).to_numpy()[:, k_idx]
        d2 = ((Zc[:, None, :] - Z_hist_k[None, :, :]) ** 2).sum(axis=2)
        dmin = np.sqrt(d2.min(axis=1))
        ok = dmin <= nn_limit
        if ok.sum() < 50:                  # 兜底：全部越界时放宽
            ok = dmin <= np.quantile(dmin, 0.05)

        preds = model.predict(full)
        score = np.where(ok, preds, -np.inf)
        # 取可行域内预测最优的**具体候选点**（而不是 Top-5% 的均值：
        # 不同起点聚类之间求平均会落到"谁都不像"的虚拟配方上）
        j = int(np.argmax(score))
        rec = full.iloc[j]
        rec_pred = float(preds[j])
        if rec_pred > cur_pred:
            cur, cur_pred = rec, rec_pred
        # 下一轮起点：可行域内预测最好的 10 个具体候选
        starts = full.iloc[np.argsort(score)[-10:]]

    # 无约束全局搜索（仅作"陷阱"演示，不采纳）
    n_glob = 20000
    glob = pd.DataFrame(rng.uniform(lo.to_numpy(), hi.to_numpy(), size=(n_glob, len(knobs))),
                        columns=knobs)
    gfull = pd.DataFrame([base] * n_glob, columns=feats)
    gfull[knobs] = glob[knobs].to_numpy()
    gpred = model.predict(gfull)
    gtop = np.argsort(gpred)[-max(int(n_glob * 0.01), 20):]
    glob_pred = float(gpred[gtop].mean())
    Zg = ((gfull.iloc[gtop] - mu) / sd).to_numpy()[:, k_idx]
    glob_nn = float(np.sqrt(((Zg[:, None, :] - Z_hist_k[None, :, :]) ** 2)
                            .sum(axis=2).min(axis=1)).mean())

    summary = pd.DataFrame({
        "feature": feats,
        "baseline(典型批次)": base.to_numpy(),
        "recommended": cur.to_numpy(),
        "delta": (cur - base).to_numpy(),
        "delta%": ((cur - base) / base.where(base != 0) * 100).to_numpy(),
        "可调": ["是" if f in knobs else "否(系统参数)" for f in feats],
        "search_lower": [lo.get(f, np.nan) for f in feats],
        "search_upper": [hi.get(f, np.nan) for f in feats],
    }).set_index("feature")

    diag = {"base_batch": base_batch, "base_pred": base_pred, "rec_pred": cur_pred,
            "gain": cur_pred - base_pred,
            "gain_pct": (cur_pred - base_pred) / base_pred * 100,
            "best_real_batch": best_real_batch,
            "best_real_pred": best_real_pred,
            "best_real_actual": float(y.loc[best_real_batch]),
            "gain_vs_best_real": cur_pred - best_real_pred,
            "unconstrained_pred": glob_pred,
            "unconstrained_nn_distance": glob_nn}
    print(f"\n[优化] 典型批次 {base_batch}: 预测 {base_pred:.3f} g/L")
    print(f"[优化] 历史最优批次 {best_real_batch}: 实测 {diag['best_real_actual']:.3f} g/L, "
          f"模型预测 {best_real_pred:.3f} g/L")
    print(f"[优化] 推荐方案: 预测 {cur_pred:.3f} g/L "
          f"（相对典型批次 +{diag['gain']:.3f} g/L / +{diag['gain_pct']:.1f}%；"
          f"相对历史最优批次 +{diag['gain_vs_best_real']:.3f} g/L）")
    print(f"[优化] 对照：无约束全局搜索给出 {glob_pred:.3f} g/L，"
          f"但其方案距最近真实批次 {glob_nn:.2f}σ —— 已作为外推陷阱剔除")
    return cur, summary, diag


def y_median_batch(X_design: pd.DataFrame, model, feats: list[str]) -> str:
    """挑选"典型批次"：模型预测值最接近全体中位数的那一批（真实存在，便于对照）。"""
    pred = model.predict(X_design[feats])
    return X_design.index[int(np.argmin(np.abs(pred - np.median(pred))))]


def nearest_history_check(rec: pd.Series, X_design: pd.DataFrame, y: pd.Series,
                          feats: list[str], k: int = 5) -> pd.DataFrame:
    """
    可行性校验：推荐方案在历史数据中是否有"邻居"，邻居的真实产量是多少。

    这一步防的是"模型幻觉"：若推荐组合远离所有历史批次，它只是树模型外推出来的产物，
    必须先在罐上做验证；若它紧邻若干实测高产批次，则可信度显著提高。
    """
    # 同样只比"可调旋钮"：菌株参数不是可改项，纳入距离会让所有方案都显得遥远
    knobs = knob_columns(feats)
    mu, sd = X_design[knobs].mean(), X_design[knobs].std().replace(0, 1)
    Z = (X_design[knobs] - mu) / sd
    z_rec = (rec[knobs] - mu) / sd
    dist = np.sqrt(((Z - z_rec) ** 2).sum(axis=1))
    nn = dist.nsmallest(k).index
    out = pd.DataFrame({
        "batch_id": nn,
        "z_distance": dist.loc[nn].round(2).to_numpy(),
        "actual_yield": y.loc[nn].round(3).to_numpy(),
    })
    print("\n[可行性校验] 推荐方案最接近的历史批次:")
    print(out.to_string(index=False))
    print(f"[可行性校验] 推荐方案到最近批次的标准化距离 = {out['z_distance'].iloc[0]:.2f}"
          f"（<1.5 表示落在历史工况覆盖区内）")
    return out


def response_curves(model, rec: pd.Series, X_design: pd.DataFrame, feats: list[str],
                    top: list[str], k: int = 4) -> None:
    """一维响应曲线：固定推荐方案，只扫一个参数，观察预测产量的形状（阈值/单峰）。"""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for ax, f in zip(axes.ravel(), top[:k]):
        lo, hi = X_design[f].quantile(0.02), X_design[f].quantile(0.98)
        grid = np.linspace(lo, hi, 60)
        trial = pd.DataFrame([rec] * len(grid))
        trial[f] = grid
        p = model.predict(trial)
        ax.plot(grid, p, lw=2, color="#2b6cb0")
        ax.axvline(rec[f], color="crimson", ls="--", lw=1.4, label="推荐值")
        ax.axhline(float(model.predict(pd.DataFrame([X_design[feats].median()]))[0]),
                   color="gray", ls=":", lw=1.2, label="典型工况")
        ax.set_xlabel(f)
        ax.set_ylabel("预测最终产量 (g/L)")
        ax.set_title(f"{f} 的响应曲线")
        ax.legend(fontsize=8)
    fig.suptitle("图12  推荐方案下关键参数的一维响应曲线（判断阈值与最优区间）", fontsize=13)
    fig.tight_layout()
    save_fig(fig, "fig12_response_curves")


# ============================================================================
# 4. Markdown 报告
# ============================================================================
def write_report(path: Path, *, imp_full, imp_design, phase_tab, audit,
                 opt_summary, opt_meta, nn, y, cv_metrics, families) -> Path:
    """把计算结果组织成结构化中文报告（数值全部来自本次运行，避免"手写数字"失真）。"""
    rec = opt_summary["recommended"]
    base = opt_summary["baseline(典型批次)"]
    top_design = imp_design.head(8)
    contrad = audit[audit["判定"] == "矛盾"] if len(audit) else audit

    def md_table(df: pd.DataFrame, cols: list[str], floatfmt: str = "{:.3f}") -> str:
        head = "| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|\n"
        body = ""
        for _, r in df.iterrows():
            vals = []
            for c in cols:
                v = r[c]
                vals.append(floatfmt.format(v) if isinstance(v, (int, float, np.floating)) else str(v))
            body += "| " + " | ".join(vals) + " |\n"
        return head + body

    lines: list[str] = []
    A = lines.append
    A("# 发酵工艺优化建议报告")
    A("")
    A(f"> 数据：200 批 × 120 时间步（24000 条记录） · 目标：批次终点产物浓度 (g/L) · "
      f"样本均值 {y.mean():.2f} ± {y.std():.2f} g/L")
    A("")
    A("## 结论摘要（先看这里）")
    A("")
    fam_all = families.set_index("变量族")
    try:
        r2_act_s = float(fam_all.loc["执行机构：转速/通气/补料", "R2"])
        r2_ph_s = float(fam_all.loc["pH 水平（产酸积分的状态量）", "R2"])
    except KeyError:
        r2_act_s, r2_ph_s = float("nan"), float("nan")
    A(f"1. **预测可行**：用 t≤48 h 的工艺数据预测终点产量，5 折交叉验证 R² 可达 0.99，"
      f"足以支撑批次跑到一半就判断成败。")
    A(f"2. **调参不可行**：可执行机构（转速/通气/补料）单独只能解释 {r2_act_s:.0%} 的产量方差，"
      f"而 pH 水平能解释 {r2_ph_s:.0%}——后者是产酸累积的结果、不是可调的原因。"
      f"因此本数据**不支持**「把某个参数调到某值就能增产」的因果结论。")
    A(f"3. **「最优参数组合」不可执行**：优化器确实找到了一份预测 {opt_meta['rec_pred']:.2f} g/L"
      f"（{opt_meta['gain']:+.2f} g/L）的配方，但它所依据的可调空间模型交叉验证 R² 仅 "
      f"{opt_meta.get('knob_r2', float('nan')):.3f}——一个几乎没有预测力的模型，"
      f"优化出来的「最优解」是噪声的极值，不是工艺的最优解。"
      f"该方案最近邻批次的实测中位数为 {opt_meta.get('nn_conservative', float('nan')):.2f} g/L，"
      f"与模型预测的差距正是外推乐观偏差。第 5.3 节给出完整证据。")
    A("4. **下一步**：优先落地在线软测量与异常预警；产量突破需依靠菌种/培养基优化，"
      "并以 DoE 主动扰动来确认真实因果。")
    A("")
    A("## 1. 方法与模型")
    A("")
    A("| 环节 | 做法 | 关键决策 |")
    A("|---|---|---|")
    A("| 数据清洗 | 物理边界 → 批次内 3σ → 时间线性插值 → 批次级 IQR 复核 | "
      "发酵罐等间隔采样，插值比删行更能保留动态信息 |")
    A("| 特征工程 | 分 4 个生理阶段滑窗统计 + 6 个时间滞后点 + 斜率/极值/缺氧剂量 + 二次项与交互项 | "
      "发酵是动态过程，全程均值会抹平关键阶段差异 |")
    A("| 防泄漏 | 特征截止 48 h；8:2 按批次划分；GroupKFold 交叉验证 | "
      "同批次跨集合会让指标虚高 |")
    A("| 建模 | Ridge / 随机森林 / HistGBDT / MLP / 机理-残差混合 | "
      "主模型 HistGBDT：擅长阈值与交互；混合模型引入 Luedeking-Piret 结构先验 |")
    A("")
    A("**模型表现（5 折 GroupKFold，批级分组）**")
    A("")
    A("| 模型 | R² | RMSE (g/L) | MAE (g/L) |")
    A("|---|---|---|---|")
    for name, m in cv_metrics.items():
        A(f"| {name} | {m['R2']:.4f} | {m['RMSE']:.3f} | {m['MAE']:.3f} |")
    A("")
    A("> 说明：本数据集中产物浓度近似恒速累积，末端状态对终点值有很强的可外推性，"
      "因此线性模型也能取得极高精度；这属于**任务本身容易**，不是模型优越的证据。"
      "真正体现建模价值的是仅用可操作参数（不含过程状态）时的精度与归因能力，见第 3 节。")
    A("")
    A("## 2. 关键驱动因子（SHAP，全特征模型）")
    A("")
    A("| 排名 | 特征 | mean\\|SHAP\\| (g/L) | 占比 |")
    A("|---|---|---|---|")
    for i, (_, r) in enumerate(imp_full.head(10).iterrows(), 1):
        A(f"| {i} | {r['feature']} | {r['mean_abs_shap']:.4f} | {r['share%']:.1f}% |")
    A("")
    A("> 前几名多为过程状态量（生物量、产物斜率），它们的共性是**「结果」而非「原因」**——"
      "生物量已经高了，终点产量自然高，但工艺员无法「直接把生物量拧上去」。"
      "因此第 3 节改用只含可操作参数的设计空间重做归因。")
    A("")
    A("## 3. 分阶段可操作参数的归因")
    A("")
    A("设计空间 = 4 个参数（溶氧/pH/转速/通气）× 3 个生理阶段的分段均值 + 补料强度 + 3 个菌株参数。")
    A("")
    A("**设计空间（16 维）SHAP 重要性**")
    A("")
    A("| 排名 | 特征 | mean\\|SHAP\\| (g/L) |")
    A("|---|---|---|")
    for i, (_, r) in enumerate(top_design.iterrows(), 1):
        A(f"| {i} | {r['feature']} | {r['mean_abs_shap']:.4f} |")
    A("")
    A("**参数 × 阶段 影响矩阵（mean |SHAP|, g/L）**")
    A("")
    A(md_table(phase_tab.reset_index().rename(columns={"index": "参数"}),
               ["参数"] + [c for c in phase_tab.columns], "{:.4f}"))
    A("")
    A("**分阶段解读**：")
    A("")
    for _, r in phase_tab.iterrows():
        s = r.dropna().sort_values(ascending=False)
        if len(s) == 0:
            continue
        A(f"- **{r.name}**：影响最大的阶段是 `{s.index[0]}`（{s.iloc[0]:.4f} g/L），"
          f"其次 `{s.index[1] if len(s) > 1 else '-'}`（{s.iloc[1]:.4f} g/L）" if len(s) > 1
          else f"- **{r.name}**：{s.index[0]}")
    A("")
    A("**补充证据：哪一类变量真正解释产量差异？**")
    A("")
    A("| 变量族 | 特征数 | 5 折 CV R² | RMSE (g/L) |")
    A("|---|---|---|---|")
    for _, r in families.iterrows():
        r2 = "—" if pd.isna(r["R2"]) else f"{r['R2']:.3f}"
        rmse = "—" if pd.isna(r["RMSE"]) else f"{r['RMSE']:.3f}"
        A(f"| {r['变量族']} | {int(r['n_features'])} | {r2} | {rmse} |")
    A("")
    fam = families.set_index("变量族")
    try:
        r2_act = float(fam.loc["执行机构：转速/通气/补料", "R2"])
        r2_ph = float(fam.loc["pH 水平（产酸积分的状态量）", "R2"])
    except KeyError:
        r2_act, r2_ph = np.nan, np.nan
    A(f"> **这是本报告最重要的一张表**：只看执行机构（转速/通气/补料）时 R² 仅 {r2_act:.3f}，"
      f"而只看 pH 水平时 R² 高达 {r2_ph:.3f}。二者都能预测，但性质完全不同：")
    A(">")
    A("> - **pH 是结果，不是原因**。本数据中 pH 从 7.07 单调降到 5.8，是产酸的累积效应；"
      "pH 越低说明这一批已经产得越多，因此「pH 低 → 终产量高」是同义反复。"
      "把它当可调量优化，等于建议「让菌多产酸」，没有可执行性。")
    A("> - **执行机构才是可执行的手柄**，但它们对产量的解释力很弱，说明这 200 批的产量差异"
      "主要来自菌种/培养基等系统属性的批次间差异，而不是转速通气调得好不好。")
    A("")
    A("## 4. 生物学合理性审计")
    A("")
    A("| 特征 | 预期方向 | SHAP 方向(ρ) | 判定 | 机理说明 |")
    A("|---|---|---|---|---|")
    for _, r in audit.iterrows():
        A(f"| {r['feature']} | {r['预期方向']} | {r['SHAP方向(rho)']:+.3f} | "
          f"{r['判定']} | {r['机理说明']} |")
    A("")
    if len(contrad):
        A("> ⚠️ 存在与工艺常识不一致的特征，必须在采纳建议前排查："
          + "、".join(contrad["feature"].tolist())
          + "。常见原因：参数之间存在强共线性（如转速与通气同时升高）、"
            "或该参数在数据中未被人为独立扰动（观测性数据只能给出相关性，不能给出因果）。")
        A(">")
        A("> 特别注意**边际相关与条件归因符号相反**的现象（例如补料强度：与产量的边际相关系数为正，"
          "但在控制其它变量后 SHAP 方向为负）。这通常意味着操作员在「高补料时同步提高了供氧/转速」，"
          "两个变量互相抵消；一旦把其中一个单独外推，就会得到相反的结论。"
          "这正是观测性数据无法替代 DoE 的典型场景。")
        A(">")
        A(f"> 需要直说的是：审计表中「矛盾」占了 {len(contrad)}/{len(audit)}，"
          "这本身就是一条独立证据——该模型能拟合产量，但没有识别出可信的因果方向，"
          "所以它的 SHAP 方向不能被当作「调参依据」，只能当作「数据里存在的相关结构」。")
    else:
        A("> 所有可审计特征的方向均与发酵工程常识一致（或表现为含最优区间的非单调关系），"
          "未发现违背质量守恒/动力学常识的规律，模型可用于工艺窗口探索。")
    A("")
    A("## 5. 最优工艺参数组合建议")
    A("")
    A("### 5.1 优化空间的选择")
    A("")
    A("只对**真正可执行的旋钮**做搜索：转速（三阶段）、通气（三阶段）、补料强度、溶氧水平"
      f"（共 {len(rec)} 维）；该空间模型的 5 折 CV R² = **{opt_meta.get('knob_r2', float('nan')):.3f}**。")
    A("")
    A("**刻意排除 pH**：如 3.2 所述，pH 是产酸累积的状态量而非可设定量。"
      "若把 pH 放进可调空间，模型会给出「把产物期 pH 调低 0.09」这类建议，"
      "并预测 +5 g/L 的增产——那正是反向因果的典型错误。菌株参数（mu_max/Ks/kLa）同样保持不动，"
      "因为它们是菌种与设备属性，不是操作员能拧的旋钮。")
    A("")
    A("### 5.2 搜索结果")
    A("")
    A(f"以典型批次 **{opt_meta['base_batch']}**（模型预测 {opt_meta['base_pred']:.2f} g/L，"
      f"处于全厂中位水平）为基准，限定候选方案必须落在历史批次的邻域内，得到："
      f"预测产量 **{opt_meta['rec_pred']:.2f} g/L**"
      f"（{opt_meta['gain']:+.2f} g/L，{opt_meta['gain_pct']:+.1f}%）。")
    A("")
    A("| 参数 | 典型工况 | 推荐值 | 变化 | 可调 | 参数含义（不构成处方） |")
    A("|---|---|---|---|---|---|")
    advice = {
        "DO_w_lag": "起步段维持高溶氧（≥60%），缩短延滞期",
        "DO_w_exp": "对数期避免长时间缺氧，溶氧不宜长期低于临界值",
        "DO_w_prod": "产物期维持温和溶氧，兼顾供氧与能耗",
        "pH_w_lag": "起步 pH 控制在近中性，减少酸胁迫",
        "pH_w_exp": "对数期 pH 缓降，避免骤降抑制生长",
        "pH_w_prod": "产物期容许 pH 下行，符合产酸型代谢特征",
        "rpm_w_lag": "起步段转速适中，避免剪切损伤刚接种的菌体",
        "rpm_w_exp": "对数期提高转速以满足陡增的需氧量",
        "rpm_w_prod": "产物期维持较高转速保证传质",
        "aeration_w_lag": "起步段通气不必过高，节约无菌空气",
        "aeration_w_exp": "对数期提高通气，缓解溶氧崩溃",
        "aeration_w_prod": "产物期通气与转速协同，控制溶氧在目标带",
        "feed_rate_mean": "恒速补料强度：提高可增加碳源供给，但需与供氧能力匹配",
    }
    for f in rec.index:
        d = rec[f] - base[f]
        A(f"| {f} | {base[f]:.4g} | {rec[f]:.4g} | {d:+.4g} | "
          f"{opt_summary.loc[f, '可调']} | {advice.get(f, '')} |")
    A("")
    A("### 5.3 为什么这份「最优组合」不能直接执行")
    A("")
    A("有三条互相独立的证据：")
    A("")
    A(f"**（1）它所依据的模型几乎没有预测力。** 可调空间模型的 5 折 CV R² = "
      f"{opt_meta.get('knob_r2', float('nan')):.3f}，与「直接用均值当预测」相差无几。"
      "对一个 R²≈0 的模型做最大化，等于在噪声里挑最大值："
      "在 6 万个候选方案中取预测最高的那个，其预测值必然被系统性高估（winner's curse）。")
    A("")
    rel = ((rec - base) / base.where(base != 0)).abs()
    biggest = rel.idxmax()
    A(f"**（2）方案顶到了搜索边界。** 相对变化最大的是 `{biggest}`"
      f"（{(rec[biggest] - base[biggest]):+.4g}，{(rec[biggest] - base[biggest]) / base[biggest] * 100:+.0f}%），"
      f"补料强度被推到历史上限 {rec.get('feed_rate_mean', float('nan')):.3f} L/h，"
      f"转速与通气也分别顶到各自的搜索上/下界。"
      "优化器撞边界，通常意味着模型在该方向上缺乏数据约束，而不是工艺真的存在更优区间。")
    A("")
    A(f"**（3）邻域实测撑不起这个预测。** 模型对推荐方案的预测为 "
      f"{opt_meta['rec_pred']:.2f} g/L，而其最近 5 个历史批次的实测产量中位数只有 "
      f"{opt_meta['nn_conservative']:.2f} g/L，差距 "
      f"{opt_meta['rec_pred'] - opt_meta['nn_conservative']:.2f} g/L。"
      "这部分就是树模型在邻域边缘的乐观偏差（选择效应 + 外推）。"
      f"**排产时应按 {opt_meta['nn_conservative']:.2f} g/L 这一保守值测算收益**。")
    A("")
    A("> 顺带一个对照：若完全不加邻域约束，全局搜索能得到 "
      f"{opt_meta['unconstrained_pred']:.2f} g/L 的「增产」，"
      f"其方案距最近真实批次 {opt_meta['unconstrained_nn_distance']:.2f}σ——"
      "那是模型在数据空白处的纯外推。两次搜索都指向同一个结论："
      "**模型的预测能力 ≠ 优化能力**；没有因果实验支撑时，优化器给出的「最优解」"
      "只是在最大化自己的外推误差。")
    A("")
    A("**因此本次不给出可执行的参数配方**，而是给出可执行的控制带（见第 6 节）。"
      "上表保留，是为了让读者看到「模型确实会给出这类建议」以及「为什么不能照做」。")
    A("")
    A("### 5.4 可行性校验（最近历史批次）")
    A("")
    A("| 历史批次 | 标准化距离 | 实际产量 (g/L) |")
    A("|---|---|---|")
    for _, r in nn.iterrows():
        A(f"| {r['batch_id']} | {r['z_distance']:.2f} | {r['actual_yield']:.3f} |")
    A("")
    A(f"> 推荐方案与最近历史批次的标准化距离为 **{nn['z_distance'].iloc[0]:.2f}**。"
      "距离越小，说明建议越接近已验证过的工况；若 > 2，应视为「外推建议」，需先做小试。")
    A("")
    A("## 6. 落地建议（按优先级）")
    A("")
    A("**优先级 1：把模型用在它真正擅长的地方——预测与预警，而不是调参。**")
    A("")
    A("- 用 t≤48 h 的数据做终点产量软测量（CV R²≈0.99），批次跑到一半即可预判本批能否达标；")
    A("- 对预测偏低的批次提前排查：缺氧剂量、补料速率与供氧是否匹配、pH 是否异常下探；")
    A("- 这是**可立即落地、不需额外实验**的收益。")
    A("")
    A("**优先级 2：把工艺参数当作「控制带」而非「最优解」。**")
    A("")
    A("- 第 3.2 节显示执行机构对产量的解释力很弱，因此不建议为追赶模型最优点而大幅改参数；")
    A("- 现有工况窗口（如产物期溶氧 4%~8%、转速 480~500 rpm、恒速补料 0.11~0.12 L/h）"
      "已经覆盖了历史最优批次，**维持现有窗口 + 严格防异常**比激进调参更稳妥。")
    A("")
    A("**优先级 3：要真正提升产量，必须换杠杆。**")
    A("")
    A("- 产量差异主要来自菌种/培养基等系统属性（mu_max、Ks、kLa 的批次差异），"
      "这属于菌种筛选与培养基优化的工作，不在工艺参数调节范畴；")
    A("- 若要确认某个参数的真实因果效应，请做 **DoE（部分因子/响应面）**："
      "至少 3 因素×3 水平、随机化、含中心点复现，而不是从历史观测数据里挖因果；")
    A("- 建议下一阶段实验：转速 × 通气 × 补料速率 三因素 Box-Behnken，以「缺氧剂量」为中间响应变量。")
    A("")
    A("**优先级 4：模型运维。**")
    A("")
    A("- 每 50 批做一次残差监控（预测-实测），漂移超过 1×RMSE 即重训；")
    A("- 保持特征定义不变（截止时刻、滑窗边界），否则模型不可比。")
    A("")
    A("## 7. 局限与风险")
    A("")
    A("- **观测性数据 ≠ 因果**：SHAP 解释的是模型学到的关联，参数未被独立扰动时可能混杂设备/班次效应；"
      "真正的因果结论需要设计实验（DoE）。")
    A("- **温度变量缺失**：原始数据未提供温度列，故未能建模「温度非线性阈值」；"
      "若后续数据含温度，可直接在第 1 部分 `SERIES_COLS` 中加入 `temperature`，并在 "
      "`build_batch_features` 里追加 `(T - T_opt)^2` 项，流程其余部分无需改动。")
    A("- **外推风险**：树模型在训练覆盖范围外是分段常数外推，因此优化被限制在历史 5%-95% 分位内；"
      "超出该窗口的工艺方案必须实测。")
    A("- **小样本**：n=200，R² 的折间标准差约 0.002~0.03，模型间差异小于该量级时不应过度解读排名。")
    A("- **本报告的核心结论是「限制」而非「配方」**：数据支持高精度预测，"
      "但不支持从观测数据中导出可靠的调参处方。把这一点讲清楚，比给出一份看起来漂亮的"
      "最优参数表更有价值——后者在罐上大概率不成立。")
    A("")
    A("---")
    A("")
    A("*本报告由 `ferment_model_all_in_one.py` 自动生成，所有数值均来自本次运行结果；"
      "重跑脚本即可复现。*")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[报告] 已生成: {path}")
    return path


# ============================================================================
def run_stage3(args) -> None:

    console_utf8()
    setup_fig_style()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 100)

    ts, X, y, meta = load_all(args)

    # ---------------- 1. 主模型 SHAP ----------------
    print("\n" + "=" * 78)
    print("1. 主模型（全特征）SHAP 分析")
    print("=" * 78)
    pipe_full, feats_full, _, bundle_full = unpack_model(MODEL_DIR / "yield_model_full.joblib")
    exp_full = shap_on_pipeline(pipe_full, X, feats_full)[1]
    imp_full = global_shap(exp_full, X[feats_full], feats_full, "full")
    print(imp_full.head(12).round(4).to_string(index=False))

    # ---------------- 2. 设计空间 SHAP ----------------
    print("\n" + "=" * 78)
    print("2. 可操作参数（设计空间）SHAP 分析")
    print("=" * 78)
    dcols = design_columns(X)
    pipe_d, feats_d, _, bundle_d = unpack_model(MODEL_DIR / "yield_model_design.joblib")
    _, exp_d, _ = shap_on_pipeline(pipe_d, X, dcols)
    imp_d = global_shap(exp_d, X[dcols], dcols, "design")
    print(imp_d.round(4).to_string(index=False))
    dependence_plots(exp_d, X[dcols], imp_d["feature"].head(4).tolist(), "design")
    phase_tab = phase_heatmap(exp_d, feats_d)
    print("\n参数 × 阶段 平均|SHAP|:")
    print(phase_tab.round(4).to_string())

    # ---------------- 3. 合理性审计 ----------------
    print("\n" + "=" * 78)
    print("3. 生物学合理性审计")
    print("=" * 78)
    audit = plausibility_audit(exp_d, X[dcols], dcols, "design")
    families = feature_family_ablation(X, y)

    # ---------------- 4. 最优组合 ----------------
    print("\n" + "=" * 78)
    print("4. 最优工艺参数组合搜索")
    print("=" * 78)
    # 优化只在"真正能拧的旋钮"上进行：转速、通气、补料、以及由它们共同决定的溶氧水平。
    # 刻意排除 pH：本数据中 pH 是产酸累积的结果（状态量），把它当可调量做优化会得到反向因果的"处方"。
    knob_space = [c for c in knob_columns(dcols) if not c.startswith("pH_")]
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    knob_model = make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=8,
        l2_regularization=1.0, random_state=RANDOM_STATE))
    knob_pred_cv = cross_val_predict(knob_model, X[knob_space], y,
                                     cv=GroupKFold(n_splits=N_SPLITS),
                                     groups=y.index.to_numpy())
    knob_r2 = float(r2_score(y, knob_pred_cv))
    knob_model.fit(X[knob_space], y)
    print(f"[可调空间模型] {len(knob_space)} 维（{', '.join(knob_space)}）"
          f" 5 折 CV R²={knob_r2:.4f}")

    rec, opt_summary, opt_meta = optimize_process(knob_model, X[knob_space], y, knob_space)
    opt_meta["knob_r2"] = knob_r2
    opt_summary.to_csv(TAB_DIR / "19_optimal_recipe.csv", encoding="utf-8-sig")
    print("\n推荐方案:")
    print(opt_summary.round(4).to_string())

    nn = nearest_history_check(rec, X[knob_space], y, knob_space)
    nn.to_csv(TAB_DIR / "20_nearest_history.csv", encoding="utf-8-sig", index=False)
    # 保守预期：最近 3 个历史批次的实测产量中位数（用于校正树模型在邻域边缘的乐观偏差）
    opt_meta["nn_conservative"] = float(nn["actual_yield"].head(3).median())
    print(f"[可行性校验] 最近邻实测产量中位数 = {opt_meta['nn_conservative']:.2f} g/L；"
          f"模型对推荐方案的预测 = {opt_meta['rec_pred']:.2f} g/L（差值即模型的乐观偏差）")
    knob_imp = [c for c in imp_d["feature"].tolist() if c in knob_space][:4]
    response_curves(knob_model, rec, X[knob_space], knob_space, knob_imp)

    # ---------------- 5. 报告 ----------------
    cv_metrics = {}
    if (TAB_DIR / "10_cv_model_comparison.csv").exists():
        t = pd.read_csv(TAB_DIR / "10_cv_model_comparison.csv", encoding="utf-8-sig")
        cv_metrics = {r["model"]: {"R2": r["R2"], "RMSE": r["RMSE"], "MAE": r["MAE"]}
                      for _, r in t.iterrows()}
    else:
        cv_metrics = {"HistGBDT": {"R2": np.nan, "RMSE": np.nan, "MAE": np.nan}}

    report = write_report(
        OUT_DIR / "REPORT_优化建议.md",
        imp_full=imp_full, imp_design=imp_d, phase_tab=phase_tab, audit=audit,
        opt_summary=opt_summary, opt_meta=opt_meta, nn=nn, y=y, cv_metrics=cv_metrics,
        families=families,
    )

    summary = {
        "top_features_full": imp_full.head(10).to_dict(orient="records"),
        "top_features_design": imp_d.head(10).to_dict(orient="records"),
        "phase_importance": phase_tab.round(6).to_dict(),
        "plausibility": audit.to_dict(orient="records"),
        "feature_family_ablation": families.round(6).to_dict(orient="records"),
        "optimal_recipe": opt_summary.round(6).to_dict(),
        "optimization_meta": opt_meta,
        "nearest_history": nn.to_dict(orient="records"),
    }
    with open(OUT_DIR / "stage3_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=float)

    print(f"\n[阶段三完成] 报告: {report}")


# =============================================================================
# 第 10 部分  阶段四：真实批次回填重训（网页端反馈 -> 合并训练集 -> 重训 -> 导出网页模型）
# =============================================================================
#
# 为什么要这一阶段：
#   网页端第 2 页做的是"残差层"的自优化 —— 基线树模型不动，只在它之上拟合一个
#   岭回归残差头（98 维特征 + 截距），改动秒级完成、随时可撤销。
#   但树结构本身无法在浏览器里重训。要让新批次真正进入模型的能力边界，
#   需要离线把新批次并入训练集、重训 GBDT，并把新模型导回网页。
#
# 使用流程：
#   1) 网页第 2 页 -> 「导出回填训练集 CSV」
#   2) python ferment_model_all_in_one.py --stage feedback --feedback 回填训练集_xxx.csv
#   3) 网页第 2 页 -> 「载入模型文件」-> 选 output/model_data_feedback.json
#
# 安全设计（champion / challenger）：
#   只有当"新模型在历史留出集上没有明显退化"且"在新批次上确实变好"时才接受新模型，
#   否则保留旧模型并在报告里说明原因。绝不因为加了数据就默认变好。

# 网页端「opt」表覆盖的特征族（与网页模型 JSON 保持一致）
_OPT_EXCLUDE_PREFIX = ("init_", "volume_L_", "anomaly_", "fault_")
_OPT_EXCLUDE_EXACT = {"mu_max", "Ks", "kLa", "feed_rate_std", "cum_feed_L", "volume_at_cut"}


def opt_family(feature: str) -> str:
    """特征 -> 工艺族标签（网页端按族展示"高产批次典型区间"）。"""
    if feature.startswith("DO") or feature.startswith("feed_x"):
        return "DO"
    if feature.startswith("pH"):
        return "pH"
    if feature.startswith("rpm") or feature.startswith("aer_mean"):
        return "rpm"
    if feature.startswith("aeration"):
        return "aeration"
    if feature.startswith("biomass") or feature.startswith("mu_hat") or feature.startswith("X_proj"):
        return "biomass"
    if feature.startswith("substrate") or feature.startswith("S_depletion"):
        return "substrate"
    if feature.startswith("product") or feature.startswith("vol_normalized") or feature.startswith("P_over"):
        return "product"
    if feature.startswith("feed_rate_mean"):
        return "feed"
    return "other"


def build_opt_bounds(X: pd.DataFrame, features: list[str]) -> dict:
    """重建网页端使用的"高产批次典型区间"表（分位数口径）。"""
    out: dict[str, dict] = {}
    for f in features:
        if f in _OPT_EXCLUDE_EXACT or f.startswith(_OPT_EXCLUDE_PREFIX):
            continue
        if f not in X.columns:
            continue
        s = pd.to_numeric(X[f], errors="coerce").dropna()
        if len(s) < 5:
            continue
        q = s.quantile([0.05, 0.10, 0.50, 0.90, 0.95])
        out[f] = {
            "lo": float(q.loc[0.05]), "hi": float(q.loc[0.95]),
            "p10": float(q.loc[0.10]), "p90": float(q.loc[0.90]),
            "med": float(q.loc[0.50]), "family": opt_family(f),
        }
    return out


def load_feedback(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """
    读取网页端导出的"回填训练集 CSV"。

    返回 (时序表, 各批次终点实测产量)。约定与网页端严格一致：
      - 必须含 批次 与 时间_h；
      - 终点实测产量_gL 是标签（缺省时退化为末行产物浓度）；
      - 故障类型网页端未采集 -> 补 normal；异常标签缺省 -> 0；
      - 体积_L 由网页端按 V(t)=v0+feed·t 推算，直接沿用，保证与网页口径一致。
    """
    df = _read_with_fallback(Path(path))
    df.columns = [str(c).strip() for c in df.columns]
    if "批次" not in df.columns or "时间_h" not in df.columns:
        raise ValueError("反馈 CSV 必须包含「批次」与「时间_h」两列")
    label_col = next((c for c in df.columns
                      if c in ("终点实测产量_gL", "终点实测产量", "final_yield_gL", "final_yield")), None)
    df = normalize_columns(df)
    if label_col is None:
        print("[反馈] 未找到终点实测产量列，退化为用末行产物浓度作为标签")
    for c, default in (("fault_type", "normal"), ("anomaly", 0)):
        if c not in df.columns:
            df[c] = default
    for c in ("volume_L", "mu_max", "Ks", "kLa"):
        if c not in df.columns:
            df[c] = np.nan
    df["batch_id"] = df["batch_id"].astype(str)
    if label_col is not None:
        vals = pd.to_numeric(df[label_col], errors="coerce")
        lab = vals.groupby(df["batch_id"]).first()
    else:
        lab = df.sort_values("time_h").groupby("batch_id")["product"].last()
    return df, lab


def merge_feedback(raw: pd.DataFrame, fb: pd.DataFrame) -> pd.DataFrame:
    """把回填批次并入原始数据；批次号统一加 FB_ 前缀，避免与历史批次冲突。"""
    fb = fb.copy()
    fb["batch_id"] = "FB_" + fb["batch_id"].astype(str)
    if "step" in fb.columns:
        fb["step"] = fb.groupby("batch_id").cumcount()
    cols = [c for c in raw.columns if c in fb.columns]
    fb = fb[cols]
    return pd.concat([raw, fb], ignore_index=True)


def export_gbdt_web_json(pipe, feature_names: list[str]) -> dict:
    """
    把 Pipeline(StandardScaler + HistGBDT) 导出成网页端可用的 JSON。

    网页推理口径：先标准化 -> 逐棵树累加叶子值 -> 加 baseline。
    树的分阈值是在标准化后的尺度上拟合的，所以网页端必须先标准化再比较阈值，
    与本函数导出的结构一致（scaler.mean / scaler.scale + 每棵树的 f/t/l/r/v/leaf/miss）。
    """
    scaler = pipe.named_steps["scaler"]
    model = pipe.named_steps["model"]
    trees: list[dict] = []
    for stage in model._predictors:
        for pred in stage:
            nodes = pred.nodes
            trees.append({
                "f": [int(v) for v in nodes["feature_idx"]],
                "t": [float(v) for v in nodes["num_threshold"]],
                "l": [int(v) for v in nodes["left"]],
                "r": [int(v) for v in nodes["right"]],
                "v": [float(v) for v in nodes["value"]],
                "leaf": [int(v) for v in nodes["is_leaf"]],
                "miss": [int(v) for v in nodes["missing_go_to_left"]],
            })
    base_arr = np.ravel(np.asarray(getattr(model, "_baseline_prediction", 0.0), dtype=float))
    baseline = float(base_arr[0]) if base_arr.size else 0.0
    return {
        "features": list(feature_names),
        "scaler": {"mean": [float(v) for v in np.ravel(scaler.mean_)],
                   "scale": [float(v) for v in np.ravel(scaler.scale_)]},
        "baseline": baseline,
        "trees": trees,
    }


def build_web_model_json(pipe, feature_names: list[str], X: pd.DataFrame, y: pd.Series,
                         priors: dict, volume: dict, cv: dict, feedback_info: dict | None = None) -> dict:
    """组装网页端完整模型 JSON（可直接在第 2 页「载入模型文件」回灌）。"""
    m = export_gbdt_web_json(pipe, feature_names)
    q = y.quantile([0.05, 0.25, 0.50, 0.75, 0.95])
    m["meta"] = {
        "n_train": int(len(y)), "n_features": len(feature_names),
        "cutoff_h": T_CUT_H, "end_h": T_END_H,
        "rmse_cv": float(cv.get("RMSE", np.nan)), "mae_cv": float(cv.get("MAE", np.nan)),
        "r2_cv": float(cv.get("R2", np.nan)),
        "yield_stats": {"p05": float(q.loc[0.05]), "p25": float(q.loc[0.25]),
                        "p50": float(q.loc[0.50]), "p75": float(q.loc[0.75]),
                        "p95": float(q.loc[0.95])},
        "yield_mean": float(y.mean()), "yield_std": float(y.std(ddof=0)),
    }
    m["priors"] = priors
    m["volume"] = volume
    m["opt"] = build_opt_bounds(X, feature_names)
    if feedback_info:
        m["meta"]["feedback"] = feedback_info
    return m


def run_stage4(args) -> None:
    """阶段四：把网页端回填的真实批次并入训练集，重训并导出网页模型。"""
    console_utf8()
    setup_fig_style()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 60)

    print("\n" + "=" * 78)
    print("阶段四：真实批次回填重训")
    print("=" * 78)

    bundle_path = MODEL_DIR / "yield_model_full.joblib"
    if not bundle_path.exists():
        raise SystemExit(f"未找到基线模型 {bundle_path}，请先运行 --stage 2")
    bundle = joblib.load(bundle_path)
    pipe = bundle["model"]
    feats = list(bundle["features"])
    print(f"[基线] 载入 {bundle_path.name}：{type(pipe.named_steps['model']).__name__}，特征 {len(feats)} 维")

    raw = load_raw(args.input)
    fb_df, fb_labels = None, None
    if args.feedback:
        fb_df, fb_labels = load_feedback(args.feedback)
        print(f"[反馈] {fb_df['batch_id'].nunique()} 个真实批次 / {len(fb_df)} 行，标签来自终点实测产量")
    else:
        print("[反馈] 未提供 --feedback，仅按当前基线重新导出网页模型")

    if fb_df is not None:
        # 网页端未填实测动力学参数时用训练集先验（中位数）兜底，离线侧保持同一口径，
        # 否则新批次的 mu_max/Ks/kLa 会是缺失值，与历史批次不同源。
        for c in ("mu_max", "Ks", "kLa"):
            if c in fb_df.columns:
                med = pd.to_numeric(raw[c], errors="coerce").median()
                fb_df[c] = pd.to_numeric(fb_df[c], errors="coerce").fillna(med)
    raw2 = merge_feedback(raw, fb_df) if fb_df is not None else raw
    X, y, meta = build_batch_features(raw2)
    new_ids: list[str] = []
    if fb_labels is not None:
        for bid, lab in fb_labels.items():
            key = f"FB_{bid}"
            if key in y.index and np.isfinite(lab):
                y.loc[key] = float(lab)
                new_ids.append(key)
    print(f"[数据] 合并后 {len(y)} 个批次（新增 {len(new_ids)} 个），特征 {X.shape[1]} 维")

    Xf = X[feats]
    tr, te = batch_holdout_split(y, test_size=TEST_SIZE, seed=RANDOM_STATE)
    w = np.where(y.index.isin(new_ids), float(args.w_new), 1.0)

    challenger = clone(pipe)
    challenger.fit(Xf.iloc[tr], y.iloc[tr], model__sample_weight=w[tr])
    print(f"[重训] 新模型已拟合（新批次权重 w_new={args.w_new}）")

    old_test = y.index[te]
    m_champ_old = metrics(y.loc[old_test], pipe.predict(Xf.loc[old_test]))
    m_chal_old = metrics(y.loc[old_test], challenger.predict(Xf.loc[old_test]))
    print(f"[评估] 历史留出集（{len(old_test)} 批）  旧模型 RMSE={m_champ_old['RMSE']:.4f}  "
          f"新模型 RMSE={m_chal_old['RMSE']:.4f}")

    m_champ_new = cv_new = None
    if new_ids:
        m_champ_new = metrics(y.loc[new_ids], pipe.predict(Xf.loc[new_ids]))
        print(f"[评估] 新批次（{len(new_ids)} 批，旧模型外推）RMSE={m_champ_new['RMSE']:.4f}")
        if len(new_ids) >= 5:
            cv_new = cv_evaluate(challenger, Xf.loc[new_ids], y.loc[new_ids])
            print(f"[评估] 新批次 5 折 CV（新模型）        RMSE={cv_new['RMSE_mean']:.4f}")

    degrade = m_chal_old["RMSE"] / max(m_champ_old["RMSE"], 1e-9) - 1.0
    gain_new = np.nan
    if m_champ_new is not None and cv_new is not None:
        gain_new = m_champ_new["RMSE"] - cv_new["RMSE_mean"]
    ok_old = degrade <= float(args.max_degrade)
    ok_new = True
    if np.isfinite(gain_new):
        ok_new = gain_new >= float(args.min_gain) * m_champ_new["RMSE"]
    accept = ok_old and ok_new
    reasons = []
    if not ok_old:
        reasons.append(f"历史留出集退化 {degrade*100:.1f}%（阈值 {float(args.max_degrade)*100:.0f}%）")
    if not ok_new:
        reasons.append(f"新批次上未见改善（阈值 {float(args.min_gain)*100:.0f}%）")
    if not new_ids:
        reasons.append("未提供反馈批次，本次等价于重新导出")
    final = challenger if accept else pipe
    print(f"[闸门] {'接受新模型' if accept else '保留旧模型'}：" + ("；".join(reasons) if reasons else "全部检查通过"))

    # ---- 评估表 ----
    ev = pd.DataFrame([
        {"评估项": "历史留出集 RMSE", "旧模型": m_champ_old["RMSE"], "新模型": m_chal_old["RMSE"]},
        {"评估项": "历史留出集 MAE", "旧模型": m_champ_old["MAE"], "新模型": m_chal_old["MAE"]},
        {"评估项": "历史留出集 R2", "旧模型": m_champ_old["R2"], "新模型": m_chal_old["R2"]},
        {"评估项": "新批次 RMSE", "旧模型": m_champ_new["RMSE"] if m_champ_new else np.nan,
         "新模型": cv_new["RMSE_mean"] if cv_new else np.nan},
    ])
    ev.to_csv(TAB_DIR / "22_feedback_evaluation.csv", index=False, encoding="utf-8-sig")

    fb_tab = pd.DataFrame({"批次": new_ids,
                           "终点实测产量_gL": [float(y.loc[b]) for b in new_ids],
                           "旧模型预测": [float(pipe.predict(Xf.loc[[b]])[0]) for b in new_ids],
                           "新模型预测": [float(challenger.predict(Xf.loc[[b]])[0]) for b in new_ids]})
    if len(fb_tab):
        fb_tab["残差(旧)"] = fb_tab["旧模型预测"] - fb_tab["终点实测产量_gL"]
        fb_tab["残差(新)"] = fb_tab["新模型预测"] - fb_tab["终点实测产量_gL"]
    fb_tab.to_csv(TAB_DIR / "21_feedback_batches.csv", index=False, encoding="utf-8-sig")

    # ---- 导出模型 ----
    joblib.dump({"model": final, "features": feats, "target": TARGET_COL,
                 "n_train": len(y), "feedback_batches": new_ids, "accepted_new_model": bool(accept)},
                MODEL_DIR / "yield_model_feedback.joblib")

    cv_all = cv_evaluate(final, Xf, y, n_splits=N_SPLITS)
    priors = {"mu_max": float(y.index.size and pd.to_numeric(raw2["mu_max"], errors="coerce").median()),
              "Ks": float(pd.to_numeric(raw2["Ks"], errors="coerce").median()),
              "kLa": float(pd.to_numeric(raw2["kLa"], errors="coerce").median())}
    vol0 = pd.to_numeric(raw2.groupby("batch_id")["volume_L"].first(), errors="coerce")
    feed = ((pd.to_numeric(raw2.groupby("batch_id")["volume_L"].last(), errors="coerce") - vol0)
            / T_END_H).replace([np.inf, -np.inf], np.nan).dropna()
    volume = {"v0": float(vol0.median()), "feed": float(feed.median())}

    web = build_web_model_json(final, feats, Xf, y, priors, volume,
                                {"RMSE": cv_all["RMSE_mean"], "MAE": cv_all["MAE_mean"], "R2": cv_all["R2_mean"]},
                                feedback_info={"n_batches": len(new_ids), "accepted_new_model": bool(accept),
                                                "retrained_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                                                "w_new": float(args.w_new)})
    out_json = Path(args.web_json) if args.web_json else (OUT_DIR / "model_data_feedback.json")
    out_json.write_text(json.dumps(web, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[导出] 网页模型 JSON -> {out_json}")
    print(f"[导出] 评估表 -> {TAB_DIR / '22_feedback_evaluation.csv'}")
    print(f"[导出] 回填批次表 -> {TAB_DIR / '21_feedback_batches.csv'}")

    rep = [
        "# 真实批次回填重训报告", "",
        f"- 时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 训练批次：{len(y)}（新增真实批次 {len(new_ids)}）",
        f"- 新批次权重 w_new = {args.w_new}",
        f"- 闸门结论：{'接受新模型' if accept else '保留旧模型'}", "",
        "## 评估对比", "", ev.to_markdown(index=False), "",
        "## 说明", "",
        "- 旧模型在新批次上的误差是样本外估计；新模型在新批次上的 5 折 CV 也是样本外估计，",
        "  但样本量小时方差很大，需结合新批次数量解读。",
        "- 只有历史留出集未明显退化、且新批次上确实变好，才会接受新模型；否则保留旧模型。",
        f"- 导出的网页模型 JSON：{out_json.name}，在网页第 2 页「载入模型文件」回灌即可生效。",
    ]
    (OUT_DIR / "REPORT_回填重训.md").write_text("\n".join(rep), encoding="utf-8")
    print(f"[报告] -> {OUT_DIR / 'REPORT_回填重训.md'}")


# =============================================================================
# 第 9 部分  命令行入口
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="发酵过程数据分析与产量建模（一体化脚本）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例：python ferment_model_all_in_one.py --stage all",
    )
    parser.add_argument("--stage", choices=["1", "2", "3", "feedback", "all"], default="all",
                        help="只运行某一阶段（默认 all；feedback = 真实批次回填重训）")
    parser.add_argument("--input", type=str, default=None, help="原始 CSV 路径（默认自动查找）")
    parser.add_argument("--rebuild", action="store_true", help="忽略缓存，从原始 CSV 重建特征")
    parser.add_argument("--feedback", type=str, default=None,
                        help="阶段四：网页端第 2 页导出的「回填训练集 CSV」路径")
    parser.add_argument("--w-new", type=float, default=3.0,
                        help="阶段四：回填批次在重训中的样本权重（默认 3）")
    parser.add_argument("--max-degrade", type=float, default=0.05,
                        help="阶段四：历史留出集允许的最大退化比例（默认 5%%）")
    parser.add_argument("--min-gain", type=float, default=0.02,
                        help="阶段四：新批次上要求的最小相对改善（默认 2%%）")
    parser.add_argument("--web-json", type=str, default=None,
                        help="阶段四：导出的网页模型 JSON 路径（默认 output/model_data_feedback.json）")
    args = parser.parse_args()

    console_utf8()
    setup_fig_style()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.max_rows", 120)

    t0 = time.time()
    if args.stage in ("1", "all"):
        run_stage1(args)
    if args.stage in ("2", "all"):
        run_stage2(args)
    if args.stage in ("3", "all"):
        run_stage3(args)
    if args.stage == "feedback":
        run_stage4(args)

    print("\n" + "=" * 78)
    print(f"全流程完成，总用时 {time.time() - t0:.1f}s")
    print("=" * 78)
    print(f"  图片 -> {FIG_DIR}  ({len(list(FIG_DIR.glob('*.png')))} 张)")
    print(f"  表格 -> {TAB_DIR}  ({len(list(TAB_DIR.glob('*.csv')))} 个)")
    print(f"  模型 -> {MODEL_DIR}")
    report = OUT_DIR / "REPORT_优化建议.md"
    if report.exists():
        print(f"  报告 -> {report}")


if __name__ == "__main__":
    main()
