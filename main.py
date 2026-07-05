# -*- coding: utf-8 -*-
"""
常压区页岩气产能预测程序 — 主入口
===================================
提供交互式命令行界面和快捷功能。

用法:
    python main.py                          # 交互式模式
    python main.py --data example_data.csv  # 直接指定数据文件
    python main.py --quick                  # 快速模式 (使用内置示例数据)
    python main.py --batch --data data.csv --output report.pdf  # 批处理模式

作者: Shale Gas Analytics
版本: 1.0.0
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import os
import argparse
import warnings
warnings.filterwarnings('ignore')

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 修复 Windows 终端 emoji 显示问题
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from shale_gas_predictor import ShaleGasPredictor, ProductionData, GasProperties
from shale_gas_predictor import DeclineModels, MaterialBalance


def print_banner():
    """打印程序标题"""
    banner = r"""
    ╔══════════════════════════════════════════════════════╗
    ║    常压区页岩气产能预测系统 v1.0                     ║
    ║    Shale Gas Production Prediction System            ║
    ╚══════════════════════════════════════════════════════╝
    """
    print(banner)


def create_example_data():
    """
    生成常压区页岩气井示例生产数据。

    基于四川盆地长宁-威远区块典型常压页岩气井特征生成合成数据。

    返回
    -------
    pd.DataFrame : 包含 time, rate, cum_prod, pressure 四列。
    """
    np.random.seed(42)

    # 常压页岩气井典型参数
    qi = 8.0        # 初始日产 (万方/天)
    Di = 0.008      # 初始递减率 (1/天)
    b = 0.65        # Arps 双曲递减指数
    n_days = 1800   # 生产天数 (~5 年)
    p_i = 28.0      # 原始地层压力 (MPa)
    dp_rate = 0.015  # 压力下降系数

    time = np.arange(1, n_days + 1, dtype=float)

    # 使用双曲递减生成基础产量 (含轻微噪声)
    q_true = qi / (1 + b * Di * time) ** (1.0 / b)
    noise = np.random.normal(0, 0.15 * q_true ** 0.7, size=len(time))
    noise = np.clip(noise, -q_true * 0.3, q_true * 0.3)
    rate = q_true + noise
    rate = np.maximum(rate, 0.05)  # 最低日产 0.05 万方

    # 累计产量
    cum_prod = np.cumsum(rate)

    # 压力数据 (常压区，缓慢下降)
    pressure = p_i * (1 - dp_rate * np.log(time + 1))
    # 加入噪声
    pressure += np.random.normal(0, 0.3, size=len(time))
    pressure = np.maximum(pressure, 5.0)

    # 每月一个数据点 (实际生产数据常为月报)
    monthly_idx = np.arange(0, n_days, 30)

    df = pd.DataFrame({
        'time': time[monthly_idx],
        'rate': rate[monthly_idx],
        'cum_prod': cum_prod[monthly_idx],
        'pressure': pressure[monthly_idx],
    })

    return df


def interactive_mode(data_file=None):
    """
    交互式运行模式。

    参数
    ----------
    data_file : str, optional
        数据文件路径。None 则使用示例数据。
    """
    print_banner()

    # ---- 加载数据 ----
    if data_file and os.path.exists(data_file):
        print(f"\n📂 加载数据文件: {data_file}")
        predictor = ShaleGasPredictor(data_file=data_file)
    else:
        if data_file:
            print(f"⚠️  文件 '{data_file}' 未找到，使用示例数据。")
        else:
            print("\n📋 未指定数据文件，使用内置示例数据。")
        print("   生成常压区页岩气井示例生产数据...")
        df_example = create_example_data()
        predictor = ShaleGasPredictor(df=df_example)

    # ---- 数据概览 ----
    print(f"\n{'=' * 60}")
    print("  生产数据概览")
    print(f"{'=' * 60}")
    print(predictor.data)

    # ---- 设置储层参数 (常压区页岩典型值) ----
    print(f"\n{'=' * 60}")
    print("  储层参数设置 (常压区页岩典型值)")
    print(f"{'=' * 60}")
    reservoir_defaults = {
        'phi': 0.055,       # 孔隙度 5.5%
        'Sw': 0.30,         # 含水饱和度 30%
        'h': 35.0,          # 有效厚度 35m
        'A': 8.0,           # 含气面积 8 km²
        'rho_b': 2.55,      # 岩石密度 2.55 g/cm³
        'cf': 4.5e-4,       # 孔隙压缩系数 4.5e-4 MPa⁻¹
        'VL': 2.5,          # Langmuir 体积 2.5 m³/ton
        'pL': 5.0,          # Langmuir 压力 5.0 MPa
        'gamma_g': 0.62,    # 天然气相对密度
        'T': 355,           # 储层温度 355 K (≈82°C)
        'p_i': 28.0,        # 原始地层压力 28 MPa
    }
    for k, v in reservoir_defaults.items():
        print(f"   • {k:10s} = {v}")

    predictor.set_reservoir_params(**reservoir_defaults)

    # ---- 拟合所有递减模型 ----
    print(f"\n{'=' * 60}")
    print("  递减模型拟合中...")
    print(f"{'=' * 60}")

    models_to_fit = [
        ('arps_exponential', 'Arps 指数递减'),
        ('arps_hyperbolic', 'Arps 双曲递减'),
        ('arps_harmonic', 'Arps 调和递减'),
        ('duong', 'Duong 模型'),
        ('sepd', 'SEPD 模型'),
    ]

    for model_key, model_name in models_to_fit:
        try:
            if model_key.startswith('arps_'):
                atype = model_key.split('_')[1]
                predictor.fit_arps(atype)
            elif model_key == 'duong':
                predictor.fit_duong()
            elif model_key == 'sepd':
                predictor.fit_sepd()
            result = predictor.results.get(model_key)
            if result and result['params']:
                params_str = ', '.join(
                    [f"{k}={v:.4f}" for k, v in result['params'].items()]
                )
                print(f"   ✅ {model_name:25s}: {params_str}  "
                      f"(RMSE={result['rmse']:.4f})")
            else:
                print(f"   ❌ {model_name:25s}: 拟合失败")
        except Exception as e:
            print(f"   ❌ {model_name:25s}: {str(e)[:50]}")

    # ---- 选择最优模型 ----
    print(f"\n{'=' * 60}")
    print("  最优模型选择中...")
    print(f"{'=' * 60}")
    best = predictor.fit_best_model()
    if best:
        print(f"   🏆 最优模型: {best['label']}  (AIC={best['aic']:.2f}, "
              f"RMSE={best['rmse']:.4f})")

    # ---- 产能预测 ----
    print(f"\n{'=' * 60}")
    print("  产能预测中...")
    print(f"{'=' * 60}")

    forecast_years = 20  # 预测 20 年
    forecast_days = forecast_years * 365

    predictor.predict_all(forecast_days=forecast_days)

    # ---- 打印 EUR 结果 ----
    print(f"\n{'=' * 60}")
    print("  EUR 估算结果")
    print(f"{'=' * 60}")
    summary = predictor.eur_summary()
    if not summary.empty:
        print(summary.to_string(index=False))
    else:
        print("   暂无 EUR 估算结果。")

    # ---- 物质平衡分析 ----
    print(f"\n{'=' * 60}")
    print("  物质平衡法估算 OGIP")
    print(f"{'=' * 60}")
    try:
        mb_result = predictor.analyze_material_balance(p_i=28.0)
        print(f"   • 自由气 OGIP: {mb_result['ogip_free']:.2f} 万方"
              f" ({mb_result['ogip_free_亿方']:.2f} 亿方)")
        print(f"   • 吸附气 OGIP: {mb_result['ogip_ads']:.2f} 万方"
              f" ({mb_result['ogip_ads_亿方']:.2f} 亿方)")
        print(f"   • 总 OGIP:     {mb_result['ogip_total']:.2f} 万方"
              f" ({mb_result['ogip_total_亿方']:.2f} 亿方)")

        if mb_result['pz_analysis']:
            pz = mb_result['pz_analysis']
            print(f"   • p/Z 法估算 OGIP: {pz['ogip_estimate']:.2f} 万方"
                  f" ({pz['ogip_estimate']/10000:.2f} 亿方)")
    except Exception as e:
        print(f"   ⚠️  物质平衡分析跳过: {str(e)[:60]}")

    # ---- Arps 极限 EUR ----
    print(f"\n{'=' * 60}")
    print("  经济极限 EUR 估算")
    print(f"{'=' * 60}")
    try:
        limit_results = predictor.eur_by_arps_limits()
        for key, val in limit_results.items():
            print(f"   • {val['label']}: EUR={val['eur_limit']:.2f} 万方, "
                  f"经济年限={val['t_limit_years']:.1f} 年")
    except Exception:
        pass

    # ---- 绘图 ----
    print(f"\n{'=' * 60}")
    print("  生成可视化图表...")
    print(f"{'=' * 60}")

    # 生产历史
    print("   📊 图1: 生产历史曲线")
    fig1 = predictor.plot_production_history()

    # 拟合对比
    print("   📊 图2: 递减模型拟合对比")
    fig2 = predictor.plot_decline_fit()

    # 预测图 (最优模型)
    best_key = best['selected'] if best else 'arps_hyperbolic'
    print(f"   📊 图3: 产能预测 ({predictor.results.get(best_key, {}).get('label', '')})")
    fig3 = predictor.plot_forecast(best_key)

    # 模型对比
    print("   📊 图4: 模型 EUR 对比")
    fig4 = predictor.plot_model_comparison()

    # Duong 诊断图
    if 'duong' in predictor.results and predictor.results['duong']['params']:
        print("   📊 图5: Duong 模型诊断图")
        fig5 = predictor.plot_duong_diagnostic()

    plt.show()

    print(f"\n{'=' * 70}")
    print("  ✅ 分析完成!")
    print(f"{'=' * 70}")
    print(f"\n💡 提示:")
    print(f"   使用 predictor.print_summary() 可打印文本摘要。")
    print(f"   使用 predictor.generate_report('report.pdf') 可导出 PDF 报告。")

    return predictor


def batch_mode(data_file, output_path=None):
    """
    批处理模式 —— 从数据文件加载、分析并输出。

    参数
    ----------
    data_file : str
        数据文件路径 (CSV/Excel)
    output_path : str, optional
        输出文件路径。
    """
    print_banner()
    print(f"\n📂 批处理模式: 加载 {data_file}")

    predictor = ShaleGasPredictor(data_file=data_file)

    # 设置默认储层参数
    predictor.set_reservoir_params(
        phi=0.055, Sw=0.30, h=35.0, A=8.0, rho_b=2.55,
        cf=4.5e-4, VL=2.5, pL=5.0, gamma_g=0.62, T=355, p_i=28.0
    )

    # 全自动分析
    print("  拟合所有模型...")
    predictor.fit_all_models()
    print("  选择最优模型...")
    predictor.fit_best_model()
    print("  产能预测...")
    predictor.predict_all(forecast_days=7300)

    # 输出结果
    predictor.print_summary()

    # 保存 EUR 汇总
    summary = predictor.eur_summary()
    if not summary.empty:
        csv_path = output_path or 'eur_summary.csv'
        if csv_path.endswith('.csv'):
            summary.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f"\n   EUR 汇总已保存至: {csv_path}")
        elif csv_path.endswith(('.xlsx', '.xls')):
            summary.to_excel(csv_path, index=False)
            print(f"\n   EUR 汇总已保存至: {csv_path}")

    # 生成报告图片
    if output_path and any(output_path.endswith(ext) for ext in ['.png', '.pdf']):
        print(f"   生成报告: {output_path}")
        predictor.generate_report(output_path)

    return predictor


def quick_mode():
    """快速演示模式 —— 使用示例数据一键运行"""
    df = create_example_data()
    print_banner()
    print("\n⚡ 快速模式: 使用内置示例数据\n")

    predictor = ShaleGasPredictor(df=df)
    predictor.set_reservoir_params(
        phi=0.055, Sw=0.30, h=35.0, A=8.0, rho_b=2.55,
        cf=4.5e-4, VL=2.5, pL=5.0, gamma_g=0.62, T=355, p_i=28.0
    )

    print("📈 数据加载完成。")
    print(f"   {predictor.data}")

    print("\n🔧 拟合递减模型...")
    predictor.fit_all_models()

    print("🎯 选择最优模型...")
    best = predictor.fit_best_model()
    if best:
        print(f"   → 最优: {best['label']}")

    print("🔮 产能预测 (20年)...")
    predictor.predict_all(forecast_days=7300)

    print("\n📋 EUR 汇总:")
    summary = predictor.eur_summary()
    if not summary.empty:
        print(summary.to_string(index=False))

    print("\n📊 生成图表...")
    fig1 = predictor.plot_production_history()
    fig2 = predictor.plot_decline_fit()
    fig3 = predictor.plot_forecast(best['selected'] if best else 'arps_hyperbolic')
    fig4 = predictor.plot_model_comparison()
    plt.show()

    return predictor


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='常压区页岩气产能预测系统 v1.0',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py                         # 交互式模式 (使用示例数据)
  python main.py --data data.csv         # 使用自己的数据
  python main.py --quick                  # 快速演示模式
  python main.py --batch --data data.csv --output report.pdf  # 批处理
        """
    )
    parser.add_argument('--data', '-d', type=str, default=None,
                        help='生产数据文件路径 (CSV 或 Excel)')
    parser.add_argument('--quick', '-q', action='store_true',
                        help='快速演示模式 (使用内置示例数据)')
    parser.add_argument('--batch', '-b', action='store_true',
                        help='批处理模式 (非交互式)')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出文件路径')
    parser.add_argument('--save-example', action='store_true',
                        help='生成示例数据文件并退出')
    parser.add_argument('--example-output', type=str, default='example_data.csv',
                        help='示例数据输出路径')

    return parser.parse_args()


def main():
    """主入口"""
    args = parse_args()

    # 生成示例数据文件
    if args.save_example:
        df = create_example_data()
        path = args.example_output
        if path.endswith('.csv'):
            df.to_csv(path, index=False, encoding='utf-8-sig')
        else:
            df.to_excel(path, index=False)
        print(f"✅ 示例数据已生成: {path}")
        print(f"   包含 {len(df)} 行数据 (time, rate, cum_prod, pressure)")
        return

    # 快速模式
    if args.quick:
        predictor = quick_mode()
        return

    # 批处理模式
    if args.batch:
        if not args.data:
            print("❌ 批处理模式必须指定 --data 参数")
            sys.exit(1)
        predictor = batch_mode(args.data, args.output)
        return

    # 默认: 交互式模式
    predictor = interactive_mode(args.data)


if __name__ == '__main__':
    main()
