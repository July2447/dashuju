# -*- coding: utf-8 -*-
"""
课程期末论文复现脚本
论文题目：数字普惠金融对企业技术创新的影响研究
数据来源：数字普惠金融发展能激励上市公司技术创新15-20.xlsx（原始数据）
输出：论文所需的描述性统计表、分组检验、回归结果表

运行方式：python 复现脚本.py
依赖：pandas, numpy, scipy, statsmodels, linearmodels
"""
import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
from linearmodels.panel import PanelOLS, RandomEffects
import warnings
warnings.filterwarnings('ignore')

# ============ 1. 读取原始数据 ============
# 请将原始数据文件与本脚本放在同一目录，文件名如下：
DATA_FILE = '数字普惠金融发展能激励上市公司技术创新15-20.xlsx'

df = pd.read_excel(DATA_FILE, sheet_name='剔除金融st缺失值', header=1)
df.columns = [str(c).strip() for c in df.columns]
df = df[df['证券代码'].notna()].copy()

# 重命名为干净列名（便于回归公式）
rename = {
    '创新产出申请专利+1对数': 'patent',   # 被解释变量：ln(申请专利数+1)
    '研发投入对数': 'rd',                   # 替代被解释变量
    '数字普惠金融指数': 'dfi',              # 核心解释变量
    '覆盖广度': 'breadth',                  # 分维度
    '使用深度': 'depth',                    # 分维度
    '数字化程度': 'digit',                  # 分维度
    '现金流': 'cashflow',
    '企业规模资产元对数': 'size',
    '盈利能力 营业收入对数': 'profit',
    '资产负债率': 'lev',
    '前十大比例%': 'top10',
    '成长性营业收入增长率': 'growth',
    '经营活动产生的现金流量净额': 'ocf',
    '资产总计': 'asset',
    '企业绩效tobinq': 'tobinq',
}
df = df.rename(columns=rename)

# 极端值缩尾（1%和99%分位）
for c in ['growth', 'tobinq', 'cashflow']:
    lo, hi = df[c].quantile(0.01), df[c].quantile(0.99)
    df[c] = df[c].clip(lo, hi)

df['stkcd'] = df['证券代码'].astype(int)
df['year'] = df['年份'].astype(int)

print('数据规模：观测数 =', len(df), '，企业数 =', df['stkcd'].nunique(),
      '，年份 =', df['year'].min(), '-', df['year'].max())

# ============ 2. 描述性统计（表1）============
print('\n===== 表1 主要变量描述性统计 =====')
desc_vars = ['patent', 'rd', 'dfi', 'breadth', 'depth', 'digit',
             'size', 'profit', 'lev', 'top10', 'cashflow', 'growth', 'tobinq']
desc = df[desc_vars].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']]
desc.columns = ['样本量', '均值', '标准差', '最小值', '中位数', '最大值']
print(desc.round(4))

# ============ 3. 分组统计检验（表2）============
print('\n===== 表2 分组统计检验 =====')

# 3.1 按数字普惠金融指数三分位分组
df['dfi_group'] = pd.qcut(df['dfi'], 3, labels=['低普惠组', '中普惠组', '高普惠组'])
g = df.groupby('dfi_group')['patent'].agg(['count', 'mean', 'std'])
print('按数字普惠金融指数三分位分组：')
print(g.round(4))

# 低组 vs 高组 t 检验
low = df[df['dfi_group'] == '低普惠组']['patent']
high = df[df['dfi_group'] == '高普惠组']['patent']
t1, p1 = stats.ttest_ind(high, low, equal_var=False)
print(f'高组 vs 低组 独立样本t检验：t={t1:.3f}, p={p1:.4f}')

# 三组方差分析
groups = [df[df['dfi_group'] == g]['patent'].dropna()
          for g in ['低普惠组', '中普惠组', '高普惠组']]
F1, p_anova = stats.f_oneway(*groups)
print(f'三组单因素方差分析：F={F1:.3f}, p={p_anova:.4f}')

# 3.2 按地区（东/中/西）方差分析
print('\n按地区分组（东/中/西）：')
reg = df.groupby('地区')['patent'].agg(['count', 'mean', 'std'])
print(reg.round(4))
reg_groups = [df[df['地区'] == r]['patent'].dropna()
              for r in df['地区'].dropna().unique()]
F2, p_reg = stats.f_oneway(*reg_groups)
print(f'地区间单因素方差分析：F={F2:.3f}, p={p_reg:.4f}')

# ============ 4. 多元回归（表3）============
print('\n===== 表3 回归结果 =====')
controls = ['size', 'profit', 'lev', 'top10', 'cashflow', 'growth', 'tobinq']

# 4.1 混合OLS：总指数
X1 = sm.add_constant(df[['dfi'] + controls])
m1 = sm.OLS(df['patent'], X1, missing='drop').fit()

# 4.2 混合OLS：分维度
X2 = sm.add_constant(df[['breadth', 'depth', 'digit'] + controls])
m2 = sm.OLS(df['patent'], X2, missing='drop').fit()

def print_ols(m, title):
    print(f'\n--- {title} ---')
    print(f'观测数={int(m.nobs)}, R²={m.rsquared:.4f}')
    for var in m.params.index:
        coef, se, p = m.params[var], m.bse[var], m.pvalues[var]
        star = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
        print(f'  {var:<12} {coef:>10.4f}  ({se:.4f})  p={p:.4f} {star}')

print_ols(m1, '模型1 混合OLS：数字普惠金融指数 + 控制变量')
print_ols(m2, '模型2 混合OLS：分维度 + 控制变量')

# ============ 5. 面板固定效应回归（表4，稳健性）============
print('\n===== 表4 面板双固定效应（企业+年份）=====')
df_fe = df.set_index(['stkcd', 'year'])

f_fe1 = 'patent ~ dfi + ' + ' + '.join(controls) + ' + EntityEffects + TimeEffects'
fe1 = PanelOLS.from_formula(f_fe1, data=df_fe, drop_absorbed=True).fit(
    cov_type='clustered', cluster_entity=True)

f_fe2 = 'patent ~ breadth + depth + digit + ' + ' + '.join(controls) + ' + EntityEffects + TimeEffects'
fe2 = PanelOLS.from_formula(f_fe2, data=df_fe, drop_absorbed=True).fit(
    cov_type='clustered', cluster_entity=True)

def print_fe(res, title):
    print(f'\n--- {title} ---')
    print(f'观测数={res.nobs}, R²(within)={res.rsquared:.4f}')
    for var in res.params.index:
        coef, se, p = res.params[var], res.std_errors[var], res.pvalues[var]
        star = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
        print(f'  {var:<12} {coef:>10.4f}  ({se:.4f})  p={p:.4f} {star}')

print_fe(fe1, '面板A：数字普惠金融指数（企业+年份双固定效应）')
print_fe(fe2, '面板B：分维度（企业+年份双固定效应）')

# ============ 5.5 Hausman 检验（固定效应 vs 随机效应）============
print('\n===== Hausman 检验（FE vs RE）=====')
fe_noT = PanelOLS.from_formula(
    'patent ~ dfi + ' + ' + '.join(controls) + ' + EntityEffects',
    data=df_fe, drop_absorbed=True).fit(cov_type='clustered', cluster_entity=True)
re = RandomEffects.from_formula(
    'patent ~ dfi + ' + ' + '.join(controls), data=df_fe).fit(
    cov_type='clustered', cluster_entity=True)
common = [c for c in fe_noT.params.index if c in re.params.index]
V_diff = fe_noT.cov.loc[common, common].values - re.cov.loc[common, common].values
b_diff = (fe_noT.params[common].values - re.params[common].values)
from scipy.stats import chi2
H = float(b_diff @ np.linalg.inv(V_diff) @ b_diff)
p_hausman = 1 - chi2.cdf(H, df=len(common))
print(f'Hausman 统计量 H={H:.3f}, df={len(common)}, p={p_hausman:.4f}')
print('结论：p<0.05 拒绝随机效应，采用固定效应模型更合理。')

# ============ 6. 稳健性检验（表5）============
print('\n===== 表5 稳健性检验（双向固定效应）=====')

# 6.1 替换被解释变量为研发投入对数 rd
f_rd = 'rd ~ dfi + ' + ' + '.join(controls) + ' + EntityEffects + TimeEffects'
fe_rd = PanelOLS.from_formula(f_rd, data=df_fe, drop_absorbed=True).fit(
    cov_type='clustered', cluster_entity=True)
print_fe(fe_rd, '稳健性1：被解释变量替换为研发投入对数')

# 6.2 剔除2020年样本
df_no2020 = df[df['year'] <= 2019].set_index(['stkcd', 'year'])
f_no2020 = 'patent ~ dfi + ' + ' + '.join(controls) + ' + EntityEffects + TimeEffects'
fe_no2020 = PanelOLS.from_formula(f_no2020, data=df_no2020, drop_absorbed=True).fit(
    cov_type='clustered', cluster_entity=True)
print_fe(fe_no2020, '稳健性2：剔除2020年样本')

# 6.3 滞后一期回归（缓解反向因果）
print('\n===== 内生性处理：核心解释变量滞后一期 =====')
df_sorted = df.sort_values(['stkcd', 'year'])
df_sorted['dfi_lag'] = df_sorted.groupby('stkcd')['dfi'].shift(1)
df_lag = df_sorted.set_index(['stkcd', 'year'])
f_lag = 'patent ~ dfi_lag + ' + ' + '.join(controls) + ' + EntityEffects + TimeEffects'
fe_lag = PanelOLS.from_formula(f_lag, data=df_lag, drop_absorbed=True).fit(
    cov_type='clustered', cluster_entity=True)
print_fe(fe_lag, '滞后一期：dfi_lag（双向固定效应）')

# ============ 7. 异质性分析（表6）============
print('\n===== 表6 异质性分析（双向固定效应）=====')

def run_subgroup(sub, name):
    sub = sub.set_index(['stkcd', 'year'])
    f = 'patent ~ dfi + ' + ' + '.join(controls) + ' + EntityEffects + TimeEffects'
    res = PanelOLS.from_formula(f, data=sub, drop_absorbed=True, check_rank=False).fit(
        cov_type='clustered', cluster_entity=True)
    p = res.pvalues.get('dfi', np.nan)
    star = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
    print(f'  {name:<14} N={res.nobs:<6} dfi={res.params.get("dfi", np.nan):>8.4f} '
          f'(se={res.std_errors.get("dfi", np.nan):.4f}, p={p:.4f}) {star}')

# 7.1 分地区
for r in ['东', '中', '西']:
    run_subgroup(df[df['地区'] == r].copy(), r + '部地区')

# 7.2 分企业规模（总资产中位数）
med_size = df['size'].median()
run_subgroup(df[df['size'] >= med_size].copy(), '大规模企业')
run_subgroup(df[df['size'] < med_size].copy(), '小规模企业')

# ============ 8. 机制检验：融资约束中介效应（表7）============
print('\n===== 表7 融资约束中介效应检验（双向固定效应）=====')
# 融资约束代理：经营现金流/总资产
df['fc'] = df['ocf'] / df['asset']
for c in ['fc']:
    lo, hi = df[c].quantile(0.01), df[c].quantile(0.99)
    df[c] = df[c].clip(lo, hi)
df_med = df.set_index(['stkcd', 'year'])

# 第一步：总效应 dfi -> patent
r_med1 = PanelOLS.from_formula('patent ~ dfi + ' + ' + '.join(controls) + ' + EntityEffects + TimeEffects',
                               data=df_med, drop_absorbed=True).fit(cov_type='clustered', cluster_entity=True)
# 第二步：dfi -> 融资约束 fc
r_med2 = PanelOLS.from_formula('fc ~ dfi + ' + ' + '.join(controls) + ' + EntityEffects + TimeEffects',
                               data=df_med, drop_absorbed=True).fit(cov_type='clustered', cluster_entity=True)
# 第三步：dfi + fc -> patent
r_med3 = PanelOLS.from_formula('patent ~ dfi + fc + ' + ' + '.join(controls) + ' + EntityEffects + TimeEffects',
                               data=df_med, drop_absorbed=True).fit(cov_type='clustered', cluster_entity=True)

a = r_med2.params.get('dfi'); a_p = r_med2.pvalues.get('dfi')
b = r_med3.params.get('fc'); b_p = r_med3.pvalues.get('fc')
c = r_med1.params.get('dfi'); c_p = r_med1.pvalues.get('dfi')
cprime = r_med3.params.get('dfi')
print(f'  第一步 总效应c      dfi={c:.4f}  (p={c_p:.4f})')
print(f'  第二步 a(dfi→fc)    dfi={a:.4f}  (p={a_p:.4f})')
print(f'  第三步 直接效应c\'   dfi={cprime:.4f}  (p={r_med3.pvalues.get("dfi"):.4f})')
print(f'  第三步 b(fc→patent) fc={b:.4f}  (p={b_p:.4f})')
print(f'  间接效应 a*b = {a*b:.4f}')
if a_p < 0.05 and b_p < 0.05:
    print(f'  => 融资约束中介效应显著，占比 {abs(a*b/c)*100:.1f}%')
else:
    print('  => a、b 未同时显著，融资约束中介路径未获支持')

# ============ 8.1 Sobel 检验 ============
print('\n===== Sobel 检验（融资约束中介）=====')
sa = r_med2.std_errors['dfi']
sb = r_med3.std_errors['fc']
se_sobel = np.sqrt(b**2 * sa**2 + a**2 * sb**2)
z_sobel = (a * b) / se_sobel
from scipy.stats import norm
p_sobel = 2 * (1 - norm.cdf(abs(z_sobel)))
print(f'  a={a:.4f}(se={sa:.4f}), b={b:.4f}(se={sb:.4f})')
print(f'  间接效应={a*b:.4f}, Sobel se={se_sobel:.4f}, z={z_sobel:.3f}, p={p_sobel:.4f}')
print('  => 中介', '显著' if p_sobel < 0.05 else '不显著')

# ============ 8.2 Bootstrap 中介（企业层面聚类）============
print('\n===== Bootstrap 中介效应（企业层面聚类，B=300）=====')
np.random.seed(42)
firms = df['stkcd'].unique()
B_boot = 300
ab_boot = []
for i in range(B_boot):
    bfirms = np.random.choice(firms, size=len(firms), replace=True)
    bdf = pd.concat([df[df['stkcd'] == f] for f in bfirms]).drop_duplicates(subset=['stkcd', 'year'])
    bdf = bdf.set_index(['stkcd', 'year'])
    try:
        br2 = PanelOLS.from_formula('fc ~ dfi + ' + ' + '.join(controls) + ' + EntityEffects + TimeEffects',
                                    data=bdf, drop_absorbed=True).fit()
        br3 = PanelOLS.from_formula('patent ~ dfi + fc + ' + ' + '.join(controls) + ' + EntityEffects + TimeEffects',
                                    data=bdf, drop_absorbed=True).fit()
        ab_boot.append(br2.params['dfi'] * br3.params['fc'])
    except Exception:
        pass
ab_boot = np.array(ab_boot)
lo_boot, hi_boot = np.percentile(ab_boot, [2.5, 97.5])
print(f'  Bootstrap 间接效应均值={ab_boot.mean():.4f}, 95% CI=[{lo_boot:.4f}, {hi_boot:.4f}]')
print('  => 中介', '显著(区间不含0)' if (lo_boot > 0 or hi_boot < 0) else '不显著(区间含0)')

# ============ 8.3 行业属性细分（表7 行业细分）============
print('\n===== 表7 行业属性细分（双向固定效应）=====')
high_tech_codes = ['C39', 'I65', 'C27', 'C35', 'I64', 'C40', 'C38', 'C37']
df['high_tech'] = df['行业代码'].isin(high_tech_codes).astype(int)

def run_subgroup2(sub, name):
    sub = sub.set_index(['stkcd', 'year'])
    res = PanelOLS.from_formula('patent ~ dfi + ' + ' + '.join(controls) + ' + EntityEffects + TimeEffects',
                                data=sub, drop_absorbed=True, check_rank=False).fit(cov_type='clustered', cluster_entity=True)
    p = res.pvalues.get('dfi', np.nan)
    star = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
    print(f'  {name:<22} N={res.nobs:<6} dfi={res.params.get("dfi", np.nan):>8.4f} '
          f'(se={res.std_errors.get("dfi", np.nan):.4f}, p={p:.4f}) {star}')

mid = df[df['地区'] == '中'].copy()
run_subgroup2(mid[mid['high_tech'] == 1].copy(), '中部×高科技')
run_subgroup2(mid[mid['high_tech'] == 0].copy(), '中部×传统行业')
run_subgroup2(df[df['high_tech'] == 1].copy(), '全样本高科技')
run_subgroup2(df[df['high_tech'] == 0].copy(), '全样本传统行业')

print('\n===== 复现完成 =====')
print('以上结果对应论文中的表1-表8。')
