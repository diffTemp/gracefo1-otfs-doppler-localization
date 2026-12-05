"""Single quantitative comparison panel, one paired realization, no smoothing.

Figure contract: show the observed convergence and final horizontal error of
7/14-day TLE end-to-end receivers; do not claim an ordering before computing it.
7.2 x 4.3 inch white canvas, editable vector PDF plus 300 dpi PNG; source CSV.
"""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from common import ROOT,dump,digest

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'results_pilot');args=parser.parse_args();out=args.out
    meta=json.loads((ROOT/'data/pass.json').read_text())
    run=json.loads((out/'run_manifest.json').read_text());assert run['status']=='complete'
    rows=list(csv.DictReader((out/'positions.csv').open()))
    summary=json.loads((out/'position_summary.json').read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'legend.frameon':False})
    fig,ax=plt.subplots(figsize=(7.2,4.3),layout='constrained')
    for key,color,style in [('tle7','#2166AC','-'),('tle14','#B35806','--')]:
        selected=[r for r in rows if r['group']==key]
        x=np.array([float(r['elapsed_s']) for r in selected])
        y=np.array([float(r['horizontal_error_km']) if r['status']=='ok' else np.nan for r in selected])
        actual_age=meta['selected_tles'][key]['age_days']
        final=f'{y[-1]:.3f} km' if np.isfinite(y[-1]) else 'failed'
        ax.plot(x,y,color=color,linestyle=style,lw=1.5,label=f'{actual_age:.3f}-day TLE | final: {final}')
    ax.set(xlabel='Elapsed observation time (s)',ylabel='Horizontal position error (km)',xlim=(0,meta['duration_s']),ylim=(0,None))
    ax.grid(alpha=.18);ax.legend(loc='best',fontsize=9)
    ax.set_title('SWARM-C / Fengtai: OTFS DD-pilot localization',loc='left',fontsize=12)
    fig.suptitle('30 dB AWGN | same received IQ | one paired realization',fontsize=9,color='#555555')
    for extension in ('png','pdf'):
        fig.savefig(out/f'position_error_comparison.{extension}',dpi=300)
    plt.close(fig)
    dump(out/'figure_metadata.json',dict(source_csv_sha256=digest(out/'positions.csv'),script_sha256=digest(Path(__file__)),replicates=1,metric='sqrt(East_error^2 + North_error^2), ENU at Fengtai, km',smoothing=False,failure_policy='NaN gaps',backend='Python matplotlib',formats=['PNG','PDF']))
    table='\n'.join(f"| {meta['selected_tles'][k]['age_days']:.6f} 天 | {summary[k]['solution_count']} | {summary[k]['failed_count']} | {summary[k]['last_valid']['horizontal_error_km']:.6f} | {summary[k]['boundary_count']} | {summary[k]['ill_conditioned_count']} |" if summary[k]['last_valid'] else f'| {k} | 0 | {summary[k]["failed_count"]} | 无解 | 0 | 0 |' for k in ('tle7','tle14'))
    text=f'''# SWARM-C OTFS 多普勒定位结果

POD 日期按 UTC 解释。最高仰角的完整几何可见过境：{meta['start_utc']} 至 {meta['end_utc']}，时长 {meta['duration_s']:.3f} s，最高仰角 {meta['peak_elevation_deg']:.3f}°。仰角门限 0°，不计地形遮挡。

本次实际生成 {run['expected_frames']} 帧，单次 30 dB AWGN；两组预补偿处理完全相同的接收 IQ。定位输入是 TLE 预测多普勒与 OTFS 延迟–多普勒域嵌入导频残余频移之和。载频 2 GHz，采样率 122.88 MHz，1024×128 OTFS、16-QAM、LDPC，每 0.2 s 一帧。

| TLE 实际年龄 | 有效定位历元 | 失败历元 | 最后有效水平误差/km | 边界命中 | 病态标记 |
|---|---:|---:|---:|---:|---:|
{table}

接收状态：`{json.dumps(run['receiver_counts'],ensure_ascii=False)}`。最后有效值是否为终点有效值，见 `position_summary.json` 的 `terminal_valid`。图中失败处留空。

![定位误差](position_error_comparison.png)

## 观测与解算

POD 与丰台真值生成距离、分数时延和连续载波相位。基带信道为 y(t)=s(t−τ(t))exp[−j2πfc(τ(t)−τ0)]+n(t)，τ=距离/c；卫星位置采用接收时刻的几何模型，不另加卫星光行时迭代或相对论项。接收窗口由 TLE、整个搜索区域及固定 500 km 轨道不确定性余量决定。接收捕获从 IQ 能量和训练相关得到，不能读取生成器的到达索引。

两组分别使用约 7 天、14 天旧 TLE，以 116°E、40°N、椭球高 50 m 为共同预补偿参考点。先去除预测载波相位，再反演延时时间轴。DD 导频测频结果通过原接收时间尺度恢复：f_obs=f_TLE,ref+(1−dτ_ref/dt)f_residual。测量时刻为有效载荷中导频采样的中心时刻。

WLS 用本组 TLE 累积全部有效频率观测，估计经度、纬度和加性常值频偏，高度已知为 50 m。搜索区域 113–119°E、37–43°N；频偏 ±6 kHz。30 s 后每秒输出一次，至少 30 帧。0.25°网格、多起点和热启动按观测残差选解，不以真值挑选分支。观测方差来自导频保护区残差及其频率灵敏度，不代表星历误差或定位置信区间。

丰台 (116.294567°E,39.849772°N,50 m) 是仿真参考点，并非实测天线坐标，仅用于信号生成和事后 ENU 误差计算。噪声种子 20261118+帧号；已知 UTC 发射计划、理想采样时钟，正式数据未注入独立硬件频偏。没有增加多径、大气或独立相位噪声。此处评估真实 OTFS 波形的同步及测频链路；本次不将 BER 或完整 LDPC 解码作为交付指标。

## 数据来源和复现

POD 来自 ESA SP3CCOM_2_ 0203；GPS→UTC 在本日期减 18 s，位置 km→m，速度 dm/s→m/s。TLE 来自固定提交 SOrbitBench 公开镜像，原库注明 Space-Track，未直接登录 Space-Track 认证。选择截止过境起点前 7/14 天最近的 TLE，不按误差大小选择。

SGP4 WGS72，TEME→ITRS 使用历史 IERS-B；POD 为 IGS20，没有额外实现框架 Helmert 变换。完整来源、哈希和实际 TLE 历元位于 `../data/download_manifest.json`、`../data/pass.json`。

原始观测在 `observations.csv`，逐秒定位在 `positions.csv`，每帧状态和输入 IQ 哈希在 `frames/`。首、中、末及失败帧 IQ 在 `iq/`，其余可按固定输入重生成。图为一次配对实验，不是 Monte Carlo RMSE，也不保证两周旧 TLE 必然更差。
'''
    (out/'RESULTS.md').write_text(text,encoding='utf-8')

if __name__=='__main__':main()
