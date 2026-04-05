# -*- coding: utf-8 -*-
import streamlit as st
import folium
from streamlit_folium import st_folium
import pandas as pd
import numpy as np
import pickle
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib
import io

# ========== 设置中文字体 ==========
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

st.set_page_config(page_title="滨海绿盾", layout="wide")
st.title("🌿 滨海绿盾")
st.markdown("选择植被、输入波浪和地形参数，同时预测**波浪爬高**和**波高变化率（衰减率）**。")

# ========== 加载完整植被参数数据库 ==========
try:
    veg_df = pd.read_csv("vegetation_full.csv", encoding='gbk')
except:
    try:
        veg_df = pd.read_csv("vegetation_full.csv", encoding='utf-8')
    except FileNotFoundError:
        st.error("未找到 vegetation_full.csv 文件，请确保该文件存在于项目文件夹中。")
        st.stop()

# 删除全空列
veg_df = veg_df.dropna(axis=1, how='all')
# 清理列名中的空格和引号
veg_df.columns = veg_df.columns.str.strip().str.replace('"', '').str.replace('“', '').str.replace('”', '')
# 将第一列重命名为 'species'
veg_df.rename(columns={veg_df.columns[0]: 'species'}, inplace=True)

# ========== 植被水平分布范围（距离岸线，单位 m），岸线位于 x=20 m ==========
# 根据你之前提供的第一个表格
veg_horizontal = {
    "红海榄": (50, 500),
    "秋茄": (30, 350),
    "桐花树": (30, 100),
    "无瓣海桑": (50, 200),
    "白骨壤": (20, 150),
    "海漆": (100, 500),
    "卤蕨": (200, 800),
    "老鼠簕": (50, 200),
    "海菖蒲": (25, 1000),
}

# ========== 加载两个模型 ==========
try:
    with open("model.pkl", "rb") as f:
        model_runup = pickle.load(f)
    with open("model_rate.pkl", "rb") as f:
        model_rate = pickle.load(f)
except FileNotFoundError as e:
    st.error(f"模型文件缺失：{e}")
    st.stop()

# ========== 地形插值函数 ==========
def compute_terrain_features(points):
    points_sorted = sorted(points, key=lambda x: x[0])
    dists = [p[0] for p in points_sorted]
    depths = [p[1] for p in points_sorted]
    has_20 = any(abs(d-20) < 0.1 for d in dists)
    if not has_20:
        dists.append(20.0)
        depths.append(0.0)
        combined = sorted(zip(dists, depths), key=lambda x: x[0])
        dists, depths = zip(*combined)
    f = interp1d(dists, depths, kind='linear', fill_value='extrapolate')
    depth_500 = float(f(500))
    depth_750 = float(f(750))
    depth_100 = float(f(100))
    depth_0 = float(f(0))
    depth_1000 = float(f(1000))
    slope_100 = (depth_100 - depth_0) / 100.0
    slope_500 = (depth_500 - depth_0) / 500.0
    slope_1000 = (depth_1000 - depth_0) / 1000.0
    return depth_500, depth_750, slope_100, slope_500, slope_1000, f

# ========== 同时预测爬高和波高变化率 ==========
def predict_both(veg_name, wave_period_sec, wave_duration_min, wave_height, shallow_start, terrain_features):
    mask = veg_df["species"] == veg_name
    if not mask.any():
        raise ValueError(f"未找到植被种类：{veg_name}")
    veg_row = veg_df.loc[mask].iloc[0]
    depth_500, depth_750, slope_100, slope_500, slope_1000, _ = terrain_features

    # 爬高模型特征
    features_runup = {
        '水深_750m': depth_750,
        '水深_500m': depth_500,
        '原始波浪周期（s）': wave_period_sec,
        '根部拖曳力系数': veg_row["根部拖曳力系数"],
        '500m附近坡度': slope_500,
        '1000m附近坡度': slope_1000,
        '根部高度': veg_row["根部高度"],
        '植被': 1,
        '浅水区起点m': shallow_start,
        '冠部树枝数量': veg_row["冠部树枝数量"]
    }
    X_runup = pd.DataFrame([features_runup])
    runup = model_runup.predict(X_runup)[0]

    # 波高变化率模型特征
    crown_density = veg_row["冠部树枝数量"] / (veg_row["冠部高度"] * veg_row["冠部每根的平均直径"] + 1e-8)
    crown_drag = veg_row["冠部拖曳力系数"] * crown_density
    root_density = veg_row["根部树枝数量"] / (veg_row["根部高度"] * veg_row["根部每根的平均直径"] + 1e-8)
    root_drag = veg_row["根部拖曳力系数"] * root_density
    g = 9.8
    wave_steepness = wave_height / (g * wave_period_sec**2 + 1e-8)
    wave_period_min = wave_period_sec / 60.0

    features_rate = {
        '1000m附近坡度': slope_1000,
        '500m附近坡度': slope_500,
        '冠部阻力': crown_drag,
        '原始波浪周期（min）': wave_period_min,
        '水深_500m': depth_500,
        '根部高度': veg_row["根部高度"],
        '根部数量': veg_row["根部树枝数量"],
        '波陡': wave_steepness,
        '波浪原始持续时间（min）': wave_duration_min,
        '根部阻力': root_drag
    }
    X_rate = pd.DataFrame([features_rate])
    rate = model_rate.predict(X_rate)[0]
    return runup, rate

# ========== 地形剖面图函数（含植被分布） ==========
def plot_profile(interp_func, veg_name, runup_value=None):
    x = np.linspace(0, 1500, 1000)
    elevation = np.zeros_like(x)
    mask_seawall = x <= 20
    elevation[mask_seawall] = (20 - x[mask_seawall]) / 3.0
    mask_sea = x > 20
    depths_sea = interp_func(x[mask_sea])
    elevation[mask_sea] = -depths_sea

    fig, ax = plt.subplots(figsize=(12, 8), dpi=100)
    ax.plot(x, elevation, 'k-', linewidth=2, label='地形线')
    ax.fill_between(x, elevation, -10, where=(elevation>-10), color='lightblue', alpha=0.3, label='水下区域')
    ax.fill_between(x, elevation, elevation+0.5, where=(x<=20), color='gray', alpha=0.5, label='海堤')

    # 植被分布（绿色矩形）
    if veg_name in veg_horizontal:
        d_min, d_max = veg_horizontal[veg_name]
        x_start = 20 + d_min
        x_end = 20 + d_max
        x_start = max(20, x_start)
        x_end = min(1500, x_end)
        if x_start < x_end:
            mask_veg = (x >= x_start) & (x <= x_end)
            y_ground = elevation[mask_veg]
            # 植被高度（从CSV中读取冠部高度）
            veg_height = veg_df[veg_df["species"] == veg_name].iloc[0]["冠部高度"]
            # 每隔一定距离画一个矩形，避免太密
            step = 2
            indices = range(0, len(x[mask_veg]), step)
            for i in indices:
                xi = x[mask_veg].iloc[i] if hasattr(x[mask_veg], 'iloc') else x[mask_veg][i]
                yi = y_ground.iloc[i] if hasattr(y_ground, 'iloc') else y_ground[i]
                ax.add_patch(Rectangle((xi-1, yi), 2, veg_height,
                                       facecolor='green', alpha=0.4, edgecolor='none'))
            mid_x = (x_start + x_end) / 2
            mid_y = np.interp(mid_x, x, elevation) + veg_height + 0.2
            ax.text(mid_x, mid_y, veg_name, ha='center', fontsize=11,
                    bbox=dict(facecolor='white', alpha=0.7))

    # 波浪增水示意
    wave_start, wave_end = 20, 1000
    wave_x = np.linspace(wave_start, wave_end, 300)
    elev_wave = np.interp(wave_x, x, elevation)
    setup_line = np.linspace(0.5, 0, len(wave_x))
    wave_amplitude = 0.1 + 0.2 * (1 - (wave_x - wave_start) / (wave_end - wave_start))
    wave_osc = wave_amplitude * np.sin(2 * np.pi * (wave_x - wave_start) / 30)
    wave_top = setup_line + wave_osc
    wave_bottom = np.maximum(elev_wave, setup_line - wave_osc)
    ax.fill_between(wave_x, wave_top, wave_bottom, color='cyan', alpha=0.3, label='波浪波动范围')
    ax.plot(wave_x, setup_line, 'b--', linewidth=1.5, alpha=0.7, label='平均水位（波浪增水）')

    ax.axhline(y=0, color='gray', linestyle=':', linewidth=1.5, alpha=0.7, label='平均海平面 (0 m)')
    arrow_x = [1000, 800, 600, 400, 200]
    arrow_y = [0.2, 0.3, 0.4, 0.5, 0.6]
    for ax_, ay_ in zip(arrow_x, arrow_y):
        ax.annotate('', xy=(ax_-50, ay_), xytext=(ax_+50, ay_),
                    arrowprops=dict(arrowstyle='->', color='darkblue', lw=1.5))
    ax.text(900, 0.8, '波浪传播方向', fontsize=11, ha='center', color='darkblue')

    if runup_value is not None:
        runup_height = runup_value
        inland_distance = runup_height * 3
        x_runup_start = max(0, 20 - inland_distance)
        ax.hlines(y=runup_height, xmin=x_runup_start, xmax=20, colors='red', linestyles='-', linewidth=3, label=f'波浪爬高 = {runup_height:.2f} m')
        ax.annotate('', xy=(20, runup_height), xytext=(x_runup_start, runup_height),
                    arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
        ax.text((x_runup_start + 20)/2, runup_height + 0.15, f'爬高 {runup_height:.1f}m', ha='center', fontsize=11, color='red')

    ax.axvline(x=20, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.text(20, ax.get_ylim()[1]*0.92, '海岸线', ha='center', fontsize=11, color='red')
    for dist in [500, 1000, 1500]:
        ax.axvline(x=dist, color='gray', linestyle=':', linewidth=1, alpha=0.5)
        ax.text(dist, ax.get_ylim()[0]+0.3, f'{dist}m', ha='center', fontsize=9, color='gray')

    ax.set_xlabel('离岸距离 (m)', fontsize=12)
    ax.set_ylabel('高程 (m)', fontsize=12)
    ax.set_title(f'{veg_name} 植被分布区地形剖面及波浪爬高示意', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1500)
    ymin = min(elevation.min(), -5, runup_value-0.5 if runup_value else -5)
    ymax = max(elevation.max(), 8, runup_value+0.5 if runup_value else 8)
    ax.set_ylim(ymin-0.5, ymax+0.5)
    ax.legend(loc='upper right', fontsize=10, framealpha=0.8)
    fig.tight_layout()
    return fig

# ========== 侧边栏输入 ==========
st.sidebar.header("📝 输入参数")
veg_name = st.sidebar.selectbox("选择植被类型", veg_df["species"].tolist())

wave_height_options = [0.2, 0.3, 0.4, 0.5, 0.8, 1.0, 2.0, 3.0, 4.0]
wave_height = st.sidebar.selectbox("入射波高 (m)", wave_height_options, index=5)

wave_period_options = [1, 2, 3, 4]
wave_period = st.sidebar.selectbox("波浪周期 (s)", wave_period_options, index=1)

wave_duration_options = list(range(20, 38))
wave_duration = st.sidebar.selectbox("波浪持续时间 (min)", wave_duration_options, index=8)

shallow_start = st.sidebar.radio("浅水区起点 (m)", [20, 25], index=0)

st.sidebar.subheader("📐 地形参数（五个点，距离0~1500m）")
st.sidebar.markdown("请输入距离（米）和水深（米，正值），相邻点建议相距200m以上。系统会自动确保在距离20m处水深为0（海岸线）。")
points = []
for i in range(5):
    col1, col2 = st.sidebar.columns(2)
    with col1:
        dist = st.number_input(f"点{i+1} 距离(m)", key=f"dist_{i}", min_value=0.0, max_value=1500.0, value=100.0*i, step=50.0)
    with col2:
        depth = st.number_input(f"点{i+1} 水深(m)", key=f"depth_{i}", min_value=0.0, value=0.0, step=0.5)
    points.append((dist, depth))

if st.sidebar.button("📊 计算地形特征"):
    try:
        terrain_feats = compute_terrain_features(points)
        st.session_state["terrain_feats"] = terrain_feats
        st.sidebar.success("地形特征计算完成！")
    except Exception as e:
        st.sidebar.error(f"插值出错：{e}")

# 隐藏插值结果显示（注释掉）
# if "terrain_feats" in st.session_state:
#     tf = st.session_state["terrain_feats"]
#     st.sidebar.info(f"""
#     插值结果：
#     - 水深_500m: {tf[0]:.2f} m
#     - 水深_750m: {tf[1]:.2f} m
#     - 100m坡度: {tf[2]:.4f}
#     - 500m坡度: {tf[3]:.4f}
#     - 1000m坡度: {tf[4]:.4f}
#     """)

st.sidebar.markdown("---")
if st.sidebar.button("🚀 同时预测爬高与波高变化率", type="primary"):
    if "terrain_feats" not in st.session_state:
        st.sidebar.error("请先点击「计算地形特征」")
    else:
        try:
            runup, rate = predict_both(veg_name, wave_period, wave_duration, wave_height,
                                       shallow_start, st.session_state["terrain_feats"])
            st.sidebar.success(f"📈 波浪爬高：{runup:.2f} 米")
            st.sidebar.success(f"📊 波高变化率：{rate:.2%}")
            st.session_state["last_runup"] = runup
            st.session_state["last_rate"] = rate
        except Exception as e:
            st.sidebar.error(f"预测出错：{e}")

# ========== 主区域：彩色地形图 ==========
st.subheader("🗺️ 广东沿海区域地图")
image_path = "dem_color.png"
bounds = [[21.5, 112.5], [23.5, 114.5]]
m = folium.Map(location=[22.5, 113.5], zoom_start=9, tiles=None)
folium.raster_layers.ImageOverlay(image=image_path, bounds=bounds, opacity=0.9, name="彩色地形图", interactive=True, zindex=1).add_to(m)

longitudes = [113.0, 113.5, 114.0]
latitudes = [22.0, 22.5, 23.0]
lat_min, lat_max = 21.5, 23.5
lon_min, lon_max = 112.5, 114.5
for lon in longitudes:
    folium.PolyLine(locations=[(lat_min, lon), (lat_max, lon)], color='white', weight=1.5, opacity=0.6, dash_array='5,5').add_to(m)
    folium.map.Marker(location=[lat_max+0.05, lon], icon=folium.DivIcon(html=f'<div style="font-size: 10pt; color: white;">{lon}°E</div>')).add_to(m)
for lat in latitudes:
    folium.PolyLine(locations=[(lat, lon_min), (lat, lon_max)], color='white', weight=1.5, opacity=0.6, dash_array='5,5').add_to(m)
    folium.map.Marker(location=[lat, lon_min-0.08], icon=folium.DivIcon(html=f'<div style="font-size: 10pt; color: white;">{lat}°N</div>')).add_to(m)

sites = [("宝安区", 22.562, 113.823), ("南山区", 22.517, 113.947), ("南沙区", 22.749, 113.607), ("淇澳岛", 22.418, 113.635)]
for name, lat, lon in sites:
    folium.CircleMarker(location=[lat, lon], radius=12, popup=name, color='red', fill=True, fill_color='red', fill_opacity=0.6, weight=3, tooltip=name).add_to(m)

folium.LayerControl().add_to(m)
st_folium(m, width=650, height=480)

# ========== 地形剖面图区域 ==========
st.subheader("📈 地形剖面图（含植被分布、波浪增水及爬高）")
if "terrain_feats" in st.session_state:
    try:
        runup_val = st.session_state.get("last_runup", None)
        interp_func = st.session_state["terrain_feats"][5]
        fig = plot_profile(interp_func, veg_name, runup_value=runup_val)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        st.image(buf, width=1000)
        plt.close(fig)
    except Exception as e:
        st.error(f"生成剖面图失败：{e}")
else:
    st.info("请先在左侧输入地形点并点击「计算地形特征」，然后生成剖面图。")

if "last_runup" in st.session_state:
    rate = st.session_state.get("last_rate")
    if rate is not None:
        st.info(f"✨ 最新预测结果：在植被 **{veg_name}** 条件下，波浪爬高为 **{st.session_state['last_runup']:.2f} 米**，波高变化率为 **{rate:.2%}**")
    else:
        st.info(f"✨ 最新预测结果：在植被 **{veg_name}** 条件下，波浪爬高为 **{st.session_state['last_runup']:.2f} 米**")
# 将下面这段代码添加到 app.py 的最后

# 为了兼容阿里云函数计算的 WSGI 接口
def handler(environ, start_response):
    from werkzeug.wrappers import Request, Response
    from streamlit.web.bootstrap import load_config_options, run
    import sys
    import threading

    # 启动 Streamlit 服务器
    def run_streamlit():
        sys.argv = ["streamlit", "run", "app.py", "--server.port", "9000", "--server.address", "0.0.0.0"]
        run("app.py", "127.0.0.1", 9000, load_config_options([]), [], is_hello=False)

    thread = threading.Thread(target=run_streamlit)
    thread.start()

    # 等待 Streamlit 启动
    import time
    time.sleep(3)

    # 转发请求
    request = Request(environ)
    response = Response("OK", status=200, content_type='text/plain')
    return response(environ, start_response)