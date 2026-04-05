import numpy as np
import matplotlib.pyplot as plt
import rasterio

# 打开裁剪后的 DEM 文件
with rasterio.open("clipped_dem.tif") as src:
    dem = src.read(1)  # 读取第一波段（高程数据）
    
    # 处理无效值（通常为 -32768 或很大的负数），将其设为 NaN
    dem = np.where(dem < -1000, np.nan, dem)
    
    # 创建彩色地形图
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(dem, cmap='terrain', interpolation='bilinear')
    plt.colorbar(im, ax=ax, label='Elevation (m)')
    ax.set_title('Guangdong Coastal Topography')
    ax.axis('off')   # 隐藏坐标轴
    
    # 保存为图片（高分辨率）
    plt.savefig('dem_color.png', dpi=150, bbox_inches='tight', pad_inches=0)
    plt.close()

print("彩色地形图已保存为 dem_color.png")