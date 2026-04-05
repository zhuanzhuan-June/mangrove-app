import rasterio
from rasterio.mask import mask
import geopandas as gpd
from shapely.geometry import box

# ====== 请修改这里的文件名 ======
input_tif = "广东省.tif"   # 改成你实际的tif文件名，比如 "srtm_guangdong.tif"
output_tif = "clipped_dem.tif"

# 新的裁剪范围
minx, maxx = 112.5, 114.5
miny, maxy = 21.5, 23.5
bbox = box(minx, miny, maxx, maxy)

# 转为GeoDataFrame
geo = gpd.GeoDataFrame({'geometry': [bbox]}, crs="EPSG:4326")

# 裁剪并保存
with rasterio.open(input_tif) as src:
    out_image, out_transform = mask(src, geo.geometry, crop=True)
    out_meta = src.meta.copy()
    out_meta.update({
        "driver": "GTiff",
        "height": out_image.shape[1],
        "width": out_image.shape[2],
        "transform": out_transform
    })
    with rasterio.open(output_tif, "w", **out_meta) as dest:
        dest.write(out_image)

print(f"裁剪完成，已保存为 {output_tif}")