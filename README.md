# 矢量描摹

把位图（PNG、JPG、WebP、BMP、TIFF）描摹成彩色 SVG。全部在本机用 CPU 计算，不联网，不调用 API，也不使用 AI 模型。

适合插画、海报、线稿和文字；柔和渐变多的照片会出现色带。

## 效果

每张图左边是原图，右边是转换出的 SVG。均使用默认 `medium` 档加 `--gradient`，与网页界面的设置相同。

**2D 插画**：2733 条路径，0.8 MB（[打开 SVG](examples/2d.svg)）

![2D 插画：左为原图，右为 SVG](examples/2d.jpg)

**3D 渲染**：9541 条路径，2.6 MB（[打开 SVG](examples/3d.svg)）

![3D 渲染：左为原图，右为 SVG](examples/3d.jpg)

**真实照片**：14041 条路径，3.2 MB（[打开 SVG](examples/real.svg)）。主体清楚，虚化背景会出现色带。

![真实照片：左为原图，右为 SVG](examples/real.jpg)

示例原图由 AI 生成，仅用于演示；转换过程本身不使用 AI。

## 安装

需要 Python 3（开发和测试环境为 Windows 11、Python 3.13）。

```
pip install -r requirements.txt
```

## 网页界面

Windows 双击 `启动.bat`，其他系统运行：

```
python app.py
```

浏览器会自动打开。拖入图片，点“一键转换”，SVG 保存到 `output` 文件夹。服务只监听 `127.0.0.1`。

## 命令行

```
python vectorize.py 图.png                        # 在原图旁生成 图.svg
python vectorize.py 图片文件夹 -o output           # 批量转换
python vectorize.py 图.png --detail high          # low / medium / high / ultra
python vectorize.py 图.png --gradient             # 大色块用线性渐变填充
python vectorize.py 图.png --palette 64           # 限制颜色数
python vectorize.py 图.png --compare              # 另存对比图并报告 PSNR，需 pip install skia-python
```

`python vectorize.py -h` 可查看全部参数。

## 工作原理

1. **预处理**：双边滤波去纹理，把抗锯齿过渡像素归到边缘两侧的颜色。
2. **分割**：在 Lab 空间用 k-means 过分割，再按 Mumford-Shah 代价合并相邻区域。
3. **边界精修**：在 2 倍网格上重新判定边界像素的归属。
4. **叠放**：在三块交汇处，让轮廓贯穿而过的色块在上层；下层向上层底下外扩，避免露缝。
5. **描边**：按边缘剖面把轮廓移到亚像素位置，找出角点，再用最小二乘拟合三次贝塞尔曲线。
6. **填色**：按像素覆盖率最小二乘反解每块的颜色。

## 已知限制

- 一两个像素宽的细节可能被简化，纸纹等细微纹理会被抹平。
- 半透明像素只会变成全透明或不透明。
- 色块按颜色划分，不按物体分组。

## 作者

AI熊叔鼠 · [B站主页](https://space.bilibili.com/482998334)

## 许可证

[MIT](LICENSE)
