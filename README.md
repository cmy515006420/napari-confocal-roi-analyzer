# Confocal ROI Analyzer

Napari plugin for single-cell confocal image analysis.

这个仓库面向两类使用场景：

- 日常分析：只输入新的 `.tif` 原图，自动分割细胞、识别空泡、手工修正、重新统计、导出结果。
- 开发回归：可选使用本地 `gold_standard/` 中的参考标注图评估默认策略，但**运行时不依赖参考图**。

## 这是什么

Confocal ROI Analyzer 是一个基于 `napari` 的桌面插件，目标是帮助你分析单个细胞中的空泡和多通道信号，重点支持：

- 单细胞自动分割
- 空泡自动识别
- 直接在 napari 中手工修正 `cell mask` 和 `vacuole layer`
- 基于当前最新图层重新统计
- 导出对象明细、汇总结果和 overlay 图

## 当前功能

- 细胞自动分割：默认使用 `各通道最大值（max） + 放宽阈值 + 更强闭合补全`
- 空泡自动识别：默认使用 `balanced` 策略
- 多个空泡图层并存，不互相覆盖
- `当前编辑结果原样统计导出（默认）` 与 `按阈值过滤后统计导出` 分离
- 导出默认生成：
  - `*_vacuole_objects.xlsx`
  - `*_results.xlsx`
  - `*_overlay.png`
- 导出始终基于当前选中的最新 `cell layer` 和 `vacuole layer`

## 重要说明：公开仓库不包含实验数据

为了保护实验数据，这个公开仓库默认**不包含任何真实实验图像**。

也就是说：

- `sample_data/` 目录只保留说明文件，不保留真实样例图
- `gold_standard/` 目录只保留说明文件，不保留真实标注图
- `outputs/` 不会跟随仓库发布

如果你要本地分析，请把你自己的图像放到本地目录里再运行，不需要把这些数据提交到 Git。

## 最简单使用方法

如果你只想先把软件跑起来，照着下面 4 步做就可以：

### 1. 打开终端，克隆仓库并进入项目目录

```bash
git clone https://github.com/cmy515006420/napari-confocal-roi-analyzer.git
cd napari-confocal-roi-analyzer
```

### 2. 安装环境

```bash
./scripts/dev_setup.sh
```

### 3. 启动 napari

```bash
./scripts/run_napari.sh
```

### 4. 在 napari 里使用

1. 打开你自己的 `.tif`
2. 打开插件：
   `Plugins -> Confocal ROI Analyzer (confocal-roi-analyzer)`
3. 点击：
   - `自动分割细胞`
   - `运行空泡分析`
4. 如果需要，直接手工修改：
   - `cell mask`
   - `vacuole layer`
5. 点击：
   - `按当前图层重新统计`
   - `导出结果`

如果你只想确认软件能不能正常打开，可以先运行：

```bash
./scripts/smoke_plugin.sh
```

这个命令不需要任何实验图，会用内置的合成测试图自动跑一遍插件。

## 完整安装与验证

### 1. 创建环境

```bash
./scripts/dev_setup.sh
```

### 2. 运行测试

```bash
./scripts/test.sh -q
```

### 3. 运行 smoke check

```bash
./scripts/smoke_plugin.sh
```

说明：

- smoke test 现在使用**合成测试图像**
- 不依赖 `sample_data/`
- 这样即使仓库里没有任何实验数据，项目仍然可以安装和自测

### 4. 启动 napari

```bash
./scripts/run_napari.sh
```

然后在 napari 中打开：

`Plugins -> Confocal ROI Analyzer (confocal-roi-analyzer)`

## 日常使用：只需要 `.tif`

正常使用时，你只需要新的 `.tif` 原图。

推荐流程：

1. 启动 napari
2. 打开你的 `.tif`
3. 打开插件面板
4. 选择 `图像图层`
5. 点击 `自动分割细胞`
6. 点击 `运行空泡分析`
7. 必要时在 napari 中手工修改：
   - `*_cell_mask`
   - `*_vacuole_mask_*`
8. 点击 `按当前图层重新统计`
9. 点击 `导出结果`

日常运行时：

- 不会读取 `gold_standard/`
- 不需要参考 `.png` 标注图
- 只依赖当前打开的 `.tif` 和你当前编辑后的图层

## 导出文件

默认导出只保留 3 个主要文件：

- `YYYYMMDD_HHMMSS_<image_name>_vacuole_objects.xlsx`
- `YYYYMMDD_HHMMSS_<image_name>_results.xlsx`
- `YYYYMMDD_HHMMSS_<image_name>_overlay.png`

其中：

- `vacuole_objects.xlsx`
  - `vacuole_objects`
  - `summary`
- `results.xlsx`
  - `summary`
  - `metadata`
  - `cell_summary`
  - `channel_summary`
- `overlay.png`
  - 当前原图 + 最新 cell mask + 当前用于统计的 vacuole layer

## 当前默认策略

当前默认策略来自 `gold_standard` 回归，不是运行时现场拟合出来的。

- 细胞分割：`各通道最大值（max） + 放宽阈值（0.85 x Otsu） + closing=6 + dilation=2`
- 空泡识别：`balanced`
- 默认分析通道：`0`

相对于上一版默认策略（`previous_default`），当前默认策略在现有 gold-standard 回归中提升为：

- `cell Dice`: `0.7942 -> 0.8403`
- `cell IoU`: `0.6686 -> 0.7368`
- `vacuole Dice`: `0.4985 -> 0.5245`
- `vacuole IoU`: `0.3518 -> 0.3750`
- `vacuole object F1`: `0.4437 -> 0.4508`
- `mean_count_abs_error`: `17.4 -> 16.4`
- `mean_total_area_abs_error_px`: `4048.0 -> 3517.4`

## gold_standard：只用于开发 / 回归

如果你在本地有同名配对的：

- `xxx.tif`
- `xxx.png`

并且 `png` 中：

- 深红边界 = cell reference
- 浅蓝边界 = vacuole reference

那么你可以把它们放到本地 `gold_standard/` 中运行回归。

运行方式：

```bash
source .venv/bin/activate
python scripts/gold_regression.py
```

运行后会生成：

- `gold_standard/derived_masks/`
- `gold_standard/reports/regression_report.md`
- `gold_standard/reports/config_summary.csv`
- `gold_standard/reports/per_image_metrics.csv`
- `gold_standard/reports/reference_checks/`

用途：

- 比较默认策略和候选策略
- 看哪几张图误差最大
- 分析哪些图是弱边界、漏检、误检、完整腔体填充不足
- 帮我们继续调默认参数

再次强调：

- `gold_standard/` 只属于开发和回归工具
- 不是日常分析必须输入
- 公开仓库默认不包含这些参考数据

## 仓库结构

- `src/confocal_roi_analyzer/`
  - 插件代码
- `scripts/`
  - 本地开发、测试、smoke、gold regression 脚本
- `tests/`
  - 单元测试、workflow 测试、gold regression 测试
- `sample_data/`
  - 仅保留说明文件，供你本地放入自己的测试图
- `gold_standard/`
  - 仅保留说明文件，供你本地放入自己的回归数据

## 本地开发命令

```bash
git clone https://github.com/cmy515006420/napari-confocal-roi-analyzer.git
cd napari-confocal-roi-analyzer
./scripts/dev_setup.sh
./scripts/test.sh -q
./scripts/smoke_plugin.sh
./scripts/run_napari.sh
```

## 当前边界

- 当前主要面向 2D 单层或简单多通道 2D 图像
- 更复杂的 z-stack / 3D 工作流还没有实现
- 自动识别已经通过 gold-standard 做过一轮收敛，但在弱边界、密集小空泡、裂缝干扰图上仍然可能需要手工修正

## 数据与隐私建议

如果你打算把这个仓库公开到 GitHub，建议保持下面的习惯：

- 不要提交真实实验图
- 不要提交本地导出结果
- 不要提交本地 `gold_standard` 标注图
- 只提交代码、脚本、测试和文档

## 发布前建议

在真正 push 到 GitHub 之前，建议你再确认这 3 件事：

1. 仓库名
2. 公开 / 私有
3. `gold_standard/` 是否仍然只保留空目录说明，而不包含真实数据
