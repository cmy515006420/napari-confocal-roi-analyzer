# Confocal ROI Analyzer

Napari plugin for single-cell confocal ROI analysis with editable masks and structured export.

这个项目面向两类场景：

- 日常分析：只输入新的 `.tif` 原图，自动分割细胞、自动识别空泡、允许手工修正，然后导出结果。
- 开发回归：可选使用本地 `gold_standard/` 参考标注图评估和改进默认识别策略，但**运行时不依赖参考图**。

## What This Plugin Does

Confocal ROI Analyzer 用来做单细胞 confocal 图像分析，重点是：

- 自动分割单个细胞范围
- 自动识别细胞内空泡
- 直接在 napari 中手工修改 `cell mask` 和 `vacuole layer`
- 基于当前最新图层重新统计
- 导出对象明细、汇总结果和 overlay 图

## What You Need To Prepare

日常使用时，你只需要准备自己的 `.tif` 图像。

你**不需要**：

- 参考 `.png` 标注图
- `gold_standard/` 数据
- `sample_data/` 示例图

## Data Privacy

这个公开仓库**不包含任何真实实验数据**。

为了保护实验数据，公开仓库默认不保留：

- 真实 confocal 原图
- 手工标注参考图
- 导出结果
- 本地 gold-standard 数据

仓库中保留的只有：

- 代码
- 安装脚本
- 测试
- 文档
- 空目录说明文件

## Quick Start

如果你第一次使用，直接复制下面几行命令就可以：

```bash
git clone https://github.com/cmy515006420/napari-confocal-roi-analyzer.git
cd napari-confocal-roi-analyzer
./scripts/dev_setup.sh
./scripts/run_napari.sh
```

然后在 napari 里这样做：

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

## Fast Self-Check

如果你想先确认插件能不能正常启动，而不想马上拿真实图测试，可以先运行：

```bash
./scripts/smoke_plugin.sh
```

这个命令会使用内置的**合成测试图像**完成一次插件 smoke check，不依赖任何实验数据。

## Daily Workflow

日常分析时，推荐按这个顺序操作：

1. 启动 napari：
   ```bash
   ./scripts/run_napari.sh
   ```
2. 打开新的 `.tif`
3. 选择 `图像图层`
4. 点击 `自动分割细胞`
5. 点击 `运行空泡分析`
6. 必要时手工修改：
   - `*_cell_mask`
   - `*_vacuole_mask_*`
7. 点击 `按当前图层重新统计`
8. 点击 `导出结果`

日常运行时：

- 不会读取 `gold_standard/`
- 不需要参考 `.png`
- 只依赖你当前打开的 `.tif` 和你当前编辑后的图层

## Exported Files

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
  - 当前原图 + 最新 `cell mask` + 当前用于统计的 `vacuole layer`

## Current Default Strategy

当前默认策略来自本地 `gold_standard` 回归，不是运行时现场拟合出来的。

- 细胞分割：
  - `各通道最大值（max）`
  - `0.85 x Otsu`
  - `closing = 6`
  - `dilation = 2`
- 空泡识别：
  - `balanced`
- 默认分析通道：
  - `0`

相对上一版默认策略（`previous_default`），当前默认策略在现有 gold-standard 回归中的平均改进为：

- `cell Dice`: `0.7942 -> 0.8403`
- `cell IoU`: `0.6686 -> 0.7368`
- `vacuole Dice`: `0.4985 -> 0.5245`
- `vacuole IoU`: `0.3518 -> 0.3750`
- `vacuole object F1`: `0.4437 -> 0.4508`
- `mean_count_abs_error`: `17.4 -> 16.4`
- `mean_total_area_abs_error_px`: `4048.0 -> 3517.4`

## Installation And Validation

如果你想完整验证本地环境，可以运行：

```bash
git clone https://github.com/cmy515006420/napari-confocal-roi-analyzer.git
cd napari-confocal-roi-analyzer
./scripts/dev_setup.sh
./scripts/test.sh -q
./scripts/smoke_plugin.sh
./scripts/run_napari.sh
```

说明：

- `./scripts/test.sh -q` 运行自动化测试
- `./scripts/smoke_plugin.sh` 使用合成图像做插件级自测
- `./scripts/run_napari.sh` 启动 napari 本地使用

## gold_standard: Development / Regression Only

如果你在本地有同名配对的：

- `xxx.tif`
- `xxx.png`

并且 `png` 中：

- 深红边界 = cell reference
- 浅蓝边界 = vacuole reference

那么你可以把它们放到本地 `gold_standard/` 中做开发回归。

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
- 找出细胞弱边界、空泡漏检、误检、裂缝干扰等问题
- 帮助继续优化默认参数

再次强调：

- `gold_standard/` 只用于开发 / 回归 / 评估
- 不属于日常分析运行时输入
- 公开仓库默认不包含这些参考数据

## Repository Layout

- `src/confocal_roi_analyzer/`
  - napari 插件代码
- `scripts/`
  - 环境准备、测试、smoke、napari 启动、gold regression 脚本
- `tests/`
  - 单元测试、workflow 测试、gold regression 测试
- `sample_data/`
  - 仅保留说明文件，供你本地放入自己的测试图
- `gold_standard/`
  - 仅保留说明文件，供你本地放入自己的回归数据

## Public Release Policy

如果你也想把自己的 fork 公开发布，建议保持下面的习惯：

- 不要提交真实实验图
- 不要提交导出结果
- 不要提交本地 `gold_standard` 标注图
- 只提交代码、脚本、测试和文档

## Current Limitations

- 当前主要面向 2D 单层或简单多通道 2D 图像
- 更复杂的 z-stack / 3D 工作流还没有实现
- 自动识别已经通过一轮 gold-standard 收敛，但在弱边界、密集小空泡、裂缝干扰图上仍可能需要手工修正

## License

MIT License. See [LICENSE](LICENSE).
