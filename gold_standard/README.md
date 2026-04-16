# gold_standard

这个目录在公开仓库中**不包含任何真实 gold-standard 标注数据**。

如果你想在本地跑回归评估，请把同名配对文件放到这里：

- `xxx.tif`：原始图像
- `xxx.png`：手工标注图

当前约定：

- 深红边界 = 细胞范围
- 浅蓝边界 = 空泡范围

运行：

```bash
source .venv/bin/activate
python scripts/gold_regression.py
```

脚本会在本地生成：

- `gold_standard/derived_masks/`
- `gold_standard/reports/`

这些文件也只建议本地使用，不建议公开提交。
