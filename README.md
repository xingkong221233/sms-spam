# 垃圾短信识别（SMS Spam Classification）

《深度学习实践》基础题 2：识别短信是否为垃圾短信（ham / spam）。

## 数据

- 来源：UCI SMS Spam Collection（经 justmarkham 教程镜像分发），`data/raw/sms.tsv`，制表符分隔，无表头。
- 规模：5574 条，ham 4827 / spam 747（spam 约 13.4%）。
- 注意：文本中含双引号，解析时按首个制表符手工切分，不用 CSV 解析器。
- 预处理（`src/prepare_data.py`）：
  - 标签统一小写、去首尾空白、合并内部空白
  - 去重（完全相同的 text 只保留一条）
  - 删除同一 text 对应不同标签的冲突样本（防标签噪声）
  - 分层划分 train / val / test = 80% / 10% / 10%，固定 seed=42
  - 统计结果写入 `results/data_stats.json`（含 token 长度分位数，用于确定 max_len）

## 结构

```
sms_spam/
├─ data/raw/sms.tsv           原始数据
├─ data/processed/            train.csv / val.csv / test.csv
├─ src/common.py              指标、混淆矩阵、训练曲线、目录常量
├─ src/prepare_data.py        清洗 + 去重 + 分层划分
├─ src/run_baselines.py       TF-IDF + NB / LR / LinearSVC
├─ src/textcnn.py             分词、词表、TextCNN、BiLSTM
├─ src/train_nn.py            神经网络训练（早停 + 保存最优）
├─ src/compare.py             汇总所有 metrics_*.json → 表格 + 柱状图
├─ results/                   指标 json、混淆矩阵、曲线、对比图
└─ models/                    最优模型权重（不入 git）
```

## 环境（WSL2，CPU）

```bash
python3 -m venv ~/.venvs/dl_hw
~/.venvs/dl_hw/bin/pip install -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple
~/.venvs/dl_hw/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
~/.venvs/dl_hw/bin/pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 运行（在项目根目录）

```bash
~/.venvs/dl_hw/bin/python -m src.prepare_data
~/.venvs/dl_hw/bin/python -m src.run_baselines
~/.venvs/dl_hw/bin/python -m src.train_nn --model cnn --epochs 15
~/.venvs/dl_hw/bin/python -m src.train_nn --model lstm --epochs 15
~/.venvs/dl_hw/bin/python -m src.compare
```

## 实验矩阵（写报告用）

- 基线：TF-IDF(1-2gram) + MultinomialNB / LogisticRegression / LinearSVC
- 深度模型：TextCNN（kernel 3/4/5，各 100 滤波器）、BiLSTM（max+mean pooling）
- 可选消融（改参数直接跑，结果 json 文件名用 `--tag` 区分）：
  - `--weighted`：类别加权损失（spam 只占 13%，观察 recall 变化）
  - `--max-len 32 / 64 / 96`：截断长度
  - `--lr 1e-4 / 1e-3`、`--emb-dim 50 / 100 / 200`、`--dropout 0.3 / 0.5`
  - 基线 `--balanced`：class_weight='balanced' 对照
- 产出：每个模型一个 `results/metrics_<tag>.json`、混淆矩阵、分类报告、训练曲线；`comparison.png/md` 为总对比。

## 说明

- 代码为自主实现（PyTorch 定义模型与训练循环；sklearn 仅用于 TF-IDF 与基线分类器）。
- 所有标签、图表文字用英文，避免 matplotlib 中文字体缺失问题。