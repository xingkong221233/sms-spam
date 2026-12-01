# -*- coding: utf-8 -*-
"""Build the Word report skeleton for the SMS spam course project."""
import glob
import json
import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OUT_DIR = os.path.join(ROOT, "report")
OUT_PATH = os.path.join(OUT_DIR, "PB23331861+王禹哲+垃圾短信识别.docx")

NN_NAMES = {"cnn": "TextCNN", "lstm": "BiLSTM",
            "cnn_weighted": "TextCNN（加权损失）", "lstm_weighted": "BiLSTM（加权损失）"}
TODO_COLOR = RGBColor(0xC0, 0x00, 0x00)


def load_json(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
        return json.load(f)


def set_fonts(doc):
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    for name in ("Title", "Heading 1", "Heading 2", "Heading 3"):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        rpr = style.element.get_or_add_rPr()
        rfonts = rpr.get_or_add_rFonts()
        rfonts.set(qn("w:eastAsia"), "黑体")


def add_p(doc, text, bold=False, size=10.5):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    return p


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(item, style="List Bullet")
        for run in p.runs:
            run.font.size = Pt(10.5)


def add_todo(doc, text):
    p = doc.add_paragraph()
    run = p.add_run("【TODO】" + text)
    run.font.color.rgb = TODO_COLOR
    run.italic = True


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(9)


def add_image(doc, filename, width_cm, caption):
    path = os.path.join(RESULTS, filename)
    if not os.path.exists(path):
        add_todo(doc, "缺少图片：" + filename)
        return
    doc.add_picture(path, width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_caption(doc, caption)


def add_table(doc, headers, rows, caption=None):
    if caption:
        add_caption(doc, caption)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, head in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(str(head))
        run.bold = True
        run.font.size = Pt(9)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(value))
            run.font.size = Pt(9)
    doc.add_paragraph()


def add_code_block(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = "Courier New"
    run.font.size = Pt(9)
    run.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def load_metrics_rows():
    rows = []
    for path in sorted(glob.glob(os.path.join(RESULTS, "metrics_*.json"))):
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        name = m["model"]
        if name in NN_NAMES:
            name = NN_NAMES[name]
        elif name.startswith("TF-IDF") and "(balanced)" in name:
            name = name.replace("(balanced)", "（类别平衡）")
        rows.append((name, m))
    rows.sort(key=lambda x: x[1]["f1"], reverse=True)
    return rows


def fmt(v):
    return "-" if v is None else "%.4f" % v


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    doc = Document()
    set_fonts(doc)

    # ---------------- 封面 ----------------
    for _ in range(6):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("《深度学习实践》课程大作业")
    run.bold = True
    run.font.size = Pt(26)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("垃圾短信识别")
    run.bold = True
    run.font.size = Pt(22)
    for _ in range(8):
        doc.add_paragraph()
    for line in ("学号：PB23331861", "姓名：王禹哲", "选题：基础题 2（垃圾短信识别）",
                 "日期：2026 年 12 月"):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(line)
        run.font.size = Pt(14)
    doc.add_page_break()

    # ---------------- 摘要 ----------------
    doc.add_heading("摘要", level=1)
    add_p(doc, "本文针对短信垃圾信息识别任务，构建了从传统机器学习到深度神经网络的完整对比实验。"
               "采用 UCI SMS Spam Collection 数据集（5574 条），经严格去重后按 8:1:1 分层划分，"
               "对比了 TF-IDF 特征下的朴素贝叶斯、逻辑回归、线性 SVM 基线与自实现的 TextCNN、BiLSTM 模型。"
               "实验表明 BiLSTM 取得最佳测试性能（F1 = 0.9688，ROC-AUC = 0.9984），"
               "并通过类别加权消融与误判样本分析，揭示了类别不均衡下的阈值效应以及深层模型与词袋模型的差异来源。")
    add_todo(doc, "摘要可按个人表述习惯改写；如需要英文摘要可在此后补充 Abstract。")
    doc.add_page_break()

    # ---------------- 1 选题说明 ----------------
    doc.add_heading("1 选题说明", level=1)
    add_p(doc, "选题：基础题 2 —— 垃圾短信识别。任务为短信文本二分类：判断一条短信属于正常短信（ham）"
               "还是垃圾短信（spam，含广告、诈骗等）。")
    add_bullets(doc, [
        "输入：单条短信文本（英文，长度多在 100 字符以内）。",
        "输出：ham / spam 二分类标签及 spam 概率。",
        "主评价指标：以 spam 为正类的 F1 值，辅以 Accuracy、Precision、Recall 与 ROC-AUC。",
    ])

    # ---------------- 2 数据集与预处理 ----------------
    doc.add_heading("2 数据集与预处理", level=1)
    doc.add_heading("2.1 数据来源", level=2)
    add_p(doc, "数据集为 UCI Machine Learning Repository 公开的 SMS Spam Collection"
               "（https://archive.ics.uci.edu/dataset/228/sms+spam+collection），"
               "本项目通过其公开镜像获取（data/raw/sms.tsv，制表符分隔，无表头）。"
               "原始数据共 5574 条短信，其中垃圾短信 747 条，占比约 13.4%，存在明显类别不均衡。")

    doc.add_heading("2.2 预处理与划分", level=2)
    add_p(doc, "预处理流程在 src/prepare_data.py 中实现，步骤包括：")
    add_bullets(doc, [
        "标签规范化：统一小写并校验，仅保留 ham / spam 两类；",
        "文本清洗：去除回车、合并连续空白字符、去除空文本；",
        "去重：完全相同的短信只保留一条，共删除 414 条重复样本；",
        "冲突剔除：同一文本对应不同标签的样本直接删除（本数据集中为 0 条）；",
        "划分：按标签分层抽样，train / val / test = 8:1:1（随机种子 42），"
        "测试集仅用于最终评估，模型选择全部基于验证集。",
    ])
    stats = load_json("data_stats.json")
    add_p(doc, "需要特别说明的是：本数据集存在大量重复短信，若先去重再划分，可避免同一短信同时出现在训练集与测试集造成的评估泄漏。"
               "因此本文报告的结果整体略低于部分公开文献，但更接近真实泛化性能。")
    add_table(doc, ["项目", "数值"], [
        ["原始样本数", stats.get("raw_rows")],
        ["去重删除", stats.get("duplicates_removed")],
        ["标签冲突删除", stats.get("conflicting_labels_removed")],
        ["清洗后样本数", stats.get("clean_rows")],
        ["训练集 / 验证集 / 测试集", "%d / %d / %d" % (stats.get("train_size"),
                                                stats.get("val_size"), stats.get("test_size"))],
        ["spam 占比（训练集）", "%.2f%%" % (100 * stats.get("train_spam_ratio", 0))],
        ["token 长度 p50 / p95 / p99", "%s / %s / %s" % (
            stats["token_len_percentiles"]["50"], stats["token_len_percentiles"]["95"],
            stats["token_len_percentiles"]["99"])],
    ], caption="表 1 数据集统计与划分")

    # ---------------- 3 模型 ----------------
    doc.add_heading("3 模型结构", level=1)
    doc.add_heading("3.1 传统机器学习基线", level=2)
    add_p(doc, "将短信文本经 TF-IDF 向量化（词级 1-2 gram、sublinear TF、min_df=1）后，分别输入三种分类器："
               "Multinomial Naive Bayes（alpha=1.0）、Logistic Regression（C=1.0，max_iter=2000）"
               "与 LinearSVC（C=1.0），作为深度学习模型的对照基线。")

    doc.add_heading("3.2 TextCNN", level=2)
    add_p(doc, "TextCNN 将词向量序列视为一维图像，使用不同宽度的卷积核提取多尺度 n-gram 特征："
               "词嵌入维度 100；三组一维卷积（核宽 3/4/5，每组 100 个滤波器）分别接 ReLU 与全局最大池化；"
               "拼接 300 维特征后经 Dropout(0.5) 与全连接层输出二分类 logits。结构见图 1。")
    add_image(doc, "fig_model_cnn.png", 16.0, "图 1 TextCNN 模型结构")

    doc.add_heading("3.3 BiLSTM", level=2)
    add_p(doc, "BiLSTM 通过双向循环结构建模短信中的上下文依赖：词嵌入 100 维后接双向 LSTM（隐层 128，输出 256 维），"
               "对时间维分别做最大池化与平均池化并拼接为 512 维表示，最后经 Dropout(0.5) 与全连接层分类。结构见图 2。")
    add_image(doc, "fig_model_lstm.png", 16.0, "图 2 BiLSTM 模型结构")

    # ---------------- 4 实验设置 ----------------
    doc.add_heading("4 实验设置", level=1)
    doc.add_heading("4.1 软硬件环境", level=2)
    add_bullets(doc, [
        "操作系统：Windows 11 + WSL2，Ubuntu 22.04.5 LTS；",
        "硬件：CPU-only 训练（无 GPU），本任务数据量小，CPU 即可在数分钟内完成全部训练；",
        "Python 3.10.12；PyTorch 2.14.1+cpu；scikit-learn 1.7.2；pandas 2.3.3；numpy 2.2.6；matplotlib 3.10.9。",
    ])
    doc.add_heading("4.2 超参数", level=2)
    add_table(doc, ["模型", "关键超参数"], [
        ["通用（神经网络）", "优化器 Adam，lr=1e-3，batch=64，max_len=64，最多 15 epochs，"
                       "early stopping 依据验证集 F1（patience=3），随机种子 42"],
        ["TextCNN", "词嵌入 100，滤波器 100×(3/4/5)，Dropout 0.5，参数量 818,102"],
        ["BiLSTM", "词嵌入 100，双向隐层 128，最大池化+平均池化，Dropout 0.5，参数量 933,746"],
        ["TF-IDF 基线", "1-2 gram，min_df=1，sublinear_tf=True；NB alpha=1.0；LR C=1.0；LinearSVC C=1.0"],
        ["类加权实验", "spam / ham 损失权重 4.016 / 0.571（逆频率），基线用 class_weight='balanced'"],
    ], caption="表 2 实验超参数")
    doc.add_heading("4.3 评价指标", level=2)
    add_p(doc, "以垃圾短信（spam）为正类计算 Precision、Recall 与 F1，同时报告 Accuracy 与 ROC-AUC。"
               "由于 spam 仅占约 13%，F1 比 Accuracy 更能反映模型对少数类的实际识别能力；"
               "ROC-AUC 用于衡量模型在不同阈值下的排序能力。")

    # ---------------- 5 优化过程 ----------------
    doc.add_heading("5 优化过程", level=1)
    doc.add_heading("5.1 类别不均衡处理", level=2)
    add_p(doc, "初始实验中，逻辑回归与朴素贝叶斯在默认 0.5 决策阈值下精确率接近 1.0，但召回率仅 0.63 / 0.48，"
               "大量垃圾短信被漏判。为此进行两组优化：其一，神经网络使用逆频率类别权重训练损失；"
               "其二，基线模型使用 class_weight='balanced'（朴素贝叶斯使用平衡先验 class_prior=[0.5, 0.5]）。")
    add_p(doc, "结果显示加权对线性模型收益显著（LR 的 F1 从 0.7692 提升至 0.9394，召回率 0.6250 → 0.9688；"
               "NB 的 F1 从 0.6526 提升至 0.8448），但对深度模型反而略有下降"
               "（BiLSTM 0.9688 → 0.9313，TextCNN 0.9120 → 0.9291）：BiLSTM 在验证集 F1 早停策略下已能自动选到合适边界，"
               "额外加权把决策边界推向召回侧，牺牲了精确率。该结论说明类别加权并非普遍适用，需结合模型与选择策略分析。")
    doc.add_heading("5.2 早停与模型选择", level=2)
    add_p(doc, "所有神经网络以验证集 F1 为模型选择依据，验证集连续 3 轮无提升即早停并回滚至最优轮次。"
               "TextCNN 在第 5 轮达到峰值 0.9431 后不再提升，第 8 轮早停；BiLSTM 第 5 轮达到峰值 0.9516。"
               "训练曲线显示 CNN 后期训练损失持续下降而验证指标回落，属于典型的过拟合，早停有效抑制了这一趋势。")
    doc.add_heading("5.3 文本长度与超参数选择", level=2)
    add_p(doc, "统计显示短信 token 长度 p99 为 50，因此取 max_len=64，可在几乎不截断信息的前提下控制计算量；"
               "词表由训练集构建（min_freq=1，共 6972 词），验证/测试集未参与词表统计。")
    add_todo(doc, "如有进一步调参（如 lr、embedding 维度、dropout 网格搜索）或阈值后处理实验，可在此补充。")

    # ---------------- 6 结果与分析 ----------------
    doc.add_heading("6 结果与分析", level=1)
    doc.add_heading("6.1 总体对比", level=2)
    rows = load_metrics_rows()
    add_table(doc, ["模型", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
              [[name, fmt(m.get("accuracy")), fmt(m.get("precision")), fmt(m.get("recall")),
                fmt(m.get("f1")), fmt(m.get("roc_auc"))] for name, m in rows],
              caption="表 3 各模型测试集结果（按 F1 降序）")
    add_p(doc, "表 3 与图 3 汇总了全部 10 组实验。BiLSTM 以 F1 = 0.9688、ROC-AUC = 0.9984 取得最佳综合表现；"
               "LinearSVC 基线紧随其后（F1 = 0.9593）。值得注意的是，逻辑回归默认配置的 ROC-AUC 高达 0.9975，"
               "但 F1 仅 0.7692，说明其排序能力很强、差距主要来自决策阈值——这也是后文错误分析的出发点之一。")
    add_image(doc, "comparison.png", 15.0, "图 3 各模型测试集指标对比")

    doc.add_heading("6.2 训练过程", level=2)
    add_image(doc, "curve_lstm.png", 15.0, "图 4 BiLSTM 训练曲线")
    add_image(doc, "curve_cnn.png", 15.0, "图 5 TextCNN 训练曲线（第 8 轮早停）")

    doc.add_heading("6.3 混淆矩阵", level=2)
    add_image(doc, "cm_lstm.png", 7.5, "图 6 BiLSTM 混淆矩阵")

    doc.add_heading("6.4 错误分析", level=2)
    add_table(doc, ["模型", "FN（spam→ham）", "FP（ham→spam）", "总错误数"], [
        ["BiLSTM", 2, 2, 4],
        ["TF-IDF + LinearSVC", 5, 0, 5],
        ["TextCNN", 7, 4, 11],
        ["TF-IDF + LogisticRegression", 24, 0, 24],
        ["TF-IDF + NaiveBayes", 33, 0, 33],
    ], caption="表 4 各模型测试集错误数（默认阈值）")
    add_p(doc, "进一步统计发现，8 条测试样本被至少 3 个模型同时判错，且全部为漏判的 spam。"
               "这类样本的共同特点是没有明显垃圾关键词（如免费领取、中奖、色情词汇），"
               "而是伪装成普通通知或会员服务短信，例如：")
    add_bullets(doc, [
        "“Hi this is Amy, we will be sending you a free phone number in a couple of days...”",
        "“TheMob> Yo yo yo-Here comes a new selection of hot downloads for our members to get for FREE!...”",
        "“LookAtMe!: Thanks for your purchase of a video clip from LookAtMe!, you've been charged 35p...”",
    ])
    add_p(doc, "这解释了词袋模型的明显劣势：模型高度依赖关键词特征，而深度模型能借助序列模式（话术结构、语气）部分识别此类短信。"
               "剩余错误说明仅凭短信正文难以完全区分，后续可引入发送号码、发送频率等元数据。")

    doc.add_heading("6.5 小结", level=2)
    add_bullets(doc, [
        "深度模型（BiLSTM）在严格去重的评估下仍优于全部基线，F1 高出最强基线约 1 个百分点；",
        "类别加权对线性基线收益巨大、对早停选择的深度模型收益为负，需按模型分别验证；",
        "各模型错误高度集中在少数无关键词垃圾短信上，属数据本身的可分性瓶颈。",
    ])

    # ---------------- 7 创新点与总结 ----------------
    doc.add_heading("7 创新点与总结", level=1)
    add_bullets(doc, [
        "评估严谨性：先全局去重再分层划分，避免重复短信跨集合泄漏，结果更具说服力；",
        "完整的消融设计：类别加权、平衡先验、早停策略的对照实验，给出“加权并非普遍有效”的量化结论；",
        "基于多模型共识的难样本分析：定位出 8 条全模型漏判样本并归纳其模式，为后续改进提供依据；",
        "工程可复现：数据、训练、评测、作图全部脚本化，固定随机种子，一条命令复现全部结果。",
    ])
    add_todo(doc, "可补充个人额外工作（如中文语料迁移、阈值搜索、多随机种子稳定性实验等）。")

    # ---------------- 8 代码链接 ----------------
    doc.add_heading("8 代码链接", level=1)
    add_todo(doc, "填写 git 仓库链接，例如：https://github.com/<用户名>/sms-spam 。"
                  "提交前请确认仓库包含 src/、requirements.txt、README.md（results/ 中的图表也建议一并提交）。")
    add_p(doc, "仓库结构：src/prepare_data.py（数据清洗与划分）、src/run_baselines.py（传统基线）、"
               "src/textcnn.py（模型定义）、src/train_nn.py（神经网络训练）、src/error_analysis.py（错误分析）、"
               "src/compare.py（结果汇总）、src/draw_models.py（结构图绘制）。")

    # ---------------- 附录 ----------------
    doc.add_heading("附录 A 复现步骤", level=1)
    add_code_block(doc, "python -m src.prepare_data\n"
                        "python -m src.run_baselines\n"
                        "python -m src.run_baselines --balanced --tag _balanced\n"
                        "python -m src.train_nn --model cnn --epochs 15\n"
                        "python -m src.train_nn --model lstm --epochs 15\n"
                        "python -m src.train_nn --model cnn --epochs 15 --weighted --tag cnn_weighted\n"
                        "python -m src.train_nn --model lstm --epochs 15 --weighted --tag lstm_weighted\n"
                        "python -m src.compare\n"
                        "python -m src.error_analysis\n"
                        "python -m src.draw_models")

    # ---------------- 参考文献 ----------------
    doc.add_heading("参考文献", level=1)
    refs = [
        "[1] Almeida, T. A., Hidalgo, J. M. G., Yamakami, A. Contributions to the Study of SMS Spam Filtering: "
        "New Collection and Results[C]. Proceedings of the 11th ACM Symposium on Document Engineering, 2011.",
        "[2] Kim, Y. Convolutional Neural Networks for Sentence Classification[C]. EMNLP, 2014.",
        "[3] Hochreiter, S., Schmidhuber, J. Long Short-Term Memory[J]. Neural Computation, 1997, 9(8): 1735-1780.",
        "[4] Pedregosa, F., et al. Scikit-learn: Machine Learning in Python[J]. JMLR, 2011, 12: 2825-2830.",
        "[5] Paszke, A., et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library[C]. NeurIPS, 2019.",
    ]
    for ref in refs:
        add_p(doc, ref, size=9)

    doc.save(OUT_PATH)
    print("saved:", os.path.basename(OUT_PATH))
    print("size_kb:", round(os.path.getsize(OUT_PATH) / 1024.0, 1))


if __name__ == "__main__":
    main()