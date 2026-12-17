# 第四课：Transformer Block 与输出采样

**30 页，60 分钟。** 从文本生成模型的完整数据流开始，讲解 Norm、多头注意力、FFN 和激活函数的作用，再计算 LM Head、Softmax 与不同解码方法。

| 材料 | 内容 |
|---|---|
| [PPT](class4_ffn_activation_sampling.pptx) / [PDF](class4_ffn_activation_sampling.pdf) | 数据流、结构图、数值对照、矩阵手算、激活曲线与代码 |
| [逐页教案](teacher_guide.md) | 每页的时间、定义、算例条件和讲解要点 |
| [Notebook](demo.ipynb) | 20 个已执行代码单元，含标准库计算和 PyTorch 核对 |
| [知识与代码对照](knowledge_code_map.md) | 页码与 Notebook 代码单元对应关系 |
| [文字稿](slides.md) / [内容源](slides.json) | 页面正文与公式 |
| [计算脚本](code/lesson.py) / [完整精度报告](assets/lesson_report.json) | 课件数值的来源 |
| [整套预览](assets/slides_preview.jpg) | 30 页缩略图 |

## 内容顺序

| 页码 | 内容 |
|---|---|
| 1–2 | 完整生成数据流；Pre-Norm Block 的两个子层与残差 |
| 3–4 | Norm 的作用；尺度对照与 LayerNorm 的逐项计算 |
| 5–6 | 多头的作用；不同读取权重、拼接与输出投影 |
| 7–9 | FFN 的作用、结构，以及无激活时两层仿射变换的合并 |
| 10–14 | 同一组权重下，升维、ReLU、下投影与有无激活的数值对照 |
| 15–17 | ReLU、GELU、SiLU 的行为与局部导数；SwiGLU 门控结构 |
| 18–20 | 逐位置参数共享、残差相加、与手算一致的代码 |
| 21–22 | 最后位置表示经过 LM Head 得到 logits，再由 Softmax 得到概率 |
| 23–28 | 贪心、概率抽样、温度、Top-k、Top-p、组合解码和自回归循环 |
| 29–30 | 训练与生成的区别；各模块输入、输出和作用 |

## 算例约定

- 模型总览采用用于文本生成的 decoder-only、Pre-Norm 结构。RoPE 位于各层 Q/K 投影之后。
- 多头示例采用 D=4、H=2。同一位置的两个头按不同权重汇总，得到 `[0.8,0.3]` 与 `[0.8,0.9]`，拼接后经过输出投影。
- FFN 手算采用 D=2、d_ff=4、零偏置。输入 `[1,-2]` 经 ReLU FFN 得到 `[1,2]`；相同权重用于激活函数对照和残差计算。
- 输出层给定最终表示 `g=[1,2]`，得到三候选词表“牛奶／茶／水”的分数 `[2,1,0]`，概率约为 `[0.6652,0.2447,0.0900]`。后续全部采样页沿用这一组分数。
- 页面小数用于阅读，代码与报告保留完整精度。生成循环的 Notebook 单元使用给定分数表验证回调、追加与 EOS 接口。

## 运行

统一使用根目录 [environment.yml](../environment.yml) 定义的 `newbie` 环境，首次创建见[安装说明](../README.md)。核心计算使用 Python 标准库：

```bash
conda activate newbie
python class4/code/lesson.py
python class4/tools/check_experiments.py
```

Notebook 选择 `Python (newbie)` 内核。最后一个单元用 PyTorch 对同参数 ReLU FFN 和 LayerNorm 作数值核对；统一环境已包含 torch，无需另装。

## 重建

制作工具复用第二、三课的字体测量、原生图形和矢量 PDF 导出，需保留完整仓库。

```bash
conda activate newbie
python class4/tools/build_materials.py
python class4/tools/execute_notebook.py
python class4/tools/check_materials.py
```

`--slides-only` 重建课件和文档并保留 Notebook；`--pages 3,5` 只生成指定页面的临时校样。完整构建会生成 Notebook 模板，随后执行以保存实际输出。

布局入口为 `tools/concept_pages.py`、`tools/ffn_pages.py` 和 `tools/output_pages.py`。结构、表格、曲线和箭头为原生 PPT 对象，公式使用透明图像。逐页校样和布局报告保存在忽略版本控制的 `outputs/`。
