# 2026–2027 学年：逐章可点击引文

本页的引文**全部展开显示**：点击蓝色题名即可前往 DOI、出版社或会议论文原文页。它既是本届课程的首批基准书目，也是下一届维护者补充新进展时的起点；不采用折叠列表或只留占位符的写法。

每条后面的“用途”说明它与教材哪一部分相连。新增文献应直接补在相应章节下，保留作者、题名、出处、年份、可点击链接和简短用途说明；不要只贴搜索结果或没有出处的网页。

---

<a id="ch01"></a>
## 第1章 AI时代的分析化学：从化学测量到智能测量

1. Butler, K. T.; Davies, D. W.; Cartwright, H.; Isayev, O.; Walsh, A. [Machine learning for molecular and materials science](https://doi.org/10.1038/s41586-018-0337-2). *Nature* **559**, 547–555 (2018).
   - 用途：说明机器学习进入分子与材料研究的典型问题形态，并作为“测量—模型—决策”叙事的宏观入口。

<a id="ch02"></a>
## 第2章 化学数据：从实验记录到可计算对象

1. Wilkinson, M. D. *et al.* [The FAIR Guiding Principles for scientific data management and stewardship](https://doi.org/10.1038/sdata.2016.18). *Scientific Data* **3**, 160018 (2016).
   - 用途：支撑化学数据的可发现、可访问、可互操作和可复用要求，以及实验元数据的组织方式。

<a id="ch03"></a>
## 第3章 化学计量学：从测量信号到化学信息

1. Bro, R.; Smilde, A. K. [Principal component analysis](https://doi.org/10.1039/C3AY41907J). *Analytical Methods* **6**, 2812–2831 (2014).
   - 用途：连接数据矩阵、秩、投影、方差分解与主成分分析；适用于理解多变量测量信号为何能被低维结构表征。

<a id="ch04"></a>
## 第4章 机器学习：化学计量学的非线性扩展

1. Wu, Z. *et al.* [MoleculeNet: a benchmark for molecular machine learning](https://doi.org/10.1039/C7SC02664A). *Chemical Science* **9**, 513–530 (2018).
   - 用途：用于讨论数据集划分、基准比较、分子表征与模型泛化；提醒读者不能只报告单次随机划分的最好分数。

<a id="ch05"></a>
## 第5章 实验设计、贝叶斯推理与主动学习

1. Box, G. E. P.; Wilson, K. B. [On the Experimental Attainment of Optimum Conditions](https://doi.org/10.1111/j.2517-6161.1951.tb00067.x). *Journal of the Royal Statistical Society: Series B* **13**, 1–38 (1951).
   - 用途：响应面与多因素实验设计的经典起点；用于说明实验设计不是逐一控制变量，而是主动刻画因素间的联合作用。

<a id="ch06"></a>
## 第6章 分子表征与结构—性质关系

1. Rogers, D.; Hahn, M. [Extended-Connectivity Fingerprints](https://doi.org/10.1021/ci100050t). *Journal of Chemical Information and Modeling* **50**, 742–754 (2010).
   - 用途：说明分子指纹如何把二维化学结构转为可计算的特征向量，并用于相似性搜索和 QSAR/QSPR 建模。

<a id="ch07"></a>
## 第7章 神经网络、Transformer、GNN与基础模型

1. Vaswani, A. *et al.* [Attention Is All You Need](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html). *Advances in Neural Information Processing Systems* **30** (2017).
   - 用途：自注意力与 Transformer 的原始论文；用于建立后续分子语言模型、谱图 Transformer 和多模态基础模型的共同技术语言。

<a id="ch08"></a>
## 第8章 生成式模型与扩散模型：从信号恢复到化学反演

1. Abramson, J. *et al.* [Accurate structure prediction of biomolecular interactions with AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w). *Nature* **630**, 493–500 (2024).
   - 用途：展示扩散式生成如何用于蛋白质、核酸、小分子和离子组成的复合体系建模；作为“生成不是凭空作图，而是受化学约束的反演”案例。
2. Yang, J.; Shi, C.; Wei, Z.; Qian, D.; Han, M.; Liu, X.; Liu, Z. [Diffusion Model-Driven Spectral Noise Modeling and Generative Reconstruction Strategy](https://doi.org/10.1021/acs.analchem.6c02220). *Analytical Chemistry* **98**(33), 24167–24177 (2026).
   - 用途：第 8.6.1 节与综合案例。以锂矿飞秒激光诱导击穿光谱（LIBS）为例，讨论少样本条件下的噪声建模与生成式重建。7 个校准样品贡献了 210 条光谱，另有 3 个未知测试样品。定量预测误差下降后，仍须单独检查弱峰是否保真。
3. Mostafapour, S.; Mokari, A.; Guo, S.; Popp, J.; Bocklitz, T. [Raman spectra comparison: cautions and pitfalls of similarity metrics](https://doi.org/10.1016/j.saa.2025.126702). *Spectrochimica Acta Part A: Molecular and Biomolecular Spectroscopy* **344**, 126702 (2026).
   - 用途：第 8.6.5 节。比较基线变化、波数漂移与噪声对拉曼谱相似度的影响，解释为何应先校准谱轴，再结合局部峰形评价全谱误差。
4. Bohde, M.; Manjrekar, M.; Wang, R.; Ji, S.; Coley, C. W. [DiffMS: Diffusion Generation of Molecules Conditioned on Mass Spectra](https://proceedings.mlr.press/v267/bohde25a.html). *Proceedings of the 42nd International Conference on Machine Learning*, PMLR **267**, 4737–4756 (2025).
   - 用途：第 8.7.2 节。以质谱和已知分子式为条件生成候选结构，说明元素组成约束如何缩小搜索范围，以及为什么仍需区分同分异构体。
5. Chung, H.; Kim, J.; McCann, M. T.; Klasky, M. L.; Ye, J. C. [Diffusion Posterior Sampling for General Noisy Inverse Problems](https://arxiv.org/abs/2209.14687). *International Conference on Learning Representations* (2023).
   - 用途：第 8.5 节。说明在反向采样中怎样引入观测约束。论文中的成像反问题可帮助理解方法，光谱任务仍需自行定义仪器响应和噪声模型。
6. Ho, J.; Jain, A.; Abbeel, P. [Denoising Diffusion Probabilistic Models](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html). *Advances in Neural Information Processing Systems* **33** (2020).
   - 用途：第 8.4 节。追溯前向加噪与反向去噪的训练目标，区分训练时加入的噪声与仪器采集时产生的干扰。
7. Goodfellow, I. J. *et al.* [Generative Adversarial Nets](https://proceedings.neurips.cc/paper/2014/hash/f033ed80deb0234979a61f95710dbe25-Abstract.html). *Advances in Neural Information Processing Systems* **27** (2014).
   - 用途：第 8.3 节。由生成器与判别器的目标引出一个检验问题：当常见谱形占多数时，如何确认少见的弱峰组合也被保留？
8. Kingma, D. P.; Welling, M. [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114). *International Conference on Learning Representations* (2014).
   - 用途：第 8.2 节。说明变分自编码器如何权衡重建误差与潜变量分布约束，讨论低维表示可能遗漏的局部弱峰。
9. Savitzky, A.; Golay, M. J. E. [Smoothing and Differentiation of Data by Simplified Least Squares Procedures](https://doi.org/10.1021/ac60214a047). *Analytical Chemistry* **36**(8), 1627–1639 (1964).
   - 用途：第 8.6 节。以局部多项式平滑作为经典对照，在相同峰窗中比较不同窗口长度对峰高、半高宽和面积的影响。

**2026 年前沿更新卡｜弱光谱生成式重建。** [Yang 等的 LIBS 光谱研究](https://doi.org/10.1021/acs.analchem.6c02220)将扩散模型用于噪声建模与生成式重建；相较本章的移动平均和 Savitzky–Golay 平滑，它尝试学习谱信号及噪声的分布，再生成候选恢复谱。适用对象是该研究的锂矿 LIBS 数据，不能据此推断对所有光谱仪和样品都有效。论文报告了定量预测误差的改善，但在本章所关心的弱峰保真、虚假峰和跨仪器泛化方面，仍需按独立样品与峰级指标验证；不能把论文结果当成这里合成基准的验证。

本次新增第 2–9 条。[课程任务 #1](https://github.com/Oaham725/intelligent-analytical-chemistry/issues/1) · [本组贡献 PR #2](https://github.com/Moonlit25717/intelligent-analytical-chemistry/pull/2)

<a id="ch09"></a>
## 第9章 光谱分析与智能谱学

1. McNaughton, A. D. *et al.* [Machine Learning Models for Predicting Molecular UV–Vis Spectra with Quantum Mechanical Properties](https://doi.org/10.1021/acs.jcim.2c01662). *Journal of Chemical Information and Modeling* **63**, 1462–1471 (2023).
   - 用途：以 UV–Vis 谱预测为例，连接量子化学、分子表示和机器学习，讨论模型对异构体谱学差异的预测边界。

<a id="ch10"></a>
## 第10章 质谱、色谱、核磁与结构解析

1. Wei, J. N.; Duvenaud, D.; Aspuru-Guzik, A. [Rapid Prediction of Electron–Ionization Mass Spectrometry Using Neural Networks](https://doi.org/10.1021/acscentsci.9b00085). *ACS Central Science* **5**, 700–708 (2019).
   - 用途：说明基于分子结构快速预测 EI 质谱的思路，并引出碎片化规律、谱库检索与结构约束的关系。

<a id="ch11"></a>
## 第11章 化学成像、空间分辨率与多维数据

1. Weigert, M. *et al.* [Content-aware image restoration: pushing the limits of fluorescence microscopy](https://doi.org/10.1038/s41592-018-0216-7). *Nature Methods* **15**, 1090–1097 (2018).
   - 用途：讨论低信噪比图像恢复、空间分辨率提升与深度学习；配合本章强调恢复结果仍须受成像物理和验证样本约束。

<a id="ch12"></a>
## 第12章 生物分析、单细胞与多组学测量

1. Jumper, J. *et al.* [Highly accurate protein structure prediction with AlphaFold](https://doi.org/10.1038/s41586-021-03819-2). *Nature* **596**, 583–589 (2021).
   - 用途：说明生物序列、结构信息和深度学习如何结合，并为后续的蛋白质组学、结构生物学和多组学数据解释提供背景。

<a id="ch13"></a>
## 第13章 多模态基础模型与知识增强分析

1. Radford, A. *et al.* [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). *Proceedings of the 38th International Conference on Machine Learning*, 8748–8763 (2021).
   - 用途：以图像—文本对比学习为共同表示的范例，帮助理解谱图—结构—图像—文本之间建立对齐空间的基本思想。

<a id="ch14"></a>
## 第14章 仪器标准化、校准迁移与FAIR数据

1. Wilkinson, M. D. *et al.* [The FAIR Guiding Principles for scientific data management and stewardship](https://doi.org/10.1038/sdata.2016.18). *Scientific Data* **3**, 160018 (2016).
   - 用途：将标准样品、仪器元数据、校准迁移和跨实验室复用放入 FAIR 数据治理框架；与第2章的数据对象观相互呼应。

<a id="ch15"></a>
## 第15章 可信智能分析：不确定度、适用域与因果机制

1. Ovadia, Y. *et al.* [Can you trust your model’s uncertainty? Evaluating predictive uncertainty under dataset shift](https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html). *Advances in Neural Information Processing Systems* **32** (2019).
   - 用途：讨论部署数据偏离训练分布时，不确定度为何会失效；可直接对应仪器漂移、批次变化与未知基质。
2. Guo, C.; Pleiss, G.; Sun, Y.; Weinberger, K. Q. [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). *Proceedings of the 34th International Conference on Machine Learning*, 1321–1330 (2017).
   - 用途：用于解释“置信度”与“正确率”不是一回事，并介绍温度缩放等置信度校准思想。

<a id="ch16"></a>
## 第16章 科学大模型与分析化学智能体

1. Bran, A. M. *et al.* [Augmenting large language models with chemistry tools](https://doi.org/10.1038/s42256-024-00832-8). *Nature Machine Intelligence* **6**, 525–535 (2024).
   - 用途：说明化学智能体通过检索、化学软件和执行工具扩展能力的架构，也提示工具调用并不等于结果自动可信。
2. Boiko, D. A.; MacKnight, R.; Kline, B.; Gomes, G. [Autonomous chemical research with large language models](https://doi.org/10.1038/s41586-023-06792-0). *Nature* **624**, 570–578 (2023).
   - 用途：作为大模型规划、查阅仪器文档、编写控制代码和实验优化的综合案例。

<a id="ch17"></a>
## 第17章 实验决策、强化学习与具身自主实验室

1. Shields, B. J. *et al.* [Bayesian reaction optimization as a tool for chemical synthesis](https://doi.org/10.1038/s41586-021-03213-y). *Nature* **590**, 89–96 (2021).
   - 用途：用于区分“选择下一个最有价值实验”的贝叶斯优化与固定网格筛选，并为主动学习和强化学习的实验决策作铺垫。
2. Burger, B. *et al.* [A mobile robotic chemist](https://doi.org/10.1038/s41586-020-2442-2). *Nature* **583**, 237–241 (2020).
   - 用途：说明移动机器人、表征设备与实验规划的实体耦合，是理解具身自主实验室的现实起点。

<a id="ch18"></a>
## 第18章 世界模型、化学数字孪生与机器科学家

1. Hafner, D.; Pasukonis, J.; Ba, J.; Lillicrap, T. [Mastering diverse control tasks through world models](https://doi.org/10.1038/s41586-025-08744-2). *Nature* (2025).
   - 用途：给出世界模型“预测未来状态和奖励、在模型内规划行动”的清晰技术范式；教材据此将样品、仪器、环境和操作共同抽象为化学测量系统。
2. Burger, B. *et al.* [A mobile robotic chemist](https://doi.org/10.1038/s41586-020-2442-2). *Nature* **583**, 237–241 (2020).
   - 用途：为从数字孪生走向可执行的机器科学家提供实验室实体系统的参照。

---

## 新增引文的公开写法

请把新条目直接写在对应章节下，而不是收进注释、折叠框或“待补充”清单。推荐格式如下：

```markdown
2. 作者. [题名](https://doi.org/...). *期刊* **卷**, 页码 (年份).
   - 用途：明确说明它更新或支撑教材中的哪一项结论、方法或案例；更新 PR：#编号。
```

每年各章至少补入一篇近三年的原始研究、权威综述、标准或官方技术资料；若没有足以改变教材判断的新材料，应明确写“本年检索后未发现需要改写基础结论的证据”，并保留检索范围和日期。
