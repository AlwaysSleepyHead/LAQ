> FP32 checkpoint-state correction (2026-12-07): the default CPU calibration and native dual-axis checkpoint reads now reconstruct directly into FP32, and decode writes quantize the new FP32 state directly. BF16 weights, final model activations, and FP16/FP32 ring operands are separate contracts. Historical 98/120 results and frozen scale arrays are preserved as historical evidence; the corrected precision path has not been revalidated on GPU or AIME. The original package is preserved separately as historical-bf16-readback.

# 9B B1 连续分组：完整方法与数值约定

本仓库对应历史答对 **98/120 次生成**的 9B B1 连续分组版，不包含后来的 35B
十一层方案、一阶段校准或 guarded B1。`98/120` 是正确次数，不是“98 分”，
也不是 120 道不同的题。

## 1. 从诊断确定配置

9B 有 24 个 GDN 层，分布在零基 decoder 层：

`0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30`。

历史诊断回答两个问题：

* 在自然 D16 写回处，比较量化前状态与反量化状态，测写回 NMSE。
  第 2、4、5、6、17 层相对重建损失较高。
* 固定相同 token，仅量化某一层，再测最终 logits 相对浮点参考的 KL；
  同时参考全 INT4 下逐层恢复高精度的诊断。第 14、21 层对输出的影响突出。

最终七层采用 g32，其他层采用 g128。历史工作没有一条事先冻结、可机械输出
这七层的统一阈值。此发布包冻结历史配置，不把这份名单写成所有模型通用的选层器。
恢复 BF16 是历史诊断干预，最终部署七层仍全部存 INT4。

## 2. 两组尺度与连续分组

每个 Value head 的状态采用 `S[V,K]` 约定，`V=K=128`。
每个元素的量化步长为：

\[
\Delta_{v,k}=s_v[v,g(k)]s_k[k],\qquad g(k)=\lfloor k/G\rfloor.
\]

g128 每行一个组尺度；g32 每行四个组尺度。每个 Key 列仍有自己的列尺度。
“共用尺度”指共用 `sv`，并不意味着同组每个元素的最终步长都相同。
连续版保留 Key 列原始顺序，不进行在线重排。

公开尺度的 `scale_v` 为 `[24,32,128,4]`。g128 层只读取最后一维的第一个位置，
其余位置是统一文件布局的填充；不能把填充误解为 g128 也有四组。
`scale_k` 为 `[24,32,128]`，两者均为固定 FP32。

## 3. B1 之前的读出校准

历史混合分组起点在第 14、21 层做过读出校准，得到 96/120 的父配置。
写 `E=\hat S-S`，使用真实后续 D16 操作数构造读出方向 `U`，优化：

\[
\mathbb E_{\rm SR}\|EU\|_F^2.
\]

固定读出方向、元素独立 SR 条件下：

\[
\mathbb E\|EU\|_F^2=\|\mu U\|_F^2
+\sum_{v,k}\sigma_{v,k}^2\|U_{k,:}\|_2^2.
\]

第一项保留完整 128 列的偏差交叉项。历史这一步用的是存档 BF16 checkpoint、
FP16 ring 的局部固定操作数回放代理，不是整模型多窗口闭环 KL 优化。
本仓库提供读出重拟合的原数值函数及冻结父尺度；B1 拟合本身不优化该读出目标。

## 4. 收集两类真实轨迹

固定 teacher token，分别运行浮点参考和当前冻结 INT4 配置。
INT4 分支采集的是每次自然 D16 写回、送入量化器之前的 **FP32 新状态**。
该状态已受到此前量化递推的影响，但尚未包含本次写回的新量化误差。

直接拟合只有两篇输入：NarrativeQA `text_narrativeqa_group0_fit_0` 和
GSM8K `math_gsm8k_train_2508`。开发与评估分别另有一篇 NarrativeQA 和一道 GSM8K，
见 `configs/calibration_splits.json`。这些历史评估文档被反复使用，不能声称是全新测试集。

每篇按早、中、晚位置分三段，每段选三个写回点；两类轨迹各九份状态。
两个训练输入共 36 份状态/层。原始采集清单每段有六个候选窗口，B1 取每段
候选序列中第 0、2、4 个；位置由采集清单锁定，不根据误差再选。
同一文档、同一阶段、两类轨迹及不同文档在目标中分层平衡。

## 5. 离线拟合 a、b

以已有两组尺度为起点：

\[
\Delta^*_{v,k}=\Delta^{(0)}_{v,k}\exp(a_{g(k)}+b_k).
\]

每 head 有 4 个组修正 `a`，128 个列修正 `b`。每个 32 列组内 `b` 中心化为零均值，
区分整组放大量程和组内重分配。中心化会给同组非候选列带来补偿变化，
因此“最多八个候选列”不等于最终只有八列的 `b` 非零。

候选列必须在每篇训练文档都贡献裁剪损失，并且在该文档至少 25% 的采集状态中，
该列至少有一个 Value 元素越界。优先级取各文档归一化裁剪损失的最小值。
每 head 最多尝试八个符合条件的列。

先以 `log(1.10)`、再以 `log(1.05)` 为步长；每档先逐组试 `+/-a`，再按固定优先级
试列的 `+/-b`。负向候选为乘数的倒数，不是简单减去 10%/5%。
每 head 独立验收候选，要求目标严格下降超过 `1e-12`。

有效步长约束：

\[
|a_g+b_k|\le\log1.5,\qquad
\tfrac23\le\Delta^*/\Delta^{(0)}\le1.5.
\]

对于每份状态、每 head，先算本次写回的 SR 期望重建 SSE，再除以状态能量。
分母下限是该 head 采样状态能量中位数的 `1e-6`，并至少为 `1e-30`。
先平衡阶段，再以 0.5/0.5 平衡浮点和量化轨迹，最后文档等权。
目标加上 `0.01 * Mean((a_g+b_k)^2)`。

**这一步是期望状态 NMSE 目标，不是最终 logits KL，也不是再次对七层统一做读出拟合。**
第 14、21 层先前的读出校准通过父尺度保留下来，但原始 B1 没有额外读出不退化约束。

训练后折叠：

\[
s_v^*[v,g]=s_v^{(0)}[v,g]e^{a_g},\qquad
s_k^*[k]=s_k^{(0)}[k]e^{b_k}.
\]

其余 17 层逐元素保持原尺度，零点始终为零。在线不加载或搜索 a、b。

## 6. 在线量化、SR、裁剪与打包

自然 D16 写回得到 FP32 `S_new`。直接在寄存器内归一化，不先转 BF16：

\[
x=S_{\rm new}/\Delta^*,\quad n=\lfloor x\rfloor,\quad p=x-n,
\quad q=\operatorname{clip}(n+\mathbf1[u<p],-8,7).
\]

`u` 使用原生产 PRNG 的 24-bit 均匀网格，取值 `[0,1)`。随机流还与 layer、slot、
写回事件关联；同一个 SR seed 不保证不同调度/轨迹下的逐元素随机数完全配对。
普通采样 RNG 与 SR 的计数哈希流分开。

符号码字用低四位补码表示，两个相邻 Key 码字合成一字节：

\[
\text{byte}=(q_{2j}\mathbin{\&}15)
\;|\;((q_{2j+1}\mathbin{\&}15)\ll4).
\]

读取时解出有符号整数，再按生产顺序乘行组尺度和列尺度，保持 FP32 读回：

\[
\hat S=\operatorname{FP32}((q\,s_v^*)s_k^*).
\]

当前内核直接以 FP32 重建并计算，不再经过 BF16 舍入再升精度。量化输入也直接使用 FP32 新状态。
参考代码保留 `(q*sv)*sk` 的乘法顺序。

离线解析 SR 的两个端点，先分别算 FP32 读回值 `r0,r1`，再算：

\[
\mu=r_0+p(r_1-r_0)-S,\quad
\sigma^2=p(1-p)(r_1-r_0)^2,\quad
\mathbb E\|\hat S-S\|^2=\sum(\mu^2+\sigma^2).
\]

历史代码同时保留 24-bit 网格的概率离散化。`clipping` 是裁剪到码字量程的独立
数值代理；有 BF16 端点舍入时，不应声称 `clipping + sr_variance` 恒等于全部重建误差。

## 7. 证据与限制

98/120 的四轮为 24/25/24/25；父配置 96/120，FP32 参考 102/120。
只比较同协议、同题目/轮次的结果。不要把状态 NMSE 或固定操作数读出误差称为 AIME 准确率。
这份代码整理后的 CPU 数值对照通过，不等于在新机器重新跑过完整 AIME。
部署仍有 FP32 尺度、FP16/FP32 ring、BF16 权重；“全部 checkpoint payload 是 INT4”
不等于整个模型或所有元数据都是 INT4。状态 payload 对 FP32 的理论 8 倍压缩，
也不等于整个推理服务显存压缩 8 倍。
