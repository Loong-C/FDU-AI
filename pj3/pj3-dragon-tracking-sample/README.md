# PJ3 · 勇士追踪恶龙

在终端进入本目录。图形模式需要带 Tkinter 的 Python 3 和 Pillow。

```sh
python -m pip install -r requirements.txt
python hero.py
python hero.py --layout smallHunt
python hero.py -l smallHunt --showDragons -z 1.25
python hero.py --help
```

使用方向键或 W/A/S/D 移动，按 Q 停步。默认隐藏恶龙，RADAR 下方显示对应的带噪距离，破折号表示目标已被捕获。`--showDragons` 用于课堂演示。

Q1–Q5 对应 `inference.py`，Q6 对应 `bustersAgents.py`。运行自动评分：

```sh
python autograder.py --no-graphics
python autograder.py -q q6 --no-graphics
```

完成 Q3–Q6 后可体验自动追踪：

```sh
python hero.py --layout smallHunt --hero GreedyBustersAgent
```

`hero.py` 沿用 PJ1 的命令行风格。`busters.py` 及其旧参数也可继续使用。贝叶斯网络的位置变量键为 `Hero`、`Dragon 0`、`Dragon 1`。`images/` 中的图像直接来自课程提供的 PJ1 项目。在演示地图中，先查看雷达读数，再移动勇士接近并捕获恶龙。命令中的 `--showDragons` 可显示恶龙，便于观察读数随移动的变化。

本项目基于 [UC Berkeley CS188 AI Projects](http://ai.berkeley.edu)。原项目核心代码与评分脚本由 John DeNero 和 Dan Klein 开发，Brad Miller、Nick Hay 和 Pieter Abbeel 参与编写学生端自动评分。请保留源文件中的许可与署名。原许可禁止分发或公开题目解答。


## 课上扩展实验：贝叶斯网络人群采样

在 `populationSampling.py` 中补全 `sample_population`，按父节点在前的顺序生成虚拟用户。脚本提供网络、条件概率表和独立采样对照。

```sh
python populationSampling.py --samples 20000 --seed 42 --output population.csv
python -m unittest discover -s test_cases/population_sampling
```

完成 Q2 后，可添加 `--exact` 用变量消元核对样本估计。扩展实验的测试单独运行，Q1–Q6 自动评分满分为 19 分。

实验灵感来自 [MatrAIx](https://arxiv.org/abs/2608.04205)，使用课堂自定义的三节点模型和模拟参数。

## 推理耗时对比

完成 Q1、Q2 后，在工作区根目录 `2026_PJ3` 运行 `python pj3-dragon-tracking-sample/pj3-dragon-tracking-sample/benchmark_inference.py --ns 1 2 3 4 5`。参数、保护机制及实验说明见 [BENCHMARK.md](BENCHMARK.md)。

## Q7：单目标粒子滤波追踪

完成 Q3 后，补全 inference.py 中 ParticleFilter 的 initializeUniformly、getBeliefDistribution、observeUpdate、elapseTime。学生版保留四处编辑区，教师版提供实现。不要求修改 JointParticleFilter。

保持终端位于工作区根目录 2026_PJ3：

```sh
python pj3-dragon-tracking-sample/pj3-dragon-tracking-sample/q7.py --grade
python pj3-dragon-tracking-sample/pj3-dragon-tracking-sample/q7.py --particles 300 --seed 188 --layout smallHunt
python pj3-dragon-tracking-sample/pj3-dragon-tracking-sample/q7.py --particles 300 --seed 188 --layout smallHunt --no-graphics
python pj3-dragon-tracking-sample/pj3-dragon-tracking-sample/q7.py --particles 300 --seed 188 --layout smallHunt --keyboard
```

q7.py --grade 等价于在项目内运行 python autograder.py -q q7 --no-graphics。该入口自动定位资源目录，不改变终端工作目录。游戏演示默认使用 Q6 的 GreedyBustersAgent，故需要完成 Q6；--keyboard 为手动控制，不依赖 Q6，但需要图形环境。--inference 可选 ParticleFilter（默认）或 ExactInference；--particles 默认为 300（仅用于粒子滤波），--seed 默认为 188，--layout 默认为 smallHunt，--max-moves 默认为 200 个游戏轮次。入口只创建一条恶龙，达到轮次上限未捕获不影响自动评分。

评分用例见 test_cases/q7，共 7 组：均匀初始化、经验分布、加权重采样、捕获及监狱保持、全零恢复、时间预测、多步真实模型追踪。Q7 为 4 分，全部通过得分；完整 Q1–Q7 满分为 23 分。Q7 评分只依赖 Q3 和本题四个函数，不依赖学生 Q4–Q6 的答案。概率测试使用多个固定随机种子和容差，不要求粒子序列与教师完全相同；初始化按 legalPositions 顺序循环铺设除外。本题不要求额外的性能/精度对比实验或报告图表。
