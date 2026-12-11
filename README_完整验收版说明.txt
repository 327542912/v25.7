XiangCore V25.7 完整验收版

本包是在原 V25.7_Complete_Package.zip 基础上整合设备侧验收脚本形成的统一包。
原主源码、架构报告、README、测试结果和示例数据均保留；新增 V25.7_ACCEPTANCE.py。
本包不替换旧版本，不包含训练好的模型权重，也不会自动启动训练。

一、文件
- run_v25_7_single.py：V25.7 主程序
- V25.7_ARCHITECTURE_REPORT.md：架构与已知限制
- V25.7_README.md：原使用说明
- V25.7_TEST_RESULTS.json：原测试记录
- V25.7_examples/：因果与概念树示例
- V25.7_ACCEPTANCE.py：设备侧综合验收脚本（新增）
- V25.7_ACCEPTANCE_RESULTS_LINUX.json：本次 Linux 环境验收脚本测试结果（仅供参考）
- SHA256SUMS.txt：文件完整性校验

二、Termux 使用
建议解压到独立目录，不覆盖原 V25.7：

cd /storage/emulated/0/大模型
mkdir -p V25.7_FULL_ACCEPTANCE
unzip -o /storage/emulated/0/Download/V25.7_FULL_ACCEPTANCE.zip -d V25.7_FULL_ACCEPTANCE
cd V25.7_FULL_ACCEPTANCE

先检查语法：
python -m py_compile run_v25_7_single.py V25.7_ACCEPTANCE.py

运行结构专项与兼容回归：
python run_v25_7_single.py --mode v257-eval
python run_v25_7_single.py --mode system-eval

运行设备侧综合验收：
python V25.7_ACCEPTANCE.py --stress-items 300 --output V25.7_ACCEPTANCE_RESULTS_DEVICE.json

300 条通过后，可再测试 800 条：
python V25.7_ACCEPTANCE.py --stress-items 800 --output V25.7_ACCEPTANCE_RESULTS_DEVICE_800.json

通过标准：综合验收结果中的 summary.overall 为 pass 且 failed 为 0。
如遇手机发热、内存告警或 Termux 被系统回收，立即停止压力测试并保留日志。

三、重要边界
1. 本包整合的是代码与验收工具，不是训练权重包，不会自动训练。
2. 结构测试和合成数据测试只能验证实现机制，不能证明真实世界因果有效性。
3. 三语路由测试不等于句法解析准确率；Stanza 需要另行安装软件包及 zh-hans/en/ja 模型，并使用人工标注数据评估。
4. 概念树语义质量、真实领域泛化、Android 温控/峰值内存/长时间稳定性仍需真实设备和真实数据验证。
5. 原 V25.6 文件和 checkpoint 请继续保留备份；不要将 V25.6 checkpoint 直接当作 V25.7 兼容权重。
