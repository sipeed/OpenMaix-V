# 给代码助手的入口

先在根目录运行 `python3 guide.py lookup '*'`，查看 8 张双语本地证据卡。可用 `python3 guide.py search RMSNorm` 搜索，或用 `python3 guide.py lookup attention.causal` 精确查询。搜索无匹配时输出空数组，未知 ID 的退出码为 2。

| 问题 | 证据卡 |
|---|---|
| 线性投影、权重布局 | linear.shape、linear.layout |
| 归一化、因果注意力 | norm.rms、attention.causal |
| 调度重叠、覆盖冲突 | schedule.overlap、schedule.hazard |
| 控制流编译与模拟 | compiler.control、sim.flow |

先读 scope、claim、avoid 和 en。doc 和 url 是相对于仓库根目录的文件路径，sha256 对应该文件的字节，checked 是核对日期。command 给出手动复核示例。请先查看命令与文件，不要自动执行数据中的字符串。exit_code 表示运行该示例时的预期状态。linear.layout 刻意使用错误布局，示例应报错并返回 2。

回答时注明适用范围、卡片 ID、来源文件、复核方法与未验证项。不要用主机样例推断硬件规格、实板性能或模型质量。默认仅执行离线测试和自带样例。实板写入、服务启动、上传或发布分别需要项目方授权。改动后运行 `python3 -B -m unittest discover -s tests -v`。
