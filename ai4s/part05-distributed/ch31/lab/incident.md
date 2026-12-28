# 一次中途退出能说明什么

作者第二批四端作业（种子 312，物理设备 4–7）前五项都独立结束，各有完整的四端结果。第六项 device_backward 调用 world.clocks 时，在 first 对应的 once、进入候选计时之前的 dist.barrier → work.wait 抛错。子进程 3 的 Python 异常文字报当前算子 HcclAllreduce，并提示异步栈可能有偏差。外层按失败退出，未生成本项 result.json。之后的项目还没开始。

查这次作业合并的标准输出与标准错误，先排除启动时的 Python 字符串转义警告。以下是按原始行序节录的定位信息，跨进程的写入次序不能证明设备因果次序。

- 第 1283 行，13:06:04.881.259，运行时记录 stream_id=27，task_sn=9，sqe_type=5(aicpu_d)，task exception。
- 后续同一进程报告 device_id=7，libccl_kernel.so，RunAicpuIndOpThreadInit，AI CPU kernel execution failed。还有其他进程的任务异常。
- 流同步出现 507018，aicpu exception，HCCL 报同步失败。销毁组阶段还有次生错误。

据此把下一处取证定在通信初始化和运行时任务一侧。证据不能断言通信次序错误、梯度计算错误或某块卡损坏。保留这次失败，不在已失败的组上继续。没有重置设备，没有用强制同步后的时长替换正常计时。

## 复核

管理视图中卡为 OK。确认任务退出和设备空闲后，在独立复制的程序中重新起四个进程，种子 313 的全部九项都输出四端结果。再在原程序原物理分配、相同 CPU 绑定和种子 312 下新起进程，从 device_backward 开始单独执行四项，全部成功。三份 hashes.txt 和三份 topology.txt 逐字节相同。发行物 second 中五份设备文件来自第一段，反向、调度、精度、采集四份来自续跑。两段分属独立子作业，不拼接样本，不宣称无中断通过，不据复跑断言问题已消失。
