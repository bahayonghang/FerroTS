# WaveForM 实施计划

状态 `in_progress`，当前停在步骤 1。用户已批准按本计划开展步骤 1–5 的开发验收与预算准备。正式 suite 冻结与 129 次训练须另行批准。

1. [ ] 核对论文/仓库SHA/许可、缺失依赖清单，决定参考运行和实现依据，写入研究结论（AC1）。
2. [ ] 冻结三协议、种子、split/scaler/列序/尾批及训练日程；参考适配变更单列，比较窗口数量（AC2）。
3. [ ] CUDA Haar DWT/IDWT正逆重建及真实损失反向，对比symmetric边界和奇数/H15/30/60/B1/尾批（AC3、AC4）。
4. [ ] 实现共享图、top-k、膨胀卷积、双向MixHop与系数预测头；逐层前向和全参数梯度，接入配置/静态派发（AC3、AC4）。
5. [ ] CUDA短训练与训练/保存/恢复/评价/预测闭环；验证对象隔离，记录图/小波成本与129次预算；批准后冻结suite（AC5、AC8）。
6. [ ] ETT官方48+Rust48、Weather官方12+Rust12，计算32+8项同协议对齐检查，保留全部失败证据（AC6）。
7. [ ] 水泥9次、108格报告、H60三变量独立复算（AC7）。
8. [ ] 跑适用最终CUDA质量门并独立审阅，更新NOTICE、模型卡、能力表与结果报告，核对129次与preview边界后提交收尾（AC8）。

## 步骤 1 证据

- 在干净 `dev` 上从 `cf874b4a9225d044c4f05017c25f919f6c629f03` 启动。`task.py validate` 通过，`task.py start` 将任务绑定到当前 Codex 会话。P3 档案和 105 次正式验收的冻结目录保留，`suite.json` 的 SHA-256 与归档记录 `6393878dba08074883fa5f56765ac48f3fab8b882370fa15361aa1c003d0aa08` 一致。P2 的 CPU 对照、CPU 恢复及设备条款继续由 P2 跟踪。
- 启动时 `nvidia-smi` 未列出 CUDA 计算 PID。两张 RTX 4090 的物理 UUID 为 GPU 0 `GPU-685c4c16-3a40-a06c-2c83-8321973130b0` 和 GPU 1 `GPU-d6a853fe-086b-e654-d183-cc1a65aa9c27`，显存占用分别为 544 MiB 和 28 MiB。短训前仍须重新核验。
- 论文、固定 SHA、依赖和入口的静态审计已完成。作者代码的复用依据、参考执行及必要适配依据仍待明确，兼容参考环境尚未验证。现有官方对照条款下，WF-AC1 保持未通过。恢复时先解决该条款或获批修订参考路线，再进入步骤 2。[一手来源与决定](research/sources.md)
- 本增量通过子任务和父任务的 Trellis 上下文验证、`cargo fmt --all --check`、`bash tools/check_private_data.sh` 和 `git diff --check`。CUDA Clippy、CUDA 行为测试和 Python 工具测试对应后续代码增量。

## 验证与产物

验证环境及基础命令沿用P3 implement.md所列fmt/CUDA Clippy/workspace tests、参考工具tests、私有数据guard与diff检查。只运行相关CUDA行为测试，不调度常规CPU-only训练。新runner/fixture命令在步骤2定义后实现，当前不存在。

产物在runs/waveform-acceptance/<suite-id>/，报告在docs/results/waveform-{ett,weather,cement,performance}.md。失败不覆盖旧attempt；源码/工具变化建立新身份。若许可或CUDA算子门不能完成，保留研究状态并推进独立任务，不发布已复现声明。
