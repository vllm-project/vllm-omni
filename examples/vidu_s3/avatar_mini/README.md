# Avatar Mini：单卡和八卡共用启动入口

从当前仓库 `vllm-omni-avatar-mini-single-realtime` 根目录运行。同一个 `launch.py` 为本地 WebSocket 跑测和在线服务提供模型配置；推理共用 `ViduS3Pipeline`。切换配置需要重新启动服务。

| 配置 | 卡数 | 输出 | 实际执行 |
|---|---:|---|---|
| `single-576` | 1 | 576×1024 | Backbone 3 步、7 个历史 latent 平面；不跑 Refiner，288×512 解码后双三次放大 |
| `single-768` | 1 | 768×1376 | Backbone 2 步、4 个固定历史 latent 平面；不跑 Refiner，384×688 解码后双线性放大 |
| `eight-576` | 8 | 576×1024 | 4 张 Backbone + 4 张 Refiner / LightVAE；3 步 + 1 步，全尺寸精炼和解码 |
| `eight-768` | 8 | 768×1376 | 同一 4+4 配置，切换到 768×1376 输出 |

单卡是画质有取舍的实时预设；八卡沿用本地已验收的完整 Refiner 配置。八卡预设需要逻辑卡 `0–7`，所以在当前只有 8 张卡的节点上，单卡与八卡服务只能切换运行。八卡运行前先在前台停掉同机单卡服务；换端口不会腾出卡。

从同一个目录跑官方 721 帧例子。默认一次同长度预热，之后测三次；输出目录必须是新目录。

```bash
python3 examples/vidu_s3/avatar_mini/launch.py benchmark single-576 /tmp/avatar-single-576 --device 1
python3 examples/vidu_s3/avatar_mini/launch.py benchmark eight-768 /tmp/avatar-eight-768
```

快速验证可以加 `--frames 25 --repeat 1`。结果目录包含逐请求 `results.json`、首个可播放片 `first-playable.mp4` 和完整 `avatar.mp4`。要查看命令和配置且不占卡，追加 `--dry-run`。

在线服务命令，按需选一条，在前台运行：

```bash
# 单卡
python3 examples/vidu_s3/avatar_mini/launch.py serve single-576 --device 1 --port 8000

# 八卡
python3 examples/vidu_s3/avatar_mini/launch.py serve eight-768 --port 8008
```

同一配置的客户端命令在另一个终端运行。服务和客户端使用相同的配置名、端口；客户端配置名决定发给服务的分辨率。用完在服务终端按 Ctrl+C 停止。

```bash
python3 examples/vidu_s3/avatar_mini/launch.py request single-576 /tmp/avatar-single-576.mp4 --port 8000
python3 examples/vidu_s3/avatar_mini/launch.py request eight-768 /tmp/avatar-eight-768.mp4 --port 8008
```

请求默认使用官方肖像、音频和时间轴，24 FPS、721 帧。可用 `VIDU_MODEL_ROOT`、`VIDU_ASSETS`、`VIDU_RUNTIME_ROOT`、`VIDU_PYTHON` 覆盖本机的模型、示例、运行时和解释器路径。跑基准时，示例目录需位于 Git 仓库内，以便记录输入版本。默认模型先查 `/tmp/vidu-refiner-comm-model`，再使用同级共享盘 `models/Vidu-S3-Avatar-Mini`。卡号也可通过 `VIDU_CARD` 指定；`--device` 只用于单卡。服务默认只监听本机 `127.0.0.1`，除非显式传 `--host`。

需要在启动时生成一条预热样例，可通过旧工具生成请求，然后给 `serve` 加 `--warmup-request`；`384` 对应 576 档，`512` 对应 768 档。预热不会作为正式请求计时。

```bash
python3 examples/online_serving/vidu_s3/avatar_mini/make_warmup_request.py \
  ../Vidu-S3-reference/assets /tmp/avatar-warmup-576.json --resolution 384
python3 examples/vidu_s3/avatar_mini/launch.py serve single-576 --port 8000 \
  --warmup-request /tmp/avatar-warmup-576.json
```

从同一工作树实跑过 `single-576` 和 `eight-768` 各一条完整 721 帧请求。首片和完整成片均与各自原验收媒体逐字节一致。单卡首片/E2E/p95 为 2.145 s / 29.025 s / 465.9 ms；八卡为 1.931 s / 29.977 s / 485.4 ms。这是启动入口复核，不替代已归档的多次热测和画质结论。

正式 `serve` 入口已验证单卡启动和 25 帧预热。八卡在线配置与已实测的八卡基准配置逐项一致；本次独立启动 API 服务时，设备锁检测到另一个任务占用其中四张卡，在线预热尚未复测。
