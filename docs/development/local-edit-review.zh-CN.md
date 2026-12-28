# 验收时间线上的局部返修

[English](local-edit-review.md) · [文档索引](../README.md)

去字工具执行成功后，结果可能还在素材库里。这个查询会逐段核对已保存的时间线究竟用了哪个版本。执行前先保存用户原话并固定选中的片段 ID。后续生成了多少份素材，都不能扩大用户允许修改的范围。

## 在本地复现实验

在仓库根目录执行。示例使用 Python 3.12、uv 和仓库锁定的依赖。系统需能调用 FFmpeg 与 ffprobe，支持 libx264、AAC、anoisesrc 和 delogo。以下命令适用于 macOS 和 Linux，运行前请确认虚拟环境和输出目录尚未创建。

```sh
uv venv --python 3.12 .venv &&
sed '/^-e \.$/d' requirements.txt > .venv/replay-requirements.txt &&
uv pip install --python .venv/bin/python --no-deps -r .venv/replay-requirements.txt
export PYTHONPATH="$PWD/packages/core/src:$PWD/apps/api/src"
.venv/bin/python scripts/bench_local_edit.py --output ../od-review-01
.venv/bin/python -m pytest -q tests/python/timeline/test_local_edit_review.py
```

这里从源码运行 Python，不会构建桌面端或网页。完整安装见[打包说明](packaging.md)。脚本会新建独立的测试工程。复跑时更换输出目录即可保留上一轮证据。

## 查询约定

在 Agent 里调用 `query` 工具。下面的 ID 需要替换成当前工程的真实值。示例适用于还没有确认候选结果的情况。

```json
{
  "type": "timeline.reviewLocalEdit",
  "editorId": "2ac529d4-845d-4a9f-b265-8a8da029936c",
  "baseRevision": 1,
  "expectedRevision": 2,
  "targets": [{"clipId": "middle"}]
}
```

候选已经选定时，在对应的目标内加入 `candidate`，包含已登记的 `assetId`、`revision`、`fingerprint` 和 `kind`。完整请求样例在 `report.json` 的 `trace` 中。HTTP 入口为 `POST /api/creation/projects/{projectId}/queries`，沿用项目的请求头，在正文增加工程 ID 和新查询 ID，即 `projectId`、`queryId`。通过 Agent 调用时由宿主注入这两项。

- 传入时间线文档 ID。两个版本号都属于该文档。一次可指定 1 至 100 个互不重复的视频片段。即使同一素材出现多次，也只允许改选中的实例。
- `pass` 表示当前快照里的引用、剪辑参数、布局及受保护片段通过检查。成片还需要独立验收。
- `fail` 表示发现明确偏差。遇到 `inspect_execution`，说明目标仍用原片且未提供候选，需要查看真实任务记录。只有所有未通过片段都属于 `ready_not_applied` 时才给出 `rebind` 建议。
- `unknown` 表示版本不符或缺少证据。暂停写入并重读工程。用户改动使版本变化后，旧建议失效。

查询本身只读。只有测试脚本会在隔离工程中通过带版本号的 `editor.save` 执行建议。检查会读取候选的直接来源和工具任务 ID，或核对已成功的生成任务及其输入。工具任务 ID 无法证明用户授权或画面质量。候选由调用者指定，当前支持与原素材时间轴对齐的完整替换文件。时长、尺寸相同也不能保证画面同步。当前功能不解析自然语言，不拆分镜头，也不检查局部掩码和真实画面语义。

## 看懂实验结果

按顺序播放 `original.mp4`、`middle-only.mp4`、`all-three.mp4`。原片包含三个一秒镜头。工程第 2 版满足“只擦中段”。同一版改按“三段都擦”检查，首段已有结果但没被采用，尾段需要查任务记录。样例确认尾段从未执行后，只为尾段增加一次 FFmpeg 处理。保存并重开第 3 版后，三段全部通过。此时若按原来的“只擦中段”检查，会发现首尾两处越界。

独立验收只读取原片、待验文件和已冻结的范围，逐帧检查 72 帧灰度画面，比较 AAC 音频包内容。故意将旧版视频当作三段完成品，能定位到从零开始编号的第 0–23 和 48–71 帧。合格文件经 `timeline.publishRender` 发布，再次打开工程核对文件字节、来源列表和时间线版本。

这三个样片用 FFmpeg 按已保存的引用顺序拼接。亮度检查只适合当前深色背景、白色标签的样例。正式编辑器导出、真实镜头质量、声音时序、模型效果和端到端耗时仍需单独验证。
