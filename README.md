# XiaoAI LAN Bridge

> **开发预览版：** 三款音箱的云端会话和定向播报均待实机验收。请先按文档逐台试用，并保留原厂语音功能。

让家里的小爱音箱用你选择的模型回答特定问题。照常唤醒音箱，说「**问问人工智能，月亮为什么有圆缺？**」，桥接器会读取小米云的识别文本，把前缀后的问题发给 OpenAI 兼容网关，再让提问的那台音箱用原生 TTS 播报。直接说「现在几点了」「打开客厅灯」等普通指令，仍由小米和米家照常处理。

第一阶段无需拆机或刷机。**每句话都先到小米原生服务**，所以原机可能先答或与模型抢话。桥接器默认不向音箱发 `stop`，不执行智能家居控制工具。每次问模型都要带前缀，默认不带上轮对话。桥接器没有远程管理入口。即便模型在本机，语音识别（ASR）仍依赖小米云，云端不可用时无法离线问答。

| 拿到的设备 | 配置前要确认的事 |
| --- | --- |
| MDZ-25-DA | 云端硬件号可能是 `S12` 或 `S12A`，必须用 `devices` 发现这台的实际值。 |
| 小爱音箱 Play（L05B） | 确认为 `L05B`。Play 增强版通常为 `L05C`，需要单独评估。 |
| LX04 | 发现结果应为 `LX04`，并需实际听到这台音箱播报。 |

三款机型均待用户逐台验收。固件、账号地区和云端接口版本都可能影响会话读取或 TTS。[机型与验收清单](docs/device-matrix.md)

## 1. 在常驻主机上安装

以下命令使用 Linux 和 Bash，从项目根目录运行。0.1.0 版需要 Python **3.11 或更新版本**、可访问小米云的网络、已绑定音箱的小米账号，以及一个能响应 `POST /v1/chat/completions` 的文本模型网关。先在米家或小爱 App 中确认原机能正常回答。容器镜像基于 Python 3.12，CI 配置覆盖 3.11、3.13 和 3.14。[包元数据](pyproject.toml) · [容器构建文件](Dockerfile) · [测试矩阵](.github/workflows/test.yml)

Debian 12 或 Ubuntu 24.04 可用系统包安装 Python 工具。已有合适解释器和 `venv` 时，直接从创建虚拟环境开始。

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip curl
python3 --version
```

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
xiaoai-lan --help
```

如果系统默认 `python3` 低于 3.11，请用本机的 `python3.11` 或更新的解释器创建虚拟环境。桥接器在主机上保存依赖、私有配置和小米登录令牌，默认不建录音或问答档案。音箱使用原厂存储。完成下节准备后，可用 `du -sh .venv data` 查看虚拟环境和状态目录的磁盘占用。本地运行 Ollama 还需在网关主机为模型权重和运行内存留出空间，`ollama list` 可查看已安装模型的磁盘大小。

## 2. 复制配置，先选网关

```bash
umask 077
test -e bridge.toml || cp bridge.example.toml bridge.toml
chmod 0600 bridge.toml
install -d -m 0700 data
```

教程默认从同一目录读取 `bridge.toml`。部署到其他位置可使用 `xiaoai-lan --config /实际路径/bridge.toml 子命令`，全局选项在子命令前。配置字段以随版本发布的[配置样例](bridge.example.toml)为准，命令选项用 `xiaoai-lan --help` 或相应子命令的 `--help` 核对。

如果网关是同一台主机上的 Ollama，用下列命令查看模型。选一个可对话的模型，把返回的完整 `id`（含标签）填进 `bridge.toml` 的 `[gateway].model`，替换 `your-chat-model`。

```bash
curl -fsS --max-time 10 http://127.0.0.1:11434/v1/models | python -m json.tool
```

`[gateway].base_url` 填到 `/v1`，例如 `http://127.0.0.1:11434/v1`。桥接器会追加 `/chat/completions`。保留 `[bridge].trigger = "问问人工智能"` 和 `[gateway].history_turns = 0`，先做单次问答。免鉴权本机 Ollama 可直接使用，`api_key_env` 保留样例中的变量名，环境中无需设置它。若网关需要密钥，在**启动桥接的同一个本地终端**运行以下命令，无回显输入，不把密钥写进文件、命令或聊天。

```bash
read -rsp '请输入网关 API key（输入不回显） ' XIAOAI_AI_API_KEY
printf '\n'
export XIAOAI_AI_API_KEY
```

用下面的命令向所选模型发送一句固定的测试问题。看到「网关已返回文本」说明网关能够完成一次对话。这个检查只调用模型网关。若本地模型首次加载较慢，可在私有配置中适当延长 `gateway.timeout_seconds`，使用音箱时再根据实测延迟调整 `bridge.event_max_age_seconds`。[Ollama 接口说明](https://docs.ollama.com/api/openai-compatibility)

```bash
xiaoai-lan diagnose-gateway
```

## 3. 登录，绑定一台音箱

```bash
xiaoai-lan login
xiaoai-lan devices
```

小米账号、密码和可能出现的验证码只在自己的交互终端输入。样例将 token 保存到相对配置目录的 `data/mi-token.json`。私有目录用 `0700`，token 文件用 `0600`。`devices` 默认列出音箱名称与云端硬件号。

样例有「初代」「Play」「触屏」三个 `[[speakers]]` 项。先对照机身与发现结果，记录这台的实际硬件号，再用下一节的 `--only` 选一台。编辑私有 `bridge.toml`，移除家里没有的设备项。配置项含义如下。

| 配置项 | 填写方式 |
| --- | --- |
| `name` | 各不相同的别名，供 `--only` 和定向播报选择。可沿用样例原名 |
| `hardware` | 优先填写发现的实际值。样例中的 `MDZ-25-DA` 可匹配唯一的 `S12` 或 `S12A`，仍需从 `devices` 和 `check` 确认是哪一个。`L05B` 和 `LX04` 按各自的云端硬件号匹配 |
| `mina_id`、`miot_did` | 可选。唯一匹配时自动绑定。如需固定身份，在本地运行 `xiaoai-lan devices --show-ids`，将同一行的 `deviceID`、`miotDID` 分别写入这两项，两个值都用引号。完整结果只在本地查看 |
| `tts_mode` | `auto` 为初代选择 MiNA，为 L05B 和 LX04 选择 MIoT。每次只发一次，真实可用性请通过 `test-tts` 确认 |

若账号内有两台相同云端硬件号的音箱，云会话可能无法区分来源。即使指定了 ID，桥接器也会拒绝启用这组设备，以免把回答播到另一间房。

## 4. 检查、运行、听一次回答

以下从样例中的「初代」开始，测其他设备时把名称换成 `Play` 或「触屏」。先核查配置是否和发现结果一致，再在目标音箱旁执行定向播报测试，亲耳确认哪台出了声。

```bash
xiaoai-lan check --only '初代'
xiaoai-lan test-tts '初代'
```

也可先运行 `xiaoai-lan run --only '初代' --dry-run`，说一句带前缀的问题，观察终端是否检测到前缀。这一步只读云会话。按 `Ctrl+C` 退出观察后，再启动这台的正常问答。

```bash
xiaoai-lan run --only '初代'
```

保留这个终端，每个账号只运行一份桥接器。先问「现在几点了」，应听到原生回答，网关无新增请求。再问「问问人工智能，请只回答蓝色」，应有一次模型请求，并从提问的音箱听到回复。若听到两种声音，核对是原机先答还是两次网关请求。每测完一台按 `Ctrl+C` 停止。检查句中出现前缀、只说前缀、串台、重启和网关失效的步骤见[验收清单](docs/device-matrix.md)。

把私有配置限定为已逐台通过的设备，再运行以下命令一起启用。

```bash
xiaoai-lan check
xiaoai-lan run
```

前台按 `Ctrl+C` 即可停止桥接。若使用服务管理器或容器，请停止管理器中的实例并关闭自动重启，确认没有第二份进程接手。再正常问时，检查没有新增桥接网关请求。回滚只涉及主机进程，音箱无需恢复固件。更换主机、清理本地令牌以及凭据泄露的处理见[安全与停服说明](docs/security.md)。

## 在容器里访问宿主机 Ollama

普通 Docker 桥接网络中的 `127.0.0.1` 和 `localhost` 都指向**容器自身**。宿主机能列出模型，并不能证明容器也能访问。按部署方式选一个地址写入容器实际读取的 `bridge.toml`。

| 网关在哪里 | 容器内使用的地址和条件 |
| --- | --- |
| Docker Desktop 的宿主机 | 可用 `http://host.docker.internal:11434/v1`，从容器内验证。 |
| Linux Docker Engine 的宿主机 | 用容器可路由的宿主机地址，或添加 `--add-host=host.docker.internal:host-gateway` 后使用上述域名。Ollama 需监听可从容器到达的宿主接口，且防火墙允许该来源。仅添加主机名映射不能改变回环监听。 |
| 与桥接器同一自定义 Docker 网络的 Ollama 服务 | 例如服务名为 `ollama` 时用 `http://ollama:11434/v1`。 |

仓库附带的 [Compose 配置](compose.yaml) 在原生 Linux 上使用 `network_mode: host`，容器共享宿主机网络，所以可保留宿主的 `http://127.0.0.1:11434/v1`。改为普通桥接网络后，须使用上表中的可路由地址。免鉴权的 Ollama 应限制访问来源，避免把 11434 暴露到公网。[Docker 主机地址映射](https://docs.docker.com/reference/cli/docker/container/run/#add-host) · [Ollama 网络配置](https://docs.ollama.com/faq#how-can-i-expose-ollama-on-my-network)

原生 Linux 上，先完成第 2 节的配置和目录准备。下面的命令让容器以当前普通用户的 UID/GID 运行，共用宿主的私有 token 目录。配置只读挂载，首次登录使用交互终端。若已用同一目录完成登录，可直接运行发现和诊断。

```bash
export XIAOAI_UID="$(id -u)" XIAOAI_GID="$(id -g)"
docker compose build bridge
docker compose run --rm bridge diagnose-gateway
docker compose run --rm bridge login
docker compose run --rm bridge devices
```

构建时需要访问 Python 官方镜像和 PyPI。已有可信的 Python 3.12 基础镜像时，可用 `XIAOAI_PYTHON_IMAGE` 指定它。容器网络无法下载依赖时，可先按第 1 节在宿主机安装并运行。

按第 3 节核对设备。在宿主停止同组设备的其他实例后，可用 `docker compose run --rm bridge run --only '初代'` 在前台逐台验收，测完按 `Ctrl+C`。只把已通过的设备保留在宿主配置中，再启动常驻服务。

```bash
docker compose run --rm bridge check
docker compose up -d bridge
```

要回到纯原生使用方式，停止桥接服务即可。私有配置和 token 仍保存在宿主机。

```bash
docker compose stop bridge
```

## 按现象排障

| 现象 | 先检查什么 |
| --- | --- |
| 找不到 `xiaoai-lan`、配置读取失败 | 在仓库根目录激活 `.venv`，确认 `python -m pip install -e .` 成功，检查当前目录和 TOML 语法。 |
| 登录失效、列表没有目标音箱 | 用原生 App 核对账号、地区、绑定和在线状态。停止后台实例，用同一服务用户在终端重新 `login`、`devices`。不要把验证码或 token 发给他人。 |
| 网关拒绝连接、返回 401/403 或 404 | 在进程实际所在的宿主机或容器里运行 `diagnose-gateway`。核对路由、监听地址、变量名与进程环境、URL 的 `/v1` 和所选模型完整 ID。 |
| 只听到原机，网关没有请求 | 确认 `run` 正在运行、配置对应这台音箱、识别结果以完整前缀开头。检查云会话能否读取、主机时钟是否准确，以及事件是否已过期。 |
| 网关有回答，音箱却无声 | 检查推理耗时、期间是否说了新指令、目标设备 ID、音量和 `tts_mode`。在这台的固件上实测，避免用全屋广播试错。 |
| 一句话反复播报、在错误的房间回答 | 停止所有处理这组设备的桥接实例，核对重复进程、同硬件号设备和 ID。单实例、单台设备重新验收，正常后再扩展。 |

桥接器的过滤、去重和过期规则见[第一阶段架构](docs/architecture.md)。语音、问答文本和密钥分别经过哪里，见[隐私与凭据](docs/security.md)。

## 开发与验证

安装项目后，从仓库根目录运行测试。测试使用模拟云响应、模拟音箱和临时回环 HTTP 服务，可在没有小米账号和 AI 网关的环境运行。

```bash
python -m unittest discover -s tests -v
```

## 来源与许可

XiaoAI LAN Bridge 从零独立实现，参考了 XiaoGPT 的云会话和语音播报思路。小米接入依赖 MiService，网关 HTTP 请求使用 aiohttp。项目选用 MIT 开源，分发时以所用版本随附的许可证为准。[本项目 LICENSE](LICENSE) · [架构参考与依赖许可](docs/architecture.md#架构参考与许可)
