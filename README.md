# XiaoAI LAN Bridge · 家中助手

照常叫「小爱同学」。想问模型时，说「问问人工智能，月亮为什么有圆缺？」。等回答时改变主意，可以说「小爱同学，取消回答」。原机的天气、音乐和米家控制继续由小米处理。

**家庭试用版。** 桥接器在家中主机运行，无需刷机。MDZ-25-DA、L05B 和 LX04 为目标设备，三个型号的现场听感、云端识别和米家共存都需要在各自固件上验证。原生语音先经过小米，原机可能先开口。模型回复也经过小米 TTS，同屋的人能听见。 [机型与验收](docs/device-matrix.md) · [隐私与停用](docs/security.md)

## 先试一遍

在项目目录使用 Python 3.11 或更高版本。演示可断外网运行，模拟音箱不出声。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
xiaoai-lan panel --demo
```

在**运行助手的主机**打开 <http://127.0.0.1:8765/>。选一台演示音箱，依次试播、确认声音位置、开启和暂停。按 `Ctrl+C` 结束演示。

## 接入家里的音箱

```bash
xiaoai-lan init
xiaoai-lan login
xiaoai-lan panel
```

首次设置自动创建私有配置，再次运行 `init` 会保留原文件。账号、密码和验证码只在本地终端输入。打开本机管理页，检查连接，站到要使用的音箱旁试播，听到声音后确认。**只为确认过的音箱开启问答**。声音位置不对就点「没听到或位置不对」。已经确认的设备可以暂停后撤销确认。停止面板会结束它启动的问答任务，重新启动后要重新确认。命令行的直接运行模式留给已经完成验收的管理者。

默认自动匹配账号内支持的音箱，默认模型为本机 Ollama 安装的对话模型。MDZ-25-DA 需要对应实际硬件号 `S12` 或 `S12A`。同型号重复、设备编号冲突时，先解决归属再启用。L05B 与通常标为 L05C 的 Play 增强版分别处理。 [设备验证说明](docs/device-matrix.md)

### 选择模型

默认通过 `http://127.0.0.1:11434/v1` 使用本机 Ollama，并检查模型元数据。自动选择只考虑已安装且声明支持文本生成的候选，排除已知远端标记。也可以在私有 `bridge.toml` 中填写具体的 `[gateway].model`。用 `xiaoai-lan diagnose-gateway` 发送一条合成短问，亲自检查首轮等待时间和回答。

使用 Magpie 或其他 OpenAI 兼容网关时，先与家人确认哪些内容可以离开本机。**监听在本机的网关也可能使用云端上游。** 明确选择网关、模型、密钥环境变量和外部处理许可。这里的示例模型名须替换成你的网关实际提供的对话模型。

```toml
[gateway]
base_url = "http://127.0.0.1:3425/v1"
model = "provider/model"
allow_external_voice = true
api_key_env = "XIAOAI_AI_API_KEY"
```

需要密钥时，在可信终端用 `read -rs XIAOAI_AI_API_KEY` 输入后运行 `export XIAOAI_AI_API_KEY`。跨主机携带密钥须使用 HTTPS。本机模型故障时保持安静，桥接器不会自行改用云模型。高级参数、限时和按机配置见[配置示例](bridge.example.toml)。

### 常用操作

| 情况 | 操作 |
| --- | --- |
| 有人在一个房间休息 | 在对应音箱旁点「暂停这台」。其他房间继续工作。点「恢复这台」后只接受新问题。 |
| 暂停所有 AI 回答 | 点「暂停语音问答」。再次需要时点「恢复语音问答」。已交给小米的播报仍可能出声。 |
| 只想放弃刚提出的问题 | 在同一台音箱说「小爱同学，取消回答」。桥接器读到这句话后撤销还没发送的回答。 |
| 只在一台听到原机回答 | 管理者先 `xiaoai-lan devices`，再 `xiaoai-lan check --only 'Play'`。在场时用 `xiaoai-lan test-tts 'Play'` 定向试播并听音。 |
| 要观察 AI 前缀是否被识别 | `xiaoai-lan run --only '初代' --dry-run`。该模式读取真实小米会话，仅观察触发，不调用模型或播报。 |
| 在终端运行已验收设备 | 退出面板中的问答，执行 `xiaoai-lan run --only '触屏'` 或 `xiaoai-lan run`。同一组设备同时只用一个运行入口。 |
| 云端要求重新登录 | 在本机终端执行 `xiaoai-lan login`，回到管理页检查连接并重新确认。 |

### Docker

Linux 的 [Compose 配置](compose.yaml) 共享宿主网络。先完成 `xiaoai-lan init` 或从样例准备 `bridge.toml`，创建 `data` 目录（`0700`），再构建并登录。

```bash
export XIAOAI_UID="$(id -u)" XIAOAI_GID="$(id -g)"
install -d -m 0700 data
docker compose build bridge
docker compose run --rm bridge login
docker compose run --rm bridge panel
```

已验收并选定设备后，还可在管理者直接运行模式下使用 `docker compose up -d bridge`，停止时用 `docker compose stop bridge`。普通容器网络中的回环地址指向容器本身。跨主机的 Ollama/Magpie 路由需要明确配置。镜像构建依赖基础镜像和 PyPI，可用 `XIAOAI_PYTHON_IMAGE` 指定已有的可信基础镜像。

## 规划与开发

- [家庭需求、取舍和验证计划](docs/household-plan.md) · [性能实验和不变量](docs/verification.md)
- [数据流及架构](docs/architecture.md) · [安全边界](docs/security.md)
- [开源许可](LICENSE) · [接口与第三方项目来源](docs/architecture.md#架构参考与许可)

测试使用合成设备、临时目录和回环 HTTP 服务。运行完整版性质测试请安装测试依赖。

```bash
python -m pip install -e '.[test]'
python -W error::ResourceWarning -m unittest discover -s tests -v
```
