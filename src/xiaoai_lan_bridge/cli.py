"""Terminal entry point for configuration checks, login and the bridge."""
from __future__ import annotations

import argparse
import asyncio
import getpass
import logging
import os
import sys
from pathlib import Path

from .config import BridgeConfig, initialize_config, load_config, suggested_speakers
from .errors import BridgeError, ConfigurationError, LoginRequired
from .gateway import ChatGateway
from .instance import exclusive_voice
from .passport import InteractiveLoginError
from .routing import resolve_voice_gateway
from .runtime import BridgeRuntime, select_speakers
from .xiaomi import XiaomiClient


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="xiaoai-lan", description="小爱音箱局域网 AI 语音桥")
    parser.add_argument("--config", type=Path, default=Path("bridge.toml"), help="TOML 配置文件")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="初次使用时准备本机设置")
    panel = sub.add_parser("panel", help="在本机打开设置和试播面板")
    panel.add_argument("--port", type=int, default=8765, help="本机面板端口")
    panel.add_argument("--demo", action="store_true", help="使用演示设备，无需连接小米")
    login = sub.add_parser("login", help="在终端连接小米音箱")
    login.add_argument("--username", help="小米账号。省略时在终端输入。")
    devices = sub.add_parser("devices", help="列出小米账号可见的音箱")
    devices.add_argument("--show-ids", action="store_true", help="额外显示设备编号，便于手工匹配")
    check = sub.add_parser("check", help="验证音箱配置和设备归属")
    check.add_argument("--only", metavar="NAME", help="仅核查此配置名称")
    gateway = sub.add_parser("diagnose-gateway", help="用一句测试问题验证 AI 网关")
    gateway.add_argument("--prompt", default="请用一句中文回答：你已连通本地语音网关。")
    test = sub.add_parser("test-tts", help="只向指定的音箱发送一段测试播报")
    test.add_argument("name", help="配置中的音箱名称")
    test.add_argument("--text", default="这是一条语音桥接测试。")
    run = sub.add_parser("run", help="运行小爱语音桥")
    run.add_argument("--only", metavar="NAME", help="仅启用此配置名称")
    run.add_argument("--dry-run", action="store_true", help="仅观察是否识别到前缀，不调用 AI 或音箱播报")
    return parser


def _make_gateway(config: BridgeConfig, model: str | None = None) -> ChatGateway:
    return ChatGateway(
        config.gateway_base_url,
        model or config.gateway_model,
        api_key=config.gateway_api_key,
        timeout_seconds=config.gateway_timeout,
        system_prompt=config.system_prompt,
        max_reply_chars=config.max_reply_chars,
        history_turns=config.history_turns,
    )


def _read_credentials(username_argument: str | None) -> tuple[str, str]:
    account = username_argument or os.environ.get("XIAOAI_MI_USER", "")
    secret = os.environ.get("XIAOAI_MI_SECRET", "")
    try:
        if not account:
            account = input("小米账号：").strip()
        if not secret:
            if not sys.stdin.isatty():
                raise ConfigurationError("请在交互终端中运行 login，以便输入账号密码及可能需要的验证码。")
            secret = getpass.getpass("小米账号密码：")
    except EOFError:
        raise ConfigurationError("请在交互终端中运行 login。") from None
    if not account or not secret:
        raise ConfigurationError("请输入小米账号和密码。")
    return account, secret


async def _execute(args: argparse.Namespace) -> None:
    if args.command == "init":
        created = initialize_config(args.config)
        print("本机设置已创建。" if created else "已保留现有设置。")
        print("运行 xiaoai-lan panel 打开本机设置。")
        return
    if args.command == "panel":
        from .panel import serve_panel
        if not 1 <= args.port <= 65535:
            raise ConfigurationError("面板端口必须在 1 到 65535 之间。")
        print(f"请在这台主机的浏览器打开 http://127.0.0.1:{args.port}/", flush=True)
        try:
            await serve_panel(args.config, port=args.port, demo=args.demo)
        except OSError:
            raise ConfigurationError("无法打开本机面板，请检查是否已有实例，或使用 --port 选择空闲端口。") from None
        return
    needs_gateway = args.command == "diagnose-gateway" or (args.command == "run" and not args.dry_run)
    config = load_config(args.config, require_speakers=False, require_gateway=needs_gateway)
    if args.command == "run" and not args.dry_run and not config.speakers:
        raise ConfigurationError("请在本机面板试播并确认想启用的音箱。命令行直接运行需要显式配置已验收的 [[speakers]]。")

    if args.command == "diagnose-gateway":
        if not args.prompt.strip() or len(args.prompt) > config.max_question_chars:
            raise ConfigurationError("测试问题不能为空，也不能超过 max_question_chars。")
        model = await resolve_voice_gateway(config)
        async with _make_gateway(config, model) as gateway:
            answer = await gateway.answer("cli-probe", args.prompt)
        print(f"网关已返回文本：{answer}")
        return

    if args.command == "login":
        username, secret = _read_credentials(args.username)
        async with XiaomiClient(config.token_path, username, secret, allow_login=True) as xiaomi:
            try:
                speakers = await xiaomi.list_speakers()
            except InteractiveLoginError:
                raise
            except LoginRequired:
                raise LoginRequired("会话文件已保存，但音箱列表未接受这次授权。请在米家 App 核对绑定账号。") from None
            except BridgeError as exc:
                raise BridgeError(f"会话文件已保存，读取音箱列表失败。{exc}") from None
        print(f"小米会话已保存，可见 {len(speakers)} 台音箱。")
        return

    async with XiaomiClient(config.token_path) as xiaomi:
        discovered = await xiaomi.list_speakers()
        if args.command == "devices":
            for device in discovered:
                details = f"{device.name}\t{device.hardware}"
                if args.show_ids:
                    details += f"\tdeviceID={device.mina_id}\tmiotDID={device.miot_did}"
                print(details)
            if not discovered:
                print("账号内未发现音箱。请检查米家账号和设备绑定。")
            return

        name = args.name if args.command == "test-tts" else args.only
        configured = config.speakers or suggested_speakers(device.hardware for device in discovered)
        targets = tuple(item for item in configured if name is None or item.name == name)
        if not targets:
            raise ConfigurationError("未找到指定的配置名称，请检查 [[speakers]] 中的 name。")
        selected = select_speakers(targets, discovered)
        if args.command == "check":
            for item in selected:
                print(f"{item.config.name}\t{item.speaker.hardware}\t播报模式 {item.config.tts_mode}")
            return
        if args.command == "test-tts":
            if not args.text.strip() or len(args.text) > config.max_reply_chars:
                raise ConfigurationError("播报文本不能为空，也不能超过 max_reply_chars。")
            item = selected[0]
            await xiaomi.speak(item.speaker, args.text, item.config.tts_mode)
            print(f"「{item.config.name}」的播报请求已受理，请确认是否听到。")
            return

        logging.info("语音桥已启动，选中 %d 台音箱，触发前缀为「%s」。", len(selected), config.trigger)
        if args.dry_run:
            await BridgeRuntime(config, selected, xiaomi, None, dry_run=True).run()
        else:
            with exclusive_voice(config.token_path):
                model = await resolve_voice_gateway(config)
                async with _make_gateway(config, model) as gateway:
                    await BridgeRuntime(config, selected, xiaomi, gateway).run()


def main() -> int:
    args = _parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    # Third-party login exceptions can contain raw service responses.
    logging.getLogger("miservice").setLevel(logging.CRITICAL + 1)
    try:
        asyncio.run(_execute(args))
    except LoginRequired as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except BridgeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
