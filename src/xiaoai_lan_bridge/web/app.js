"use strict";

const token = document.querySelector('meta[name="home-action"]').content;
const label = document.getElementById("headline");
const description = document.getElementById("explanation");
const instruction = document.getElementById("instruction");
const command = document.getElementById("command");
const feedback = document.getElementById("feedback");
const primary = document.getElementById("primary");
const devices = document.getElementById("devices");
let pending = false;
let revision = 0;
let previousDevices = "";

const scenes = {
  needs_config: ["准备本机设置", "在运行助手的主机上创建设置，再回来检查连接。", "refresh", "重新检查", "xiaoai-lan init"],
  needs_login: ["连接小米音箱", "米家指令可以照常使用。首次连接或会话失效时，只在这台主机的终端登录。", "refresh", "登录后检查", "xiaoai-lan login"],
  needs_check: ["检查音箱连接", "检查这台主机是否能看到你的小米音箱。", "refresh", "检查连接"],
  ready: ["确认声音来自哪台音箱", "靠近音箱试播一句，听到正确的声音后再开启问答。", "start", "开启语音问答"],
  running: ["语音问答已开启", "只有说出约定开头，问题才会交给模型。日常米家指令照常使用。", "pause", "暂停语音问答"],
  paused: ["语音问答已暂停", "原来的小爱和米家功能可以继续使用。", "start", "恢复语音问答"],
  error: ["暂时无法继续", "已有的米家服务照常使用。请检查连接后再试。", "refresh", "重新检查"],
};

function button(text, action, device) {
  const element = document.createElement("button");
  element.type = "button";
  element.className = "secondary";
  element.textContent = text;
  element.dataset.action = action;
  element.dataset.device = device;
  element.addEventListener("click", () => send(action, device));
  return element;
}

function renderDevices(list, running) {
  // Do not rebuild rows or move keyboard focus on a background status check.
  const next = JSON.stringify([list, running]);
  if (next === previousDevices) return;
  previousDevices = next;
  const rows = document.createDocumentFragment();
  for (const speaker of list) {
    const row = document.createElement("li");
    row.className = "device";
    const details = document.createElement("div");
    const name = document.createElement("p");
    name.className = "device-name";
    name.textContent = speaker.name;
    const state = document.createElement("p");
    state.className = "device-status";
    state.textContent = speaker.quiet ? "这台已暂停" : speaker.verified ? "声音已确认" : speaker.tested ? "刚才只在这台听到了吗？" : "待试播";
    details.append(name, state);
    row.append(details);
    const actions = document.createElement("div");
    actions.className = "device-controls";
    if (running && speaker.verified) {
      actions.append(button(speaker.quiet ? "恢复这台" : "暂停这台", speaker.quiet ? "resume_room" : "quiet", speaker.id));
    } else if (!running && speaker.verified) {
      actions.append(button("撤销确认", "reject", speaker.id));
    } else if (!running && speaker.tested) {
      actions.append(button("只在这里听到", "confirm", speaker.id), button("没听到或位置不对", "reject", speaker.id));
    } else if (!running) {
      actions.append(button("让它说一句", "test", speaker.id));
    }
    if (actions.childElementCount) row.append(actions);
    rows.append(row);
  }
  devices.replaceChildren(rows);
}

function render(state) {
  const [title, help, action, actionLabel, commandText] = scenes[state.phase] || scenes.error;
  const list = Array.isArray(state.devices) ? state.devices : [];
  const verified = list.some(speaker => speaker.verified);
  const running = state.phase === "running";
  const demo = state.mode === "demo";
  document.getElementById("demo").hidden = !demo;
  document.getElementById("marker").classList.toggle("on", running || verified);
  label.textContent = state.phase === "ready" && verified ? "可以开启语音问答" : title;
  description.textContent = state.message || (state.phase === "ready" && verified ? "只有确认过声音的音箱会参与问答。" : help);
  instruction.hidden = !commandText;
  command.textContent = commandText || "";
  primary.dataset.action = action;
  primary.textContent = actionLabel;
  primary.hidden = action === "start" && !verified;
  document.getElementById("rooms").hidden = !list.length;
  renderDevices(list, running);
  document.getElementById("phrase").hidden = !running;
  document.getElementById("voice-example").textContent = `小爱同学，${state.trigger || "问问人工智能"}，月亮为什么有圆缺？`;
}

function setPending(value) {
  pending = value;
  document.querySelectorAll("button").forEach(element => { element.disabled = value; });
}

async function send(action, device) {
  if (pending) return;
  const originalFocus = document.activeElement;
  revision++;
  setPending(true);
  feedback.textContent = ({ test: "正在试播…", pause: "正在暂停…", start: "正在开启…" })[action] || "正在处理…";
  try {
    const response = await fetch("/api/action", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Home-Action": token },
      body: JSON.stringify(device ? { action, device } : { action }),
    });
    const result = await response.json();
    if (result.state) render(result.state);
    feedback.textContent = result.status || "这次操作未完成。请重新检查后再试。";
  } catch {
    feedback.textContent = "无法连接到本机助手。请重新打开页面再试。";
  } finally {
    setPending(false);
    if (originalFocus && (!originalFocus.isConnected || originalFocus.hidden || document.activeElement === document.body)) {
      const next = Array.from(devices.querySelectorAll("button")).find(element => element.dataset.device === device);
      (next || (primary.hidden ? label : primary)).focus();
    }
  }
}

async function load(initial = false) {
  if (pending || document.hidden) return;
  const current = ++revision;
  try {
    const response = await fetch("/api/state", { cache: "no-store" });
    if (!response.ok) throw new Error("state");
    const next = await response.json();
    if (!pending && current === revision) render(next);
  } catch {
    if (current === revision && !pending) {
      if (initial) render({ phase: "error", mode: "live", devices: [] });
      feedback.textContent = "暂时联系不上本机助手，正在重新检查。";
    }
  }
}

primary.addEventListener("click", () => send(primary.dataset.action));
document.getElementById("copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(command.textContent);
    feedback.textContent = "命令已复制。请在这台主机的终端运行。";
  } catch {
    feedback.textContent = "可以选中这行命令并复制，再到本机终端运行。";
  }
});
void load(true);
window.setInterval(() => { void load(); }, 2000);
document.addEventListener("visibilitychange", () => { if (!document.hidden) void load(); });
