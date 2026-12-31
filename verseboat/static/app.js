"use strict";
const el = (id) => document.getElementById(id);
const form = el("draft");
const buttons = ["run", "again", "save", "copy", "size"].map(el);
let poem;
let timer;

function notify(message) {
  clearTimeout(timer);
  el("status").textContent = message;
  timer = setTimeout(() => {
    el("status").textContent = "";
  }, 2400);
}

function show(result) {
  poem = result;
  el("by").textContent = "由 " + el("size").selectedOptions[0].textContent + " 在本机生成";
  const verse = el("verse");
  const h2 = document.createElement("h2");
  h2.textContent = poem.title;
  if (poem.title.length > 6) h2.classList.add("wide");
  if (poem.title.length > 9) h2.classList.add("extra");
  const lines = poem.lines.map((text) => {
    const p = document.createElement("p");
    p.textContent = text;
    return p;
  });
  verse.classList.toggle("long", lines.length === 8);
  verse.replaceChildren(h2, ...lines);
  el("kind").textContent =
    (poem.lines[0].length === 6 ? "五言" : "七言") + " · " + (lines.length === 4 ? "四句" : "八句");
}

async function write(random = false) {
  if (el("run").disabled) return;
  if (random) el("seed").value = crypto.getRandomValues(new Uint32Array(1))[0];
  if (!form.reportValidity()) return;
  const request = {
    size: el("size").value,
    title: el("title").value.trim(),
    keywords: el("words").value.trim(),
    width: Number(form.elements.width.value),
    lines: Number(form.elements.lines.value),
    acrostic: el("head").value.trim(),
    temperature: Number(el("temp").value),
    seed: Number(el("seed").value),
    rhyme: el("rhyme").checked,
    weave: el("weave").checked,
  };
  buttons.forEach((b) => (b.disabled = true));
  el("error").textContent = "";
  el("paper").setAttribute("aria-busy", "true");
  el("wait").hidden = false;
  try {
    const response = await fetch("/compose", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
    const result = await response.json();
    if (response.ok) {
      show(result);
      if (matchMedia("(max-width:780px)").matches) el("paper").scrollIntoView({ block: "center" });
    } else {
      el("error").textContent = result.error || "请修改输入后重试。";
      el("error").scrollIntoView({ block: "nearest" });
    }
  } catch {
    el("error").textContent = "未能连接本地模型，请检查服务是否仍在运行。";
  } finally {
    el("wait").hidden = true;
    el("paper").removeAttribute("aria-busy");
    buttons.forEach((b) => (b.disabled = !poem && ["copy", "save"].includes(b.id)));
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  write();
});
el("again").onclick = () => write(true);
el("size").onchange = () => write();
el("help").onclick = () => el("guide").showModal();
el("temp").oninput = () => (el("degrees").textContent = Number(el("temp").value).toFixed(2));
el("copy").onclick = async () => {
  const text = "《" + poem.title + "》\n" + poem.lines.join("\n");
  try {
    await navigator.clipboard.writeText(text);
    notify("已复制");
  } catch {
    const range = document.createRange();
    range.selectNodeContents(el("verse"));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    notify("请按 Ctrl+C 复制");
  }
};

el("save").onclick = async () => {
  try {
    const artwork = new Image();
    artwork.src = "/ink.svg";
    await artwork.decode();
    const canvas = document.createElement("canvas");
    canvas.width = 1860;
    canvas.height = 1400;
    const ctx = canvas.getContext("2d");
    ctx.scale(2, 2);
    ctx.drawImage(artwork, 0, 0, 930, 700);
    ctx.fillStyle = "#173832";
    ctx.textAlign = "center";
    const font = '"STKaiti","KaiTi","SimSun",serif';
    const line = (value, x, y, px, dy) => {
      ctx.font = px + "px " + font;
      Array.from(value).forEach((ch, i) =>
        ctx.fillText(ch === "，" ? "︐" : ch === "。" ? "︒" : ch, x, y + dy * i),
      );
    };
    const gap = Math.min(56, 410 / poem.title.length);
    line(poem.title, 760, 140, Math.min(46, gap * 0.85), gap);
    const many = poem.lines.length === 8;
    poem.lines.forEach((s, i) => line(s, 655 - i * (many ? 57 : 74), 175, many ? 32 : 38, 46));
    ctx.fillStyle = "#a64230";
    ctx.strokeStyle = ctx.fillStyle;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(812, 115, 31, 61);
    line("诗舟", 828, 140, 20, 25);
    ctx.fillStyle = "#506660";
    ctx.font = "16px " + font;
    ctx.fillText(el("kind").textContent, 84, 65);
    const link = document.createElement("a");
    link.download = poem.title + "-" + poem.seed + ".png";
    const png = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    if (!png) throw Error("PNG encoding failed");
    const url = URL.createObjectURL(png);
    link.href = url;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
    notify("已导出 PNG");
  } catch {
    notify("保存失败，请重试");
  }
};
async function start() {
  const response = await fetch("/models");
  const info = await response.json();
  for (const [key, label] of Object.entries(info.models)) {
    const option = new Option(key === "custom" ? label : key + " · " + label, key);
    el("size").add(option);
  }
  el("size").value = info.default;
  await write();
}
start().catch(() => {
  el("error").textContent = "模型列表加载失败，请检查本地服务。";
});
