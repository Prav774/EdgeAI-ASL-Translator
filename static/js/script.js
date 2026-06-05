// Frontend controller for the ISL Translator
const $ = (id) => document.getElementById(id);

async function post(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : null,
  });
  return res.json().catch(() => ({}));
}

$("btn-start").onclick  = () => post("/start");
$("btn-stop").onclick   = () => post("/stop");
$("btn-append").onclick = () => post("/append");
$("btn-del").onclick    = () => post("/delete");
$("btn-clear").onclick  = () => post("/clear");
$("btn-speak").onclick  = async () => {
  const text = $("sentence").innerText.trim();
  await post("/speak", { text });
};

async function poll() {
  try {
    const r = await fetch("/status");
    const s = await r.json();
    $("current-sign").textContent = s.current_sign || "—";
    const conf = Math.round((s.confidence || 0) * 100);
    $("conf-bar").style.width = conf + "%";
    $("conf-text").textContent = conf + "%";
    $("sentence").textContent = s.sentence || "Your translated text will appear here…";
  } catch (e) {}
}
setInterval(poll, 200);
poll();
