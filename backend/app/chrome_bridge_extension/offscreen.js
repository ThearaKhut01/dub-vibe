// DubVibe — persistent offscreen bridge worker.
// Connects to the DubVibe backend hub and runs Edge-TTS WebSocket sessions
// from inside this Chrome profile, so they egress through its VPN.
let bridgeUrl = "ws://127.0.0.1:20199";
const TTS_TIMEOUT_MS = 20000;
const workerId = "chrome_" + Math.random().toString(36).slice(2, 8);
let bridgeWs = null;
let geo = { country: "??", ip: "", colo: "" };
let served = 0;
let totalMs = 0;
let lastErr = "";

async function loadBridgeUrl() {
  try {
    const resp = await fetch(chrome.runtime.getURL("bridge_config.json"), { cache: "no-store" });
    if (resp.ok) {
      const cfg = await resp.json();
      if (cfg && typeof cfg.url === "string" && cfg.url.startsWith("ws://")) {
        bridgeUrl = cfg.url;
      }
    }
  } catch {}
  return bridgeUrl;
}

function pushState(connected) {
  try {
    chrome.runtime.sendMessage({
      type: "bridge_state_update",
      state: {
        connected,
        workerId,
        country: geo.country,
        ip: geo.ip,
        colo: geo.colo,
        served,
        avgMs: served > 0 ? Math.round(totalMs / served) : 0,
        lastErr,
        updatedAt: Date.now()
      }
    }).catch(() => {});
  } catch {}
}

async function refreshGeo() {
  try {
    const response = await fetch("https://www.cloudflare.com/cdn-cgi/trace", { cache: "no-store" });
    const text = await response.text();
    const loc = (text.match(/^loc=(.+)$/m) || [])[1] || "??";
    const ip = (text.match(/^ip=(.+)$/m) || [])[1] || "";
    const colo = (text.match(/^colo=(.+)$/m) || [])[1] || "";
    const warp = (text.match(/^warp=(.+)$/m) || [])[1] || "off";
    geo = { country: loc.trim().toUpperCase(), ip: ip.trim(), colo: colo.trim(), warp: warp.trim() };
  } catch {}
  sendHello();
  pushState(!!(bridgeWs && bridgeWs.readyState === WebSocket.OPEN));
}

function sendHello() {
  if (!bridgeWs || bridgeWs.readyState !== WebSocket.OPEN) return;
  try {
    bridgeWs.send(JSON.stringify({
      type: "hello",
      workerId,
      country: geo.country,
      ip: geo.ip,
      colo: geo.colo,
      warp: geo.warp || "off",
      served,
      avgMs: served > 0 ? Math.round(totalMs / served) : 0
    }));
  } catch {}
}

function uint8ToBase64(bytes) {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function runEdgeTtsInChrome(req) {
  return new Promise((resolve) => {
    const startedAt = Date.now();
    let settled = false;
    const chunks = [];
    let totalBytes = 0;
    let ws = null;
    const finish = (ok, errMsg) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      try { if (ws) ws.close(); } catch {}
      const elapsedMs = Date.now() - startedAt;
      if (ok && totalBytes > 400) {
        const merged = new Uint8Array(totalBytes);
        let offset = 0;
        for (const chunk of chunks) {
          merged.set(chunk, offset);
          offset += chunk.length;
        }
        served += 1;
        totalMs += elapsedMs;
        lastErr = "";
        pushState(true);
        resolve({
          type: "tts_res",
          id: req.id,
          ok: true,
          audioBase64: uint8ToBase64(merged),
          bytes: totalBytes,
          elapsedMs,
          country: geo.country
        });
      } else {
        lastErr = errMsg || ("No audio (" + totalBytes + " bytes)");
        pushState(true);
        resolve({
          type: "tts_res",
          id: req.id,
          ok: false,
          error: lastErr,
          elapsedMs,
          country: geo.country
        });
      }
    };

    const timer = setTimeout(
      () => finish(false, "Chrome Edge-TTS WebSocket timeout (" + Math.round(TTS_TIMEOUT_MS / 1000) + "s)"),
      TTS_TIMEOUT_MS
    );

    try {
      ws = new WebSocket(req.wsUrl);
      ws.binaryType = "arraybuffer";
      ws.onopen = () => {
        ws.send(req.speechConfig);
        ws.send(req.ssml);
      };
      ws.onmessage = (event) => {
        if (typeof event.data === "string") {
          if (event.data.includes("Path:turn.end")) finish(true);
        } else if (event.data instanceof ArrayBuffer) {
          const view = new Uint8Array(event.data);
          if (view.length > 2) {
            const headerLen = (view[0] << 8) | view[1];
            if (view.length >= 2 + headerLen) {
              const headerStr = new TextDecoder().decode(view.subarray(2, 2 + headerLen));
              if (headerStr.includes("Path:audio")) {
                const audioSlice = view.subarray(2 + headerLen);
                if (audioSlice.length > 0) {
                  chunks.push(audioSlice);
                  totalBytes += audioSlice.length;
                }
              }
            }
          }
        }
      };
      ws.onerror = () => finish(false, "Chrome Edge-TTS WebSocket error (check VPN connection)");
      ws.onclose = (event) => {
        // Audio without turn.end has lost the end of its sentence.
        finish(false, "Chrome WS closed early (code " + event.code + ", bytes: " + totalBytes + ")");
      };
    } catch (err) {
      finish(false, err && err.message ? err.message : String(err));
    }
  });
}

async function connectBridge() {
  if (bridgeWs && (bridgeWs.readyState === WebSocket.OPEN || bridgeWs.readyState === WebSocket.CONNECTING)) return;
  try {
    const url = await loadBridgeUrl();
    const ws = new WebSocket(url);
    bridgeWs = ws;
    ws.onopen = () => {
      sendHello();
      refreshGeo();
      pushState(true);
    };
    ws.onmessage = async (event) => {
      try {
        const msg = JSON.parse(String(event.data || "{}"));
        if (msg.type === "ping") {
          ws.send(JSON.stringify({ type: "pong", workerId, country: geo.country, ip: geo.ip, served }));
        } else if (msg.type === "refresh_geo") {
          await refreshGeo();
        } else if (msg.type === "tts_req") {
          const res = await runEdgeTtsInChrome(msg);
          if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(res));
        }
      } catch {}
    };
    ws.onclose = () => {
      if (bridgeWs === ws) bridgeWs = null;
      pushState(false);
      setTimeout(connectBridge, 1500);
    };
    ws.onerror = () => {
      try { ws.close(); } catch {}
    };
  } catch {
    setTimeout(connectBridge, 2000);
  }
}

connectBridge();
setInterval(refreshGeo, 20000);
setInterval(connectBridge, 3000);
