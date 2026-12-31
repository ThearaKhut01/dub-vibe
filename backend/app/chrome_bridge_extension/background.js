// DubVibe — MV3 service worker: keeps the offscreen bridge worker alive and
// rewrites Edge-TTS handshake headers to match Microsoft Edge's own extension.
const RULE_ID = 1001;

async function installEdgeHeaderRule() {
  try {
    await chrome.declarativeNetRequest.updateDynamicRules({
      removeRuleIds: [RULE_ID],
      addRules: [
        {
          id: RULE_ID,
          priority: 1,
          action: {
            type: "modifyHeaders",
            requestHeaders: [
              { header: "Origin", operation: "set", value: "chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold" },
              {
                header: "User-Agent",
                operation: "set",
                value: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36 Edg/143.0.0.0"
              },
              { header: "Pragma", operation: "set", value: "no-cache" },
              { header: "Cache-Control", operation: "set", value: "no-cache" }
            ]
          },
          condition: {
            urlFilter: "||speech.platform.bing.com/consumer/speech/synthesize/readaloud/edge/v1",
            resourceTypes: ["websocket", "xmlhttprequest"]
          }
        }
      ]
    });
  } catch (err) {
    console.warn("[DubVibeBridge] DNR rule notice:", err);
  }
}

async function ensureOffscreen() {
  try {
    const has = chrome.offscreen && chrome.offscreen.hasDocument ? await chrome.offscreen.hasDocument() : false;
    if (!has && chrome.offscreen && chrome.offscreen.createDocument) {
      await chrome.offscreen.createDocument({
        url: "offscreen.html",
        reasons: ["WORKERS"],
        justification: "Keep persistent local WebSocket bridge to DubVibe Studio (127.0.0.1:20199) alive"
      });
    }
  } catch (err) {
    console.warn("[DubVibeBridge] offscreen notice:", err);
  }
}

async function boot() {
  await installEdgeHeaderRule();
  await ensureOffscreen();
  try {
    chrome.alarms.create("keepalive", { periodInMinutes: 0.5 });
  } catch {}
}

chrome.runtime.onInstalled.addListener(boot);
chrome.runtime.onStartup.addListener(boot);
chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === "keepalive") ensureOffscreen();
});
boot();

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg && msg.type === "bridge_state_update") {
    try {
      chrome.storage.local.set({ bridgeState: msg.state });
      const ok = !!msg.state?.connected;
      const badge = ok ? (msg.state?.country || "ON") : "OFF";
      chrome.action.setBadgeText({ text: String(badge).slice(0, 4) });
      chrome.action.setBadgeBackgroundColor({ color: ok ? "#10b981" : "#ef4444" });
    } catch {}
    sendResponse({ ok: true });
    return true;
  }
  if (msg && msg.type === "wake_bridge") {
    ensureOffscreen().then(() => sendResponse({ ok: true }));
    return true;
  }
});
