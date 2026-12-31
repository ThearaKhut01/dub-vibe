function renderBridgeState(state) {
  const pill = document.getElementById("status");
  if (state && state.connected) {
    pill.textContent = "LIVE :20199";
    pill.className = "pill ok";
  } else {
    pill.textContent = "WAITING APP";
    pill.className = "pill off";
  }
  document.getElementById("country").textContent = (state && state.country) || "--";
  document.getElementById("ip").textContent = (state && state.ip) || "--";
  document.getElementById("served").textContent = String((state && state.served) || 0);
  document.getElementById("avg").textContent = ((state && state.avgMs) || 0) + " ms";
}

chrome.storage.local.get("bridgeState", (result) => renderBridgeState(result && result.bridgeState));
chrome.storage.onChanged.addListener((changes) => {
  if (changes.bridgeState) renderBridgeState(changes.bridgeState.newValue);
});
document.getElementById("wake").onclick = () => chrome.runtime.sendMessage({ type: "wake_bridge" });
