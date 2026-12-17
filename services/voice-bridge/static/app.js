(() => {
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/static/sw.js").catch(() => {});
  }

  const canvas = document.getElementById("orbCanvas");
  const ctx = canvas.getContext("2d");
  const connDot = document.getElementById("connDot");
  const statusLine = document.getElementById("statusLine");
  const captionLive = document.getElementById("captionLive");
  const metricsLine = document.getElementById("metricsLine");
  const deepPill = document.getElementById("deepPill");
  const voiceSelect = document.getElementById("voiceSelect");
  const strategyBtn = document.getElementById("strategyBtn");
  const micBtn = document.getElementById("micBtn");
  const modeBtn = document.getElementById("modeBtn");
  const drawerBtn = document.getElementById("drawerBtn");
  const drawerBadge = document.getElementById("drawerBadge");
  const drawer = document.getElementById("drawer");
  const drawerBody = document.getElementById("drawerBody");
  const drawerCloseBtn = document.getElementById("drawerCloseBtn");
  const drawerCloseArea = document.getElementById("drawerCloseArea");
  const textForm = document.getElementById("textForm");
  const textInput = document.getElementById("textInput");
  const confirmSheet = document.getElementById("confirmSheet");
  const confirmTitle = document.getElementById("confirmTitle");
  const confirmLabel = document.getElementById("confirmLabel");
  const confirmApprove = document.getElementById("confirmApprove");
  const confirmCancel = document.getElementById("confirmCancel");

  const attnBtn = document.getElementById("attnBtn");
  const roomTag = document.getElementById("roomTag");
  const ignoredChip = document.getElementById("ignoredChip");
  const startOverlay = document.getElementById("startOverlay");

  // Device profile from URL:
  // ?mode=kiosk|panel&room=kitchen&trust=shared|private&attention=guarded|open&autostart=1&voice=aia-blend
  const params = new URLSearchParams(location.search);
  const rawMode = (params.get("mode") || "").toLowerCase();
  const rawTrust = (params.get("trust") || params.get("tier") || "").toLowerCase();
  const profile = {
    room: (params.get("room") || "").trim().slice(0, 40),
    tier: rawTrust === "shared" ? "shared" : "private",
    kiosk: params.get("kiosk") === "1" || rawMode === "kiosk",
    panel: rawMode === "panel" || rawMode === "kiosk",
    autostart: params.get("autostart") === "1",
    voice: params.get("voice") || "",
  };
  profile.attention =
    params.get("attention") === "guarded" ||
    (profile.tier === "shared" && params.get("attention") !== "open")
      ? "guarded"
      : "open";

  document.body.classList.toggle("kiosk", profile.kiosk);
  document.body.classList.toggle("panel", profile.panel);
  document.body.classList.toggle("shared", profile.tier === "shared");
  if (profile.room) roomTag.textContent = "· " + profile.room;
  if (profile.voice) voiceSelect.value = profile.voice;

  function renderAttention() {
    attnBtn.textContent = profile.attention === "guarded" ? "Say “AIA”" : "Always On";
    attnBtn.classList.toggle("active", profile.attention === "guarded");
  }
  renderAttention();

  let ignoredTimer = null;
  function showIgnored(text) {
    ignoredChip.textContent = `Ignored: “${text}” · tap to send`;
    ignoredChip.dataset.text = text;
    ignoredChip.classList.add("show");
    clearTimeout(ignoredTimer);
    ignoredTimer = setTimeout(() => ignoredChip.classList.remove("show"), 12000);
  }

  let ws = null;
  let audioCtx = null;
  let outAnalyser = null;
  let micStream = null;
  let nextPlayTime = 0;
  let activeSources = [];
  let appState = "disconnected";
  let micEnabled = false;
  let vadMode = "handsfree"; // handsfree | ptt
  let turnMode = ""; // "" (auto) | "strategy"
  let pttHeld = false;
  let unreadDrawer = 0;
  let currentConfirmId = null;
  let micEnergy = 0;
  let assistantTranscriptBuf = "";

  function setStatus(s, detail) {
    appState = s;
    const labels = {
      disconnected: "Connecting to AIA…",
      idle: micEnabled ? (vadMode === "ptt" ? "Hold orb to speak" : "Listening quietly") : "Tap orb or Start Audio",
      listening: "Listening…",
      transcribing: "Transcribing…",
      thinking: detail || "Thinking…",
      speaking: detail || "AIA speaking · Tap orb to interrupt",
    };
    statusLine.textContent = labels[s] || s;
  }

  function addCard(meta, text, cls = "") {
    const div = document.createElement("div");
    div.className = `card ${cls}`;
    const m = document.createElement("div");
    m.className = "card-meta";
    m.textContent = meta;
    const b = document.createElement("div");
    b.textContent = text;
    div.appendChild(m);
    div.appendChild(b);
    drawerBody.prepend(div);
    if (!drawer.classList.contains("open")) {
      unreadDrawer += 1;
      drawerBadge.style.display = "inline-block";
      drawerBadge.textContent = String(unreadDrawer);
    }
  }

  function stopPlaybackImmediately() {
    for (const src of activeSources) {
      try { src.stop(0); } catch (_) {}
    }
    activeSources = [];
    if (audioCtx) {
      nextPlayTime = audioCtx.currentTime;
    }
  }

  function ensureAudioContext() {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
      outAnalyser = audioCtx.createAnalyser();
      outAnalyser.fftSize = 256;
      outAnalyser.connect(audioCtx.destination);
    }
    if (audioCtx.state === "suspended") {
      audioCtx.resume();
    }
  }

  function playPcm24k(arrayBuffer) {
    ensureAudioContext();
    const int16 = new Int16Array(arrayBuffer);
    if (!int16.length) return;
    const float32 = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) {
      float32[i] = int16[i] / 32768.0;
    }
    const audioBuf = audioCtx.createBuffer(1, float32.length, 24000);
    audioBuf.getChannelData(0).set(float32);
    const src = audioCtx.createBufferSource();
    src.buffer = audioBuf;
    src.connect(outAnalyser);
    const startAt = Math.max(audioCtx.currentTime + 0.012, nextPlayTime);
    src.start(startAt);
    nextPlayTime = startAt + audioBuf.duration;
    activeSources.push(src);
    src.onended = () => {
      activeSources = activeSources.filter((x) => x !== src);
    };
  }

  async function startMicrophone() {
    ensureAudioContext();
    if (navigator.wakeLock) {
      navigator.wakeLock.request("screen").catch(() => {});
    }
    if (!micStream) {
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      const source = audioCtx.createMediaStreamSource(micStream);
      const proc = audioCtx.createScriptProcessor(2048, 1, 1);
      const inRate = audioCtx.sampleRate;
      const outRate = 16000;
      proc.onaudioprocess = (e) => {
        if (!micEnabled || !ws || ws.readyState !== WebSocket.OPEN) return;
        if (vadMode === "ptt" && !pttHeld) return;
        const input = e.inputBuffer.getChannelData(0);
        let sum = 0;
        for (let i = 0; i < input.length; i++) sum += input[i] * input[i];
        micEnergy = Math.sqrt(sum / input.length);

        const ratio = inRate / outRate;
        const outLen = Math.floor(input.length / ratio);
        const pcm16 = new Int16Array(outLen);
        for (let i = 0; i < outLen; i++) {
          const idx = Math.floor(i * ratio);
          const s = Math.max(-1, Math.min(1, input[idx]));
          pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }
        ws.send(pcm16.buffer);
      };
      source.connect(proc);
      proc.connect(audioCtx.destination);
    }
    micEnabled = true;
    micBtn.textContent = "Mic Live";
    micBtn.classList.add("active");
    micBtn.classList.remove("muted");
    setStatus("idle");
  }

  function toggleMic() {
    if (!micStream) {
      startMicrophone().catch((err) => {
        statusLine.textContent = "Mic error: " + err.message;
      });
      return;
    }
    micEnabled = !micEnabled;
    if (micEnabled) {
      ensureAudioContext();
      micBtn.textContent = "Mic Live";
      micBtn.classList.add("active");
      micBtn.classList.remove("muted");
    } else {
      micBtn.textContent = "Muted";
      micBtn.classList.remove("active");
      micBtn.classList.add("muted");
    }
    setStatus("idle");
  }

  function connectWs() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const q = new URLSearchParams({ trust: profile.tier, tier: profile.tier, attention: profile.attention });
    if (profile.room) q.set("room", profile.room);
    ws = new WebSocket(`${proto}//${location.host}/ws/voice?${q.toString()}`);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      connDot.classList.add("live");
      setStatus("idle");
      ws.send(
        JSON.stringify({
          type: "config",
          voice: voiceSelect.value,
          vad_mode: vadMode,
          turn_mode: turnMode,
          room: profile.room,
          trust: profile.tier,
          tier: profile.tier,
          attention: profile.attention,
        })
      );
    };

    ws.onclose = () => {
      connDot.classList.remove("live");
      setStatus("disconnected");
      setTimeout(connectWs, 1500);
    };

    ws.onmessage = (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        playPcm24k(ev.data);
        return;
      }
      const msg = JSON.parse(ev.data);
      if (msg.type === "ready") {
        setStatus("idle");
      } else if (msg.type === "state") {
        setStatus(msg.state, msg.detail);
      } else if (msg.type === "audio_clear") {
        stopPlaybackImmediately();
      } else if (msg.type === "ignored") {
        showIgnored(msg.text);
      } else if (msg.type === "drawer_suppressed") {
        captionLive.textContent = "I have details on that; check your private device.";
      } else if (msg.type === "transcript_user") {
        assistantTranscriptBuf = "";
        ignoredChip.classList.remove("show");
        captionLive.textContent = msg.text;
        if (profile.tier !== "shared") addCard("You", msg.text, "user");
      } else if (msg.type === "transcript_assistant_delta") {
        assistantTranscriptBuf = (assistantTranscriptBuf + " " + msg.text).trim();
        captionLive.textContent = assistantTranscriptBuf;
      } else if (msg.type === "turn_metrics") {
        if (msg.assistant_text && profile.tier !== "shared") {
          addCard("AIA", msg.assistant_text);
        }
        const path = msg.fast_path ? "Fast path" : `${msg.mode || "LLM"} ${msg.llm_ttft_ms}ms`;
        metricsLine.textContent = `STT ${msg.stt_ms}ms · ${path} · First Audio ${msg.first_audio_ms}ms`;
      } else if (msg.type === "drawer") {
        addCard(msg.title || "Notes & References", msg.markdown);
      } else if (msg.type === "deep_status") {
        if (msg.status === "running") deepPill.classList.add("active");
        else deepPill.classList.remove("active");
      } else if (msg.type === "confirm_request") {
        currentConfirmId = msg.confirm_id;
        confirmTitle.textContent = String(msg.confirm_id || "").startsWith("sec_")
          ? "Physical Security Confirmation"
          : "Action Confirmation";
        confirmLabel.textContent = msg.label;
        confirmSheet.classList.add("open");
      } else if (msg.type === "confirm_result") {
        confirmSheet.classList.remove("open");
        currentConfirmId = null;
      }
    };
  }

  // Controls
  micBtn.addEventListener("click", toggleMic);
  attnBtn.addEventListener("click", () => {
    profile.attention = profile.attention === "guarded" ? "open" : "guarded";
    renderAttention();
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "config", attention: profile.attention }));
    }
  });
  strategyBtn.addEventListener("click", () => {
    turnMode = turnMode === "strategy" ? "" : "strategy";
    strategyBtn.textContent = turnMode === "strategy" ? "Strategy Mode" : "Auto Mode";
    strategyBtn.classList.toggle("strategy-active", turnMode === "strategy");
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "config", turn_mode: turnMode }));
    }
  });
  ignoredChip.addEventListener("click", () => {
    const txt = ignoredChip.dataset.text;
    ignoredChip.classList.remove("show");
    if (txt && ws && ws.readyState === WebSocket.OPEN) {
      stopPlaybackImmediately();
      ws.send(JSON.stringify({ type: "text_turn", text: txt }));
    }
  });
  if (profile.autostart) {
    startOverlay.classList.add("show");
    startOverlay.addEventListener("click", () => {
      startOverlay.classList.remove("show");
      ensureAudioContext();
      startMicrophone().catch((err) => {
        statusLine.textContent = "Mic error: " + err.message;
      });
    });
  }
  voiceSelect.addEventListener("change", () => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "config", voice: voiceSelect.value }));
    }
  });
  modeBtn.addEventListener("click", () => {
    vadMode = vadMode === "handsfree" ? "ptt" : "handsfree";
    modeBtn.textContent = vadMode === "handsfree" ? "Hands-Free" : "Hold Orb";
    modeBtn.classList.toggle("active", vadMode === "ptt");
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "config", vad_mode: vadMode }));
    }
    setStatus("idle");
  });

  canvas.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    ensureAudioContext();
    if (!micStream) {
      startMicrophone().catch(() => {});
      return;
    }
    if (activeSources.length > 0 || appState === "speaking") {
      stopPlaybackImmediately();
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "barge_in" }));
      }
      setStatus("idle");
      return;
    }
    if (vadMode === "ptt") {
      pttHeld = true;
      setStatus("listening");
    } else {
      toggleMic();
    }
  });

  window.addEventListener("pointerup", () => {
    if (vadMode === "ptt" && pttHeld) {
      pttHeld = false;
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "ptt_end" }));
      }
    }
  });

  drawerBtn.addEventListener("click", () => {
    drawer.classList.add("open");
    unreadDrawer = 0;
    drawerBadge.style.display = "none";
  });
  const closeDrawer = () => drawer.classList.remove("open");
  drawerCloseBtn.addEventListener("click", closeDrawer);
  drawerCloseArea.addEventListener("click", closeDrawer);

  textForm.addEventListener("submit", (e) => {
    e.preventDefault();
    ensureAudioContext();
    const txt = textInput.value.trim();
    if (!txt || !ws || ws.readyState !== WebSocket.OPEN) return;
    stopPlaybackImmediately();
    ws.send(JSON.stringify({ type: "text_turn", text: txt }));
    textInput.value = "";
    closeDrawer();
  });

  confirmApprove.addEventListener("click", () => {
    if (currentConfirmId && ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "confirm_security", confirm_id: currentConfirmId, decision: "approve" }));
    }
    confirmSheet.classList.remove("open");
  });
  confirmCancel.addEventListener("click", () => {
    if (currentConfirmId && ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "confirm_security", confirm_id: currentConfirmId, decision: "cancel" }));
    }
    confirmSheet.classList.remove("open");
  });

  // 60fps Luminous OLED Orb Renderer
  const freqBuf = new Uint8Array(128);
  let phase = 0;
  function renderOrb() {
    requestAnimationFrame(renderOrb);
    phase += 0.022;
    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;
    ctx.clearRect(0, 0, w, h);

    let outLevel = 0;
    if (outAnalyser && activeSources.length > 0) {
      outAnalyser.getByteFrequencyData(freqBuf);
      let s = 0;
      for (let i = 0; i < 48; i++) s += freqBuf[i];
      outLevel = s / (48 * 255);
    }
    const energy = activeSources.length > 0 ? outLevel * 1.45 : (micEnabled ? Math.min(1, micEnergy * 6.5) : 0);

    let rCol = turnMode === "strategy" ? [196, 181, 253] : [246, 213, 176];
    if (appState === "listening" || (micEnabled && energy > 0.08 && activeSources.length === 0)) {
      rCol = [125, 211, 252];
    } else if (appState === "thinking" || appState === "transcribing") {
      rCol = [196, 181, 253];
    }

    const baseR = 118 + Math.sin(phase) * 5 + energy * 52;
    const grad = ctx.createRadialGradient(cx, cy, baseR * 0.12, cx, cy, baseR * 1.95);
    grad.addColorStop(0, `rgba(255, 250, 244, ${0.88 + energy * 0.12})`);
    grad.addColorStop(0.38, `rgba(${rCol[0]}, ${rCol[1]}, ${rCol[2]}, ${0.52 + energy * 0.3})`);
    grad.addColorStop(0.75, `rgba(${rCol[0]}, ${rCol[1]}, ${rCol[2]}, 0.11)`);
    grad.addColorStop(1, "rgba(0, 0, 0, 0)");

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(cx, cy, baseR * 1.95, 0, Math.PI * 2);
    ctx.fill();

    for (let ring = 0; ring < 3; ring++) {
      ctx.beginPath();
      const rr = baseR * (0.78 + ring * 0.22);
      for (let a = 0; a <= Math.PI * 2 + 0.05; a += 0.08) {
        const wave = Math.sin(a * (3 + ring) + phase * (1.4 + ring * 0.4)) * (3 + energy * 24);
        const x = cx + Math.cos(a) * (rr + wave);
        const y = cy + Math.sin(a) * (rr + wave);
        if (a === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = `rgba(${rCol[0]}, ${rCol[1]}, ${rCol[2]}, ${0.34 - ring * 0.08})`;
      ctx.lineWidth = 2.0;
      ctx.stroke();
    }
  }

  connectWs();
  renderOrb();
})();
