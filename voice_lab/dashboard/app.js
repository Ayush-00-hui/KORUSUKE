(() => {
  const CRITERIA = [
    ["hindi_naturalness", "Hindi naturalness"],
    ["english_naturalness", "English naturalness"],
    ["hinglish_code_switching", "Hinglish code-switching"],
    ["indian_pronunciation", "Indian pronunciation"],
    ["emotional_expressiveness", "Emotional expressiveness"],
    ["speaker_consistency", "Speaker consistency"],
    ["natural_pacing", "Natural pacing"],
    ["companion_personality", "Companion personality"],
    ["overall_suitability", "Overall suitability"],
  ];

  let health = null;
  let corpus = [];
  let catalog = null;
  let blindRevealed = false;
  let swapped = false;

  const $ = (id) => document.getElementById(id);

  // Tabs
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $("tab-" + btn.dataset.tab).classList.add("active");
    });
  });

  function audioUrl(rel) {
    return `/api/audio?path=${encodeURIComponent(rel)}`;
  }

  function setDisabled(ctrlId, inputId, noteId, disabled, noteText) {
    $(ctrlId).classList.toggle("disabled", disabled);
    $(inputId).disabled = disabled;
    $(noteId).textContent = noteText;
  }

  function syncEngineControls() {
    if (!health) return;
    const eng = $("engineSelect").value;
    const info = health[eng];

    const vSel = $("voiceSelect");
    vSel.innerHTML = info.voices.map((v) => `<option value="${v}">${v}</option>`).join("");
    const lSel = $("langSelect");
    lSel.innerHTML = info.languages.map((l) => `<option value="${l}">${l}</option>`).join("");

    if (eng === "kokoro") {
      $("langHint").textContent = "Kokoro-82M CPU uses preset voices only (no native emotion conditioning; Hinglish uses either 'hi' or 'en-us').";
      setDisabled("ctrlSpeed", "speedInput", "speedNote", false, "Supported (0.50× – 2.00×)");
      setDisabled("ctrlExag", "exagInput", "exagNote", true, "Unsupported by Kokoro ONNX");
      setDisabled("ctrlCfg", "cfgInput", "cfgNote", true, "Unsupported by Kokoro ONNX");
      setDisabled("ctrlSeed", "seedInput", "seedNote", true, "Deterministic ONNX graph (no seed)");
      $("precisionSelect").disabled = true;
      $("normHinglishToggle").disabled = true;
      $("autoRetryToggle").disabled = true;
    } else {
      $("langHint").textContent = "Chatterbox Multilingual stays WARM in VRAM after the first click (~3–4s repeat). Auto-normalizer converts Roman Hinglish → Devanagari while keeping RTX/Python/CUDA/app names intact.";
      setDisabled("ctrlSpeed", "speedInput", "speedNote", true, "Not natively exposed by Chatterbox");
      setDisabled("ctrlExag", "exagInput", "exagNote", false, "Native prosody intensity (0.25 – 1.50)");
      setDisabled("ctrlCfg", "cfgInput", "cfgNote", false, "Native guidance / pacing (0.00 – 1.00)");
      setDisabled("ctrlSeed", "seedInput", "seedNote", false, "Reproducible PyTorch seed");
      $("precisionSelect").disabled = false;
      $("normHinglishToggle").disabled = false;
      $("autoRetryToggle").disabled = false;
    }
  }

  $("engineSelect").addEventListener("change", syncEngineControls);
  $("speedInput").addEventListener("input", () => { $("speedVal").textContent = Number($("speedInput").value).toFixed(2) + "×"; });
  $("exagInput").addEventListener("input", () => { $("exagVal").textContent = Number($("exagInput").value).toFixed(2); });
  $("cfgInput").addEventListener("input", () => { $("cfgVal").textContent = Number($("cfgInput").value).toFixed(2); });
  $("corpusSelect").addEventListener("change", () => {
    const u = corpus.find((x) => x.id === $("corpusSelect").value);
    if (u) $("textInput").value = u.text;
  });

  $("btnGenerate").addEventListener("click", async () => {
    const errBox = $("genError");
    errBox.classList.add("hidden");
    const eng = $("engineSelect").value;
    const text = $("textInput").value.trim();
    if (!text) {
      errBox.textContent = "Please enter text before generating audio.";
      errBox.classList.remove("hidden");
      return;
    }
    $("btnGenerate").disabled = true;
    const isWarm = eng === "chatterbox" && health?.chatterbox?.worker_warm;
    $("genStatus").textContent = eng === "chatterbox"
      ? (isWarm ? "Generating on warm RTX 5070 (~3–4s)…" : "First load + CUDA warmup (~20–30s once; stays warm after)…")
      : "Generating on CPU…";
    try {
      const payload = {
        engine: eng,
        voice: $("voiceSelect").value,
        language: $("langSelect").value,
        text,
        speed: Number($("speedInput").value),
        exaggeration: Number($("exagInput").value),
        cfg_weight: Number($("cfgInput").value),
        seed: Number($("seedInput").value),
        precision: $("precisionSelect").value,
        normalize_hinglish: $("normHinglishToggle").checked,
        auto_retry: $("autoRetryToggle").checked,
      };
      const res = await fetch("/api/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

      $("synthEmpty").classList.add("hidden");
      $("synthResult").classList.remove("hidden");
      $("resEngine").textContent = data.engine;
      $("resDevice").textContent = data.device;
      const url = audioUrl(data.wav_relpath);
      $("synthAudio").src = url;
      $("synthDownload").href = url;
      $("synthDownload").download = data.wav_relpath.split("/").pop();

      const metrics = [
        ["Generation Latency", `${data.gen_ms} ms`],
        ["Cold Load", `${data.cold_load_ms} ms`],
        ["Audio Duration", `${data.audio_duration_s} s`],
        ["RTF", `${data.rtf}`],
        ["Sampled Peak RSS", `${data.sampled_peak_rss_mb} MB`],
        ["System GPU Peak", data.sys_gpu_peak_mb != null ? `${data.sys_gpu_peak_mb} MiB` : "N/A"],
        ["PyTorch CUDA Peak", data.cuda_peak_alloc_mb != null ? `${data.cuda_peak_alloc_mb} / ${data.cuda_peak_resv_mb} MB` : "0 MB (CPU)"],
        ["Streaming TTFA", data.ttfa_ms],
      ];
      $("metricsGrid").innerHTML = metrics.map(([k, v]) => `<div class="metric"><span>${k}</span><strong>${v}</strong></div>`).join("");
      const normInfo = data.hinglish_normalized ? ` · Normalized -> ${data.normalized_text}` : "";
      const retryInfo = data.retry_count > 0 ? ` · Retried ${data.retry_count}× (repetition/runaway guard)` : "";
      $("resControlNote").textContent = `Controls: ${data.native_emotion_control}${normInfo}${retryInfo}`;
      $("genStatus").textContent = data.worker_warm ? "Ready (worker WARM in VRAM)." : "Ready.";
      await loadHealth();
    } catch (e) {
      errBox.textContent = e.message;
      errBox.classList.remove("hidden");
      $("genStatus").textContent = "";
    } finally {
      $("btnGenerate").disabled = false;
    }
  });

  $("btnUnload").addEventListener("click", async () => {
    $("btnUnload").disabled = true;
    try {
      const res = await fetch("/api/unload", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      const d = await res.json();
      $("genStatus").textContent = res.ok ? "Chatterbox unloaded from GPU VRAM." : (d.error || "Unload failed.");
      await loadHealth();
    } finally {
      $("btnUnload").disabled = false;
    }
  });

  // Comparison / Blind A/B
  function currentGroupMap() {
    const g = $("cmpGroup").value;
    if (g === "paired") return catalog.paired_by_utterance;
    if (g === "ablation") return catalog.hinglish_ablations;
    return catalog.emotion_group_b;
  }

  function populateUtterances() {
    if (!catalog) return;
    const m = currentGroupMap();
    const keys = Object.keys(m);
    $("cmpUtterance").innerHTML = keys.map((k) => `<option value="${k}">${k}</option>`).join("");
    populateCandidates();
  }

  function currentItems() {
    const m = currentGroupMap();
    const u = $("cmpUtterance").value;
    const entry = m[u];
    return Array.isArray(entry) ? entry : (entry ? entry.items : []);
  }

  function renderSide(side, item) {
    if (!item) return;
    const isBlind = $("blindToggle").checked && !blindRevealed;
    $("title" + side).textContent = isBlind ? `Hidden Sample ${side}` : item.label;
    $("audio" + side).src = audioUrl(item.wav_relpath);
    $("dl" + side).href = audioUrl(item.wav_relpath);
    $("dl" + side).download = item.wav_relpath.split("/").pop();
    const warn = item.align_warnings ? ` · ⚠ ${item.align_warnings}` : "";
    $("meta" + side).textContent = isBlind
      ? `Duration: ${item.audio_duration_s} s (engine hidden in blind mode)`
      : `Gen: ${item.gen_ms} ms · Dur: ${item.audio_duration_s} s · RTF: ${item.rtf} · lang=${item.lang}${warn}`;
    $("lmSlot" + side).classList.add("hidden");
  }

  function populateCandidates() {
    const items = currentItems();
    const m = currentGroupMap();
    const u = $("cmpUtterance").value;
    const entry = m[u];
    const refText = Array.isArray(entry) ? (items[0]?.original_text || items[0]?.text || "") : (entry?.text || "");
    $("cmpText").textContent = refText || "—";

    const isBlind = $("blindToggle").checked && !blindRevealed;
    const opts = items.map((it, idx) => `<option value="${idx}">${isBlind ? `Sample #${idx + 1}` : it.label}</option>`).join("");
    $("selectA").innerHTML = opts;
    $("selectB").innerHTML = opts;
    if (items.length > 1) {
      $("selectA").value = swapped ? "1" : "0";
      $("selectB").value = swapped ? "0" : "1";
    }
    syncComparisonDisplay();
  }

  function syncComparisonDisplay() {
    const items = currentItems();
    const ia = items[Number($("selectA").value)];
    const ib = items[Number($("selectB").value)];
    renderSide("A", ia);
    renderSide("B", ib);

    const isBlind = $("blindToggle").checked;
    $("btnReveal").classList.toggle("hidden", !isBlind || blindRevealed);

    const warnBox = $("abWarning");
    if (ia && ib && (ia.original_text || ia.text) !== (ib.original_text || ib.text)) {
      warnBox.textContent = "Warning: selected samples have different base text.";
      warnBox.classList.remove("hidden");
    } else if (ia && ib && ia.text !== ib.text) {
      warnBox.textContent = "Note: same utterance meaning with different script/transliteration input (preserved explicitly).";
      warnBox.classList.remove("hidden");
    } else {
      warnBox.classList.add("hidden");
    }
  }

  async function levelMatch(side) {
    const items = currentItems();
    const item = items[Number($("select" + side).value)];
    if (!item) return;
    const slot = $("lmSlot" + side);
    slot.classList.remove("hidden");
    slot.textContent = "Creating -18 dBFS copy…";
    try {
      const res = await fetch("/api/level-match", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ wav_relpath: item.wav_relpath, target_dbfs: -18.0 }),
      });
      const d = await res.json();
      if (!res.ok) throw new Error(d.error || "Failed");
      const url = audioUrl(d.matched_relpath);
      slot.innerHTML = `<span class="badge proc">PROCESSED (-18 dBFS copy · gain ${d.gain_db} dB)</span>
        <audio controls preload="metadata" src="${url}"></audio>
        <a class="btn-secondary" href="${url}" download>Download Level-Matched Copy</a>`;
    } catch (e) {
      slot.textContent = "Error: " + e.message;
    }
  }

  $("cmpGroup").addEventListener("change", () => { blindRevealed = false; populateUtterances(); });
  $("cmpUtterance").addEventListener("change", () => { blindRevealed = false; populateCandidates(); });
  $("selectA").addEventListener("change", syncComparisonDisplay);
  $("selectB").addEventListener("change", syncComparisonDisplay);
  $("blindToggle").addEventListener("change", () => { blindRevealed = false; populateCandidates(); });
  $("btnReveal").addEventListener("click", () => { blindRevealed = true; populateCandidates(); });
  $("btnShuffle").addEventListener("click", () => {
    swapped = !swapped;
    const a = $("selectA").value;
    $("selectA").value = $("selectB").value;
    $("selectB").value = a;
    syncComparisonDisplay();
  });
  $("lmA").addEventListener("click", () => levelMatch("A"));
  $("lmB").addEventListener("click", () => levelMatch("B"));

  document.querySelectorAll(".btn-vote").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const items = currentItems();
      const ia = items[Number($("selectA").value)];
      const ib = items[Number($("selectB").value)];
      if (!ia || !ib) return;
      const res = await fetch("/api/ab-votes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          utterance_id: $("cmpUtterance").value,
          blind: $("blindToggle").checked,
          label_a: ia.label,
          label_b: ib.label,
          winner: btn.dataset.winner,
        }),
      });
      if (res.ok) {
        $("voteStatus").textContent = `Saved vote: ${btn.dataset.winner}`;
        await loadVotes();
      }
    });
  });

  // Scorecard
  $("scCriteriaGrid").innerHTML = CRITERIA.map(([key, label]) => `
    <label>${label}
      <select data-criterion="${key}">
        <option value="">— Blank —</option>
        <option value="1">1 — Poor</option>
        <option value="2">2 — Weak</option>
        <option value="3">3 — Acceptable</option>
        <option value="4">4 — Good</option>
        <option value="5">5 — Excellent</option>
      </select>
    </label>`).join("");

  $("btnClearScore").addEventListener("click", () => {
    document.querySelectorAll("[data-criterion]").forEach((el) => { el.value = ""; });
    $("scNotes").value = "";
    $("scStatus").textContent = "Cleared.";
  });

  $("btnSaveScore").addEventListener("click", async () => {
    $("scError").classList.add("hidden");
    const scores = {};
    document.querySelectorAll("[data-criterion]").forEach((el) => {
      scores[el.dataset.criterion] = el.value === "" ? null : Number(el.value);
    });
    const res = await fetch("/api/scorecard", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        candidate: $("scCandidate").value.trim(),
        preferred_speaker: $("scSpeaker").value.trim(),
        notes: $("scNotes").value.trim(),
        scores,
      }),
    });
    const d = await res.json();
    if (!res.ok) {
      $("scError").textContent = d.error || "Save failed.";
      $("scError").classList.remove("hidden");
      return;
    }
    $("scStatus").textContent = `Saved entry #${d.total_entries}.`;
    await loadScorecard();
  });

  async function loadHealth() {
    const res = await fetch("/api/health");
    health = await res.json();
    $("pillKokoro").textContent = `Kokoro CPU: ${health.kokoro.available ? "ready" : "missing"}`;
    $("pillKokoro").className = "pill " + (health.kokoro.available ? "ok" : "bad");
    $("pillChatterbox").textContent = `Chatterbox CUDA: ${health.chatterbox.available ? (health.chatterbox.worker_warm ? `WARM (${health.chatterbox.precision})` : "ready (cold)") : "missing"}`;
    $("pillChatterbox").className = "pill " + (health.chatterbox.available ? "ok" : "bad");
    $("pillHost").textContent = `RAM free ${health.host.ram_free_gb}/${health.host.ram_total_gb} GB · GPU ${health.host.sys_gpu_vram_used_mb ?? "?"} MiB`;
    if ($("voiceSelect").options.length === 0) syncEngineControls();
  }

  async function loadVotes() {
    const res = await fetch("/api/ab-votes");
    const d = await res.json();
    $("voteCount").textContent = d.votes.length;
    if (!d.votes.length) {
      $("votesList").textContent = "No listening votes recorded yet.";
      return;
    }
    $("votesList").innerHTML = d.votes.slice().reverse().map((v) =>
      `<div class="entry-card"><strong>${v.utterance_id}</strong> · Winner: <code>${v.winning_label}</code> (${v.blind ? "blind" : "open"}) · ${v.timestamp}</div>`
    ).join("");
  }

  async function loadScorecard() {
    const res = await fetch("/api/scorecard");
    const d = await res.json();
    if (!d.entries.length) {
      $("scHistory").textContent = "No human listening scores saved yet.";
      return;
    }
    $("scHistory").innerHTML = d.entries.slice().reverse().map((e) => {
      const filled = Object.entries(e.scores).filter(([, v]) => v !== null).map(([k, v]) => `${k}: <strong>${v}</strong>`).join(" · ") || "all blank";
      return `<div class="entry-card"><div><strong>${e.candidate}</strong> · ${e.saved_at}</div><div class="hint">${filled}</div><div>${e.notes || ""}</div></div>`;
    }).join("");
  }

  (async function init() {
    await loadHealth();
    const cRes = await fetch("/api/corpus");
    corpus = (await cRes.json()).utterances;
    $("corpusSelect").innerHTML = `<option value="">— Custom text —</option>` + corpus.map((u) => `<option value="${u.id}">${u.id} (${u.language} · ${u.category})</option>`).join("");
    const catRes = await fetch("/api/catalog");
    catalog = await catRes.json();
    populateUtterances();
    await loadVotes();
    await loadScorecard();
  })();
})();
