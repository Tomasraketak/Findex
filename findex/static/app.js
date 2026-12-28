/* ============================================================================
   Findex — Frontend logika (čistý vanilla JS, 100 % offline)
   ============================================================================ */

(() => {
  "use strict";

  const ORIGIN_SHORT = { camera: "z foťáku", screenshot: "screenshoty", chat: "z chatů", social: "ze sítí", other: "stažené a ostatní" };
  function savedExcludedOrigins() {
    try {
      const v = JSON.parse(localStorage.getItem("findex-exclude-origins") || "[]");
      return Array.isArray(v) ? v.filter((x) => typeof x === "string") : [];
    } catch (_) {
      return [];
    }
  }

  const state = {
    tab: "gallery",
    status: null,
    facets: { objects: [], persons: [], locations: [], countries: [], cameras: [], unknown_camera_count: 0, origins: [], years: [], folders: [] },
    search: {
      q: "",
      mode: "all",
      media_type: "all",
      date_from: "",
      date_to: "",
      time_from: "",
      time_to: "",
      location: "",
      cameras: [],
      exclude_origins: savedExcludedOrigins(),
      folder: "",
      objects: [],
      person_ids: [],
      custom_object_ids: [],
      source_ids: [],
      bbox: null,
      view: "files",
      similar: null, // { media_id, t, label } — „podobné záběry“ místo textového hledání
      vf: { duration: "", orientation: "", resolution: "", fps: "" },
      usable_only: false,
      sound: "",
      shot_type: "",
      event_id: null,
      collection_id: null,
      sort: "relevance",
      limit: 60,
      offset: 0,
      total: 0,
      items: [],
    },
    people: {
      items: [],
      suggestions: [],
      dismissedPairs: new Set(JSON.parse(localStorage.getItem("findex.dismissedPairs") || "[]")),
      mergeMode: false,
      mergeSelection: [],
      directMerge: {
        source: null,
        targetId: null,
        candidates: [],
      },
    },
    duplicates: {
      groups: [],
      summary: null,
    },
    lightboxIndex: -1,
    lightboxDetail: null,
    lightboxBw: false,
  };

  // --- Pomocné funkce ---

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function escHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg, kind = "ok") {
    const box = $("#toast-container");
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    if (kind === "err") {
      clientDiag.log("toast", String(msg));
      // U chyby nabídnout export diagnostiky (soubor zůstává v počítači)
      const b = document.createElement("button");
      b.type = "button";
      b.className = "toast-diag";
      b.textContent = "Export diagnostiky";
      b.onclick = () => exportDiagnostics();
      el.appendChild(b);
    }
    box.appendChild(el);
    setTimeout(() => el.remove(), kind === "err" ? 7000 : 3400);
  }

  /** Chyby v prohlížeči pro export diagnostiky (posledních 200). */
  const clientDiag = {
    items: [],
    requests: { ok: 0, failed: 0, network: 0, inFlight: 0, maxInFlight: 0 },
    log(kind, message, extra = {}) {
      this.items.push({ time: new Date().toISOString(), kind, message: String(message).slice(0, 1500), ...extra });
      if (this.items.length > 200) this.items.splice(0, this.items.length - 200);
    },
  };
  window.addEventListener("error", (e) => clientDiag.log("js-error", e.message, { source: `${e.filename}:${e.lineno}:${e.colno}`, stack: e.error && e.error.stack ? String(e.error.stack).slice(0, 2000) : "" }));
  window.addEventListener("unhandledrejection", (e) => clientDiag.log("promise", e.reason && e.reason.message ? e.reason.message : String(e.reason), { stack: e.reason && e.reason.stack ? String(e.reason.stack).slice(0, 2000) : "" }));

  async function exportDiagnostics() {
    try {
      const res = await fetch("/api/diagnostics/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          client: {
            user_agent: navigator.userAgent,
            url: location.href,
            tab: state.tab,
            screen: `${window.innerWidth}×${window.innerHeight}`,
            requests: clientDiag.requests,
            pending_queue: apiQueue.pending,
            errors: clientDiag.items,
          },
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      const cd = res.headers.get("Content-Disposition") || "";
      const m = cd.match(/filename="([^"]+)"/);
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = m ? m[1] : "findex-diagnostika.json";
      document.body.appendChild(a);
      a.click();
      setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1500);
      showToast("Diagnostika uložena do Stažených souborů — pošlete ji při hlášení chyby.");
    } catch (e) {
      // Server neběží — aspoň chyby z prohlížeče
      const blob = new Blob([JSON.stringify({ server_unreachable: String(e.message || e), client: clientDiag }, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "findex-diagnostika-prohlizec.json";
      a.click();
      showToast("Server neodpovídá — uložena jen diagnostika z prohlížeče.", "warn");
    }
  }

  async function apiJson(url, options = {}) {
    let res;
    clientDiag.requests.inFlight += 1;
    clientDiag.requests.maxInFlight = Math.max(clientDiag.requests.maxInFlight, clientDiag.requests.inFlight);
    const t0 = performance.now();
    try {
      res = await fetch(url, {
        headers: { "Content-Type": "application/json", ...(options.headers || {}) },
        ...options,
      });
    } catch (e) {
      if (e && e.name === "AbortError") throw e;
      // „Failed to fetch“ = spojení se serverem se nepovedlo (server spadl, restartuje se, nebo je přetížený)
      clientDiag.requests.network += 1;
      clientDiag.log("network", e.message, { url, method: options.method || "GET", ms: Math.round(performance.now() - t0) });
      const err = new Error("Findex neodpovídá (spojení se serverem selhalo). Zkuste to za chvíli znovu.");
      err.network = true;
      throw err;
    } finally {
      clientDiag.requests.inFlight -= 1;
    }
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errBody = await res.json();
        detail = errBody.detail || detail;
        if (typeof detail !== "string") detail = JSON.stringify(detail);
      } catch (_) {}
      clientDiag.requests.failed += 1;
      clientDiag.log("http", detail, { url, method: options.method || "GET", status: res.status, ms: Math.round(performance.now() - t0) });
      const err = new Error(detail);
      err.status = res.status;
      throw err;
    }
    clientDiag.requests.ok += 1;
    return res.json();
  }

  /**
   * Fronta pro rychlé klikání (Ano/Ne, slučování, „není obličej“): požadavky jdou na server postupně
   * a při výpadku spojení se samy zopakují. UI se mění hned, server dohání na pozadí.
   */
  const apiQueue = {
    chain: Promise.resolve(),
    pending: 0,
    listeners: new Set(),
    notify() {
      this.listeners.forEach((fn) => {
        try { fn(this.pending); } catch (_) {}
      });
    },
    push(url, options = {}, { retries = 3 } = {}) {
      this.pending += 1;
      this.notify();
      const run = async () => {
        let attempt = 0;
        for (;;) {
          try {
            return await apiJson(url, options);
          } catch (e) {
            const retryable = e.network || e.status === 503 || e.status === 502;
            if (!retryable || attempt >= retries) throw e;
            attempt += 1;
            await new Promise((r) => setTimeout(r, 600 * attempt));
          }
        }
      };
      const p = this.chain.then(run, run);
      this.chain = p.catch(() => {}).finally(() => {
        this.pending -= 1;
        this.notify();
      });
      return p;
    },
    idle() {
      return this.chain;
    },
  };

  async function copyText(text, label = "Cesta zkopírována do schránky") {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      showToast(label, "ok");
    } catch (e) {
      showToast("Nepodařilo se zkopírovat do schránky", "err");
    }
  }

  function icon(name) {
    return `<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`;
  }

  /** Zablokuje tlačítko po dobu dlouhé operace (zabrání dvojímu spuštění) a ukáže spinner. */
  async function withBusy(btn, fn) {
    if (!btn) return fn();
    if (btn.disabled) return;
    btn.disabled = true;
    btn.classList.add("is-busy");
    btn.setAttribute("aria-busy", "true");
    try {
      return await fn();
    } finally {
      btn.disabled = false;
      btn.classList.remove("is-busy");
      btn.removeAttribute("aria-busy");
    }
  }

  // Obrázky, které se nepodaří načíst, skrýt (místo inline onerror="…", který zakazuje Content-Security-Policy)
  document.addEventListener(
    "error",
    (ev) => {
      const el = ev.target;
      if (el instanceof HTMLImageElement && el.dataset.hideOnError) el.style.display = "none";
    },
    true
  );

  function thumbUrl(rel) {
    return rel ? `/thumbs/${encodeURI(rel)}` : "";
  }

  function faceUrl(rel) {
    return rel ? `/faces/${encodeURI(rel)}` : "";
  }

  // --- Navigace záložek ---

  function switchTab(tabName) {
    if (state.tab === "edit" && tabName !== "edit" && typeof stopEditPlayback === "function") {
      stopEditPlayback();
    }
    state.tab = tabName;
    $$(".nav-tab").forEach((btn) => btn.classList.toggle("active", btn.dataset.tab === tabName));
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${tabName}`));
    if (tabName === "gallery") {
      syncEditCards();
      loadActiveEditProject().catch(() => {});
    } else if (tabName === "people") {
      loadPeople();
    } else if (tabName === "duplicates") {
      loadDuplicates();
    } else if (tabName === "map") {
      openMapView();
    } else if (tabName === "edit") {
      loadEdit();
    } else if (tabName === "collections") {
      loadCollectionsView();
    } else if (tabName === "objects") {
      renderObjectsView();
      loadCustomObjects();
      if (co.current) refreshCoDetail(true);
    }
  }

  // --- Stav systému a HDD ---

  async function loadStatus() {
    try {
      const data = await apiJson("/api/status");
      state.status = data;
      const s = data.stats;
      $("#header-stats").title = `Findex ${data.version || ""} · verze ${data.build || "?"}`;
      const verEl = $("#settings-build");
      if (verEl) verEl.textContent = `Verze programu: ${data.build || "?"}`;
      $("#header-stats").textContent = `${s.photos.toLocaleString("cs-CZ")} fotek · ${s.videos.toLocaleString("cs-CZ")} videí · ${s.total_size_human}`;
      setNavCount("#nav-people-count", s.persons);
      const gpsShown = mapUi.showForeign ? s.with_gps : s.with_gps_own;
      if (gpsShown != null) setNavCount("#nav-map-count", gpsShown);
      setNavCount("#nav-dups-count", s.duplicate_groups);
      updateGalleryOnboarding();
      renderSidebarSources();

      const pill = $("#hdd-status-btn");
      const txt = $("#hdd-status-text");
      const srcs = data.sources || [];
      if (srcs.length > 1) {
        const on = srcs.filter((x) => x.connected).length;
        pill.classList.toggle("connected", on > 0);
        pill.classList.toggle("disconnected", on === 0);
        txt.textContent = `Zdroje: ${on} z ${srcs.length} připojeno`;
        pill.title = srcs.map((x) => `${x.connected ? "●" : "○"} ${x.alias}`).join("\n");
      } else if (data.archive.connected) {
        pill.classList.remove("disconnected");
        pill.classList.add("connected");
        const shortPath = (srcs[0] && srcs[0].alias) || data.archive.volume_label || data.archive.resolved_path || "HDD";
        txt.textContent = `HDD připojen (${shortPath})`;
        pill.title = data.archive.message;
      } else {
        pill.classList.remove("connected");
        pill.classList.add("disconnected");
        const c = data.config || {};
        const configured = Boolean(c.archive_root || c.archive_volume_label || c.archive_marker_file);
        txt.textContent = configured ? "HDD odpojen (offline)" : "Vybrat archiv…";
        pill.title = configured ? data.archive.message : "Klikněte a vyberte složku nebo disk s fotkami";
      }
    } catch (e) {
      showToast(`Chyba načtení stavu: ${e.message}`, "err");
    }
  }

  // --- Fasety postranního panelu ---

  /** Počet u záložky: od deseti tisíc zkráceně (150 tis.), ať se záložky vejdou vedle tlačítek. */
  function setNavCount(sel, n) {
    const el = $(sel);
    const v = Number(n) || 0;
    el.textContent = v >= 10000 ? `${Math.floor(v / 1000)} tis.` : String(v);
    el.title = v.toLocaleString("cs-CZ");
  }

  /** Zkrátí záložky, jen když by je zakryla tlačítka vpravo (šířka závisí na počtech, ne jen na okně). */
  function fitTopbar() {
    const bar = $(".topbar");
    delete bar.dataset.fit;
    if (window.innerWidth <= 1020) return; // záložky mají vlastní řádek
    const nav = $(".main-nav");
    const right = $(".topbar-right");
    for (let level = 1; level <= 3 && nav.lastElementChild.getBoundingClientRect().right + 12 > right.getBoundingClientRect().left; level++) {
      bar.dataset.fit = String(level);
    }
  }

  function watchTopbar() {
    let queued = false;
    const queue = () => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => { queued = false; fitTopbar(); });
    };
    window.addEventListener("resize", queue);
    // Počty, stav disku a otevřená záložka mění šířku; data-fit sám je na .topbar, takže pozorování nespouští
    const mo = new MutationObserver(queue);
    for (const el of [$(".topbar-left"), $(".topbar-right")]) {
      mo.observe(el, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ["class"] });
    }
    if (document.fonts) document.fonts.ready.then(queue);
    queue();
  }

  async function loadFacets() {
    try {
      const data = await apiJson("/api/facets");
      state.facets = data;
      // Osoby, které byly mezitím sloučeny nebo skryty, už nesmí tiše filtrovat výsledky.
      const known = new Set((data.persons || []).map((p) => p.id));
      const before = state.search.person_ids.length;
      state.search.person_ids = state.search.person_ids.filter((id) => known.has(id));
      renderFacets();
      if (before !== state.search.person_ids.length) runSearch(true);
    } catch (e) {
      console.error(e);
    }
  }

  function syncYearSelect() {
    const sel = $("#filter-year");
    if (!sel) return;
    const df = state.search.date_from || "";
    const dt = state.search.date_to || "";
    const m = /^(\d{4})-01-01$/.exec(df);
    if (m && dt === `${m[1]}-12-31`) {
      sel.value = m[1];
    } else {
      sel.value = "";
    }
  }

  function syncTimePresetChips() {
    const tf = state.search.time_from || "";
    const tt = state.search.time_to || "";
    $$("#time-preset-chips .time-chip").forEach((btn) => {
      const match = Boolean(tf && tt && btn.dataset.from === tf && btn.dataset.to === tt);
      btn.classList.toggle("active", match);
    });
  }

  function renderFacets() {
    // Roky (rychlý výběr)
    const yearSel = $("#filter-year");
    if (yearSel) {
      yearSel.innerHTML = '<option value="">Všechny roky</option>';
      for (const y of state.facets.years || []) {
        const opt = document.createElement("option");
        opt.value = y.year;
        opt.textContent = `${y.year} (${y.count.toLocaleString("cs-CZ")})`;
        yearSel.appendChild(opt);
      }
      syncYearSelect();
    }

    // Místo (Státy + Města)
    const locSel = $("#filter-location");
    const prevLoc = state.search.location;
    locSel.innerHTML = '<option value="">Všechna místa</option>';
    const countries = state.facets.countries || [];
    const locations = state.facets.locations || [];
    if (countries.length) {
      const grpC = document.createElement("optgroup");
      grpC.label = "Státy";
      for (const c of countries) {
        const opt = document.createElement("option");
        opt.value = c.country;
        opt.textContent = `${c.country} (${c.count.toLocaleString("cs-CZ")})`;
        grpC.appendChild(opt);
      }
      locSel.appendChild(grpC);
    }
    if (locations.length) {
      const grpL = document.createElement("optgroup");
      grpL.label = "Města";
      for (const loc of locations) {
        const opt = document.createElement("option");
        opt.value = loc.label;
        opt.textContent = `${loc.label} (${loc.count.toLocaleString("cs-CZ")})`;
        grpL.appendChild(opt);
      }
      locSel.appendChild(grpL);
    }
    locSel.value = prevLoc;

    renderSidebarCameras();
    renderSidebarOrigins();
    renderSidebarSources();

    // Složky
    const fldSel = $("#filter-folder");
    const prevFld = state.search.folder;
    fldSel.innerHTML = '<option value="">Všechny složky</option>';
    for (const fld of state.facets.folders || []) {
      const opt = document.createElement("option");
      opt.value = fld.folder;
      opt.textContent = `${fld.folder} (${fld.count})`;
      fldSel.appendChild(opt);
    }
    fldSel.value = prevFld;

    // Našeptávač jmen osob (pro přejmenování / sloučení podle jména)
    const namesDl = $("#person-names-list");
    if (namesDl) {
      const seen = new Set();
      namesDl.innerHTML = "";
      for (const p of state.facets.persons || []) {
        if (!p.is_named || !p.name || seen.has(p.name.toLowerCase())) continue;
        seen.add(p.name.toLowerCase());
        const opt = document.createElement("option");
        opt.value = p.name;
        namesDl.appendChild(opt);
      }
    }

    renderSidebarPersons();
    renderSidebarObjects();
  }

  function renderSidebarPersons() {
    const wrap = $("#sidebar-persons");
    const persons = state.facets.persons || [];
    if (!persons.length) {
      wrap.innerHTML = '<div class="muted-xs">Zatím žádné seskupené osoby</div>';
      return;
    }
    wrap.innerHTML = "";
    // Pojmenované a vybrané osoby vždy, z ostatních shluků jen největší (server je řadí podle počtu fotek)
    let others = 0;
    const visible = persons.filter((p) => p.is_named || state.search.person_ids.includes(p.id) || ++others <= 120);
    for (const p of visible) {
      const active = state.search.person_ids.includes(p.id);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `person-chip${active ? " active" : ""}`;
      btn.innerHTML = `
        ${p.cover_crop ? `<img src="${faceUrl(p.cover_crop)}" alt="" loading="lazy" />` : `<span class="person-avatar-fallback"></span>`}
        <span class="person-chip-name">${escHtml(p.name)}</span>
        <span class="chip-count">${p.media_count}</span>
      `;
      btn.addEventListener("click", () => {
        const idx = state.search.person_ids.indexOf(p.id);
        if (idx >= 0) state.search.person_ids.splice(idx, 1);
        else state.search.person_ids.push(p.id);
        renderSidebarPersons();
        runSearch(true);
      });
      wrap.appendChild(btn);
    }
    if (visible.length < persons.length) {
      const more = document.createElement("div");
      more.className = "muted-xs";
      more.textContent = `a dalších ${(persons.length - visible.length).toLocaleString("cs-CZ")} v záložce Lidé`;
      wrap.appendChild(more);
    }
  }

  function renderSidebarObjects() {
    const wrap = $("#sidebar-objects");
    const q = ($("#object-filter-search").value || "").trim().toLowerCase();
    const objs = (state.facets.objects || []).filter(
      (o) => !q || o.label_cs.toLowerCase().includes(q) || o.label_en.toLowerCase().includes(q)
    );
    if (!objs.length) {
      wrap.innerHTML = '<div class="muted-xs">Žádné odpovídající štítky</div>';
      return;
    }
    wrap.innerHTML = "";
    for (const o of objs) {
      const active = state.search.objects.includes(o.label_en);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `obj-chip${active ? " active" : ""}`;
      btn.title = `${o.label_cs} (${o.label_en})`;
      btn.innerHTML = `<span>${escHtml(o.label_cs)}</span><span class="chip-count">${o.count}</span>`;
      btn.addEventListener("click", () => {
        const idx = state.search.objects.indexOf(o.label_en);
        if (idx >= 0) state.search.objects.splice(idx, 1);
        else state.search.objects.push(o.label_en);
        renderSidebarObjects();
        runSearch(true);
      });
      wrap.appendChild(btn);
    }
  }

  function renderActiveFilterChips() {
    const wrap = $("#active-filter-chips");
    wrap.innerHTML = "";
    const addChip = (label, onRemove) => {
      const span = document.createElement("span");
      span.className = "active-chip";
      span.innerHTML = `<span>${escHtml(label)}</span><button type="button" title="Odebrat">✕</button>`;
      span.querySelector("button").addEventListener("click", onRemove);
      wrap.appendChild(span);
    };

    if (state.search.similar) {
      addChip(`Podobné: ${state.search.similar.label}`, () => {
        state.search.similar = null;
        runSearch(true);
      });
    }
    const vfLabels = {
      duration: { "0-10": "do 10 s", "10-60": "10 s – 1 min", "60-300": "1 – 5 min", "300-": "přes 5 min" },
      orientation: { landscape: "na šířku", portrait: "na výšku", square: "čtverec" },
      resolution: { 1280: "HD+", 1920: "Full HD+", 3840: "4K" },
      fps: { 50: "50+ fps", 100: "100+ fps" },
    };
    const vfSel = { duration: "#vf-duration", orientation: "#vf-orientation", resolution: "#vf-resolution", fps: "#vf-fps" };
    for (const key of Object.keys(vfSel)) {
      const val = state.search.vf[key];
      if (!val) continue;
      addChip(`Video: ${vfLabels[key][val] || val}`, () => {
        state.search.vf[key] = "";
        $(vfSel[key]).value = "";
        syncVideoFilterCount();
        runSearch(true);
      });
    }
    if (state.search.best_of_series) {
      addChip("Ze sérií jen nejlepší", () => {
        state.search.best_of_series = false;
        $("#qf-best-series").checked = false;
        syncQualityFilterCount();
        runSearch(true);
      });
    }
    if (state.search.usable_only) {
      addChip("Jen použitelné", () => {
        state.search.usable_only = false;
        $("#qf-usable").checked = false;
        syncQualityFilterCount();
        runSearch(true);
      });
    }
    if (state.search.shot_type) {
      addChip(`Typ: ${state.search.shot_type}`, () => {
        state.search.shot_type = "";
        $("#qf-shot-type").value = "";
        syncQualityFilterCount();
        runSearch(true);
      });
    }
    if (state.search.sound) {
      addChip(`Zvuk: ${state.search.sound}`, () => {
        state.search.sound = "";
        $("#qf-sound").value = "";
        syncQualityFilterCount();
        runSearch(true);
      });
    }
    if (state.search.event_id) {
      const evId = state.search.event_id;
      const ev = scope.events.find((x) => x.id === evId);
      addChip(`Akce: ${ev ? ev.name : "#" + evId}`, () => {
        state.search.event_id = null;
        $("#filter-event").value = "";
        runSearch(true);
      });
      const dismissChip = document.createElement("button");
      dismissChip.type = "button";
      dismissChip.className = "chip-action-danger";
      dismissChip.id = "btn-gallery-dismiss-event";
      dismissChip.title = "Odebrat status akce — fotky v archivu zůstanou";
      dismissChip.textContent = "Zrušit tuto akci";
      dismissChip.addEventListener("click", () => dismissEventById(evId, { confirmFirst: true, fromGallery: true }));
      wrap.appendChild(dismissChip);
    }
    if (state.search.collection_id) {
      const col = scope.collections.find((x) => x.id === state.search.collection_id);
      addChip(`Album: ${col ? col.name : "#" + state.search.collection_id}`, () => {
        state.search.collection_id = null;
        $("#filter-collection").value = "";
        runSearch(true);
      });
    }
    if (state.search.media_type !== "all") {
      addChip(state.search.media_type === "photo" ? "Jen fotky" : "Jen videa", () => {
        state.search.media_type = "all";
        $$("#media-type-seg .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.type === "all"));
        runSearch(true);
      });
    }
    if (state.search.date_from || state.search.date_to) {
      addChip(`Datum: ${state.search.date_from || "…"} – ${state.search.date_to || "…"}`, () => {
        state.search.date_from = "";
        state.search.date_to = "";
        $("#filter-date-from").value = "";
        $("#filter-date-to").value = "";
        syncYearSelect();
        runSearch(true);
      });
    }
    if (state.search.time_from || state.search.time_to) {
      addChip(`Čas: ${state.search.time_from || "…"} – ${state.search.time_to || "…"}`, () => {
        state.search.time_from = "";
        state.search.time_to = "";
        $("#filter-time-from").value = "";
        $("#filter-time-to").value = "";
        syncTimePresetChips();
        runSearch(true);
      });
    }
    if (state.search.location) {
      addChip(`Místo: ${state.search.location}`, () => {
        state.search.location = "";
        $("#filter-location").value = "";
        runSearch(true);
      });
    }
    for (const cam of state.search.cameras) {
      const camLabel = cam === "__unknown__" ? "Bez údaje o zařízení" : cam;
      addChip(`Zařízení: ${camLabel}`, () => {
        state.search.cameras = state.search.cameras.filter((x) => x !== cam);
        renderSidebarCameras();
        runSearch(true);
      });
    }
    if (state.search.exclude_origins.length) {
      const hidden = state.search.exclude_origins.map((id) => ORIGIN_SHORT[id] || id).join(", ");
      addChip(`Skryto: ${hidden}`, () => setExcludedOrigins([]));
    }
    for (const sid of state.search.source_ids) {
      addChip(`Zdroj: ${sourceAlias(sid) || sid}`, () => {
        state.search.source_ids = state.search.source_ids.filter((x) => x !== sid);
        renderSidebarSources();
        runSearch(true);
      });
    }
    if (state.search.bbox) {
      addChip("Oblast z mapy", () => {
        state.search.bbox = null;
        runSearch(true);
      });
    }
    if (state.search.folder) {
      addChip(`Složka: ${state.search.folder}`, () => {
        state.search.folder = "";
        $("#filter-folder").value = "";
        runSearch(true);
      });
    }
    for (const pid of state.search.person_ids) {
      const p = (state.facets.persons || []).find((x) => x.id === pid);
      addChip(`Osoba: ${p ? p.name : "#" + pid}`, () => {
        state.search.person_ids = state.search.person_ids.filter((id) => id !== pid);
        renderSidebarPersons();
        runSearch(true);
      });
    }
    for (const coid of state.search.custom_object_ids) {
      const o = co.objects.find((x) => x.id === coid);
      addChip(`Můj předmět: ${o ? o.name : "#" + coid}`, () => {
        state.search.custom_object_ids = state.search.custom_object_ids.filter((id) => id !== coid);
        renderSidebarCustomObjects();
        runSearch(true);
      });
    }
    for (const objEn of state.search.objects) {
      const o = (state.facets.objects || []).find((x) => x.label_en === objEn);
      addChip(`Předmět: ${o ? o.label_cs : objEn}`, () => {
        state.search.objects = state.search.objects.filter((x) => x !== objEn);
        renderSidebarObjects();
        runSearch(true);
      });
    }
  }

  // --- Vyhledávání & Galerie ---

  let searchSeq = 0;

  function filterParams() {
    const params = new URLSearchParams();
    if (state.search.q) params.set("q", state.search.q);
    // Hledání přirozenou větou: „Pepa u moře v létě 2023“ → osoba + místo + datum (jde vypnout „Hledat doslova“)
    if (state.search.q && state.search.smart !== false && state.search.mode === "all") params.set("smart", "1");
    if (state.search.best_of_series) params.set("best_of_series", "true");
    params.set("mode", state.search.mode);
    params.set("media_type", state.search.media_type);
    if (state.search.date_from) params.set("date_from", state.search.date_from);
    if (state.search.date_to) params.set("date_to", state.search.date_to);
    if (state.search.time_from) params.set("time_from", state.search.time_from);
    if (state.search.time_to) params.set("time_to", state.search.time_to);
    if (state.search.location) params.set("location", state.search.location);
    for (const cam of state.search.cameras) params.append("camera", cam);
    if (state.search.exclude_origins.length) params.set("exclude_origin", state.search.exclude_origins.join(","));
    if (state.search.folder) params.set("folder", state.search.folder);
    if (state.search.objects.length) params.set("objects", state.search.objects.join(","));
    if (state.search.person_ids.length) params.set("person_ids", state.search.person_ids.join(","));
    if (state.search.custom_object_ids.length) params.set("custom_object_ids", state.search.custom_object_ids.join(","));
    if (state.search.source_ids.length) params.set("source_ids", state.search.source_ids.join(","));
    appendVideoFilterParams(params);
    if (state.search.usable_only) params.set("usable_only", "true");
    if (state.search.sound) params.set("sound", state.search.sound);
    if (state.search.shot_type) params.set("shot_type", state.search.shot_type);
    if (state.search.event_id) params.set("event_id", String(state.search.event_id));
    if (state.search.collection_id) params.set("collection_id", String(state.search.collection_id));
    return params;
  }

  function appendVideoFilterParams(params) {
    const vf = state.search.vf;
    if (vf.duration) {
      const [a, b] = vf.duration.split("-");
      if (a) params.set("min_duration", a);
      if (b) params.set("max_duration", b);
    }
    if (vf.orientation) params.set("orientation", vf.orientation);
    if (vf.resolution) params.set("min_resolution", vf.resolution);
    if (vf.fps) params.set("min_fps", vf.fps);
  }


  let loadingMore = false;

  async function loadMoreGallery() {
    if (loadingMore || state.tab !== "gallery") return;
    if (state.search.items.length >= state.search.total) return;
    const wrap = $("#load-more-wrap");
    if (!wrap || wrap.classList.contains("hidden")) return;
    const btn = $("#btn-load-more");
    loadingMore = true;
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Načítám další…";
    }
    try {
      state.search.offset = state.search.items.length;
      await runSearch(false);
    } finally {
      loadingMore = false;
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Načíst další výsledky";
      }
      // Pokud je spodní okraj na velké obrazovce pořád v dohledu, načti plynule další stránku
      requestAnimationFrame(maybeAutoLoadMore);
    }
  }

  function maybeAutoLoadMore() {
    if (loadingMore || state.tab !== "gallery") return;
    if (state.search.items.length >= state.search.total) return;
    const wrap = $("#load-more-wrap");
    if (!wrap || wrap.classList.contains("hidden")) return;
    const rect = wrap.getBoundingClientRect();
    if (rect.top <= window.innerHeight + 700) {
      loadMoreGallery();
    }
  }

  function setupGalleryInfiniteScroll() {
    const wrap = $("#load-more-wrap");
    if (!wrap) return;
    if ("IntersectionObserver" in window) {
      const io = new IntersectionObserver(
        (entries) => {
          if (entries.some((e) => e.isIntersecting)) loadMoreGallery();
        },
        { rootMargin: "700px 0px" }
      );
      io.observe(wrap);
    }
    window.addEventListener("scroll", maybeAutoLoadMore, { passive: true });
    window.addEventListener("resize", maybeAutoLoadMore, { passive: true });
  }

  let searchAbort = null;

  async function runSearch(reset = true) {
    const seq = ++searchSeq;
    if (reset) {
      if (searchAbort) {
        try { searchAbort.abort(); } catch (_) {}
      }
      state.search.offset = 0;
      state.search.items = [];
      loadingMore = false;
    }
    const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
    if (reset) searchAbort = ctrl;
    renderActiveFilterChips();

    const params = filterParams();
    if (state.search.bbox) params.set("bbox", state.search.bbox.join(","));
    params.set("sort", state.search.sort);
    params.set("limit", String(state.search.limit));
    params.set("offset", String(state.search.offset));
    params.set("view", state.search.view);
    let url = `/api/search?${params.toString()}`;
    const sim = state.search.similar;
    if (sim) {
      const sp = new URLSearchParams();
      sp.set("media_id", String(sim.media_id));
      if (sim.t != null) sp.set("t", String(sim.t));
      sp.set("media_type", state.search.media_type);
      if (state.search.source_ids.length) sp.set("source_ids", state.search.source_ids.join(","));
      for (const cam of state.search.cameras) sp.append("camera", cam);
      if (state.search.exclude_origins.length) sp.set("exclude_origin", state.search.exclude_origins.join(","));
      appendVideoFilterParams(sp);
      sp.delete("min_duration");
      sp.delete("max_duration");
      sp.set("view", state.search.view);
      sp.set("limit", String(state.search.limit));
      sp.set("offset", String(state.search.offset));
      url = `/api/similar?${sp.toString()}`;
    }
    $$("#view-seg .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === state.search.view));

    let busyTimer = null;
    if (reset) {
      busyTimer = setTimeout(() => {
        if (seq === searchSeq) {
          const rc = $("#results-count");
          if (rc) rc.innerHTML = '<span class="muted-xs">Hledám…</span>';
        }
      }, 180);
    }

    try {
      const data = await apiJson(url, ctrl ? { signal: ctrl.signal } : {});
      // Rychlé klikání po filtrech: pozdě doražená odpověď staršího dotazu nesmí přepsat novější výsledky.
      if (seq !== searchSeq) return;
      state.search.total = data.total;
      if (reset) {
        state.search.items = data.items;
      } else {
        state.search.items = state.search.items.concat(data.items);
      }
      renderMediaGrid(reset);
      if (reset) renderUnderstood(data.understood);
      const shown = state.search.items.length;
      const aiFlag = state.search.q && data.visual_active ? '<span class="ai-flag">SigLIP 2 aktivní</span>' : "";
      const unit = data.view === "shots" ? "záběrů" : "položek";
      $("#results-count").innerHTML =
        `<strong>${data.total.toLocaleString("cs-CZ")}</strong> ${unit}` +
        (shown < data.total ? ` · zobrazeno ${shown.toLocaleString("cs-CZ")}` : "") +
        aiFlag;
      $("#load-more-wrap").classList.toggle("hidden", shown >= data.total);
      $("#gallery-empty").classList.toggle("hidden", data.total > 0 || Boolean(state.status && !state.status.stats.total_files));
      const expSel = $("#export-results-select");
      if (expSel) {
        expSel.disabled = data.total === 0;
        const firstOpt = expSel.options[0];
        if (firstOpt) {
          firstOpt.textContent = data.total > 0
            ? `Exportovat vše (${data.total.toLocaleString("cs-CZ")})…`
            : "Exportovat vše…";
        }
      }
      if (reset && shown < data.total) requestAnimationFrame(maybeAutoLoadMore);
      syncBulkPersonUi();
      syncAlbumUi();
    } catch (e) {
      if (e && e.name === "AbortError") return;
      if (seq === searchSeq) showToast(`Chyba vyhledávání: ${e.message}`, "err");
    } finally {
      if (busyTimer) clearTimeout(busyTimer);
      if (reset && searchAbort === ctrl) searchAbort = null;
    }
  }

  const UNDERSTOOD_ICONS = { person: "👤", place: "📍", date: "📅", time: "🕒", type: "🎞", format: "🖼" };

  function renderUnderstood(u) {
    const box = $("#understood-chips");
    if (!box) return;
    const literal = state.search.q && state.search.smart === false && state.search.mode === "all";
    if (!(u && u.chips && u.chips.length) && !literal) {
      box.classList.add("hidden");
      box.innerHTML = "";
      return;
    }
    if (literal) {
      box.innerHTML = `<span class="muted-xs">Hledám doslova.</span> <button type="button" class="btn-link" data-smart="on">Rozpoznat osoby, místa a data</button>`;
    } else {
      const chips = u.chips
        .map((c) => `<span class="understood-chip">${UNDERSTOOD_ICONS[c.kind] || "•"} ${escHtml(c.label)}</span>`)
        .join("");
      const rest = u.q ? ` <span class="muted-xs">+ obsah: „${escHtml(u.q)}“</span>` : "";
      box.innerHTML = `<span class="muted-xs">Rozumím:</span> ${chips}${rest} <button type="button" class="btn-link" data-smart="off" title="Brát dotaz jako obyčejný text">Hledat doslova</button>`;
    }
    box.classList.remove("hidden");
    box.querySelector("[data-smart]").onclick = (ev) => {
      state.search.smart = ev.currentTarget.dataset.smart === "on";
      runSearch(true);
    };
  }

  // --- Hromadné označení: osoba na těchto fotkách/videích není ---
  const bulkPerson = { active: false, personId: null, selected: new Set(), lastIdx: -1 };

  function personNameById(pid) {
    const p = ((state.facets && state.facets.persons) || []).find((x) => Number(x.id) === Number(pid));
    return p ? p.name : `Osoba #${pid}`;
  }

  function setBulkPersonMode(on) {
    const pids = state.search.person_ids || [];
    if (on && !pids.length) {
      showToast("Nejprve v postranním panelu vyberte osobu, kterou chcete z chybných fotek odebrat.");
      return;
    }
    if (on && album.selecting) setAlbumSelectMode(false);
    bulkPerson.active = Boolean(on);
    bulkPerson.selected.clear();
    bulkPerson.lastIdx = -1;
    if (bulkPerson.active) {
      if (!pids.includes(bulkPerson.personId)) bulkPerson.personId = pids[0];
    } else {
      bulkPerson.personId = null;
    }
    syncBulkPersonUi();
  }

  function syncBulkPersonUi() {
    const pids = state.search.person_ids || [];
    const btn = $("#btn-bulk-remove-person");
    const bar = $("#bulk-person-bar");
    const grid = $("#media-grid");
    if (!btn || !bar || !grid) return;

    if (!pids.length) {
      bulkPerson.active = false;
      bulkPerson.personId = null;
      bulkPerson.selected.clear();
      bulkPerson.lastIdx = -1;
    } else if (bulkPerson.active && !pids.includes(bulkPerson.personId)) {
      bulkPerson.personId = pids[0];
      bulkPerson.selected.clear();
      bulkPerson.lastIdx = -1;
    }

    const canUse = pids.length > 0 && state.search.total > 0;
    btn.classList.toggle("hidden", !canUse && !bulkPerson.active);
    btn.classList.toggle("active", bulkPerson.active);
    const labelSpan = btn.querySelector("span");
    const targetPid = bulkPerson.personId || pids[0] || null;
    const targetName = targetPid ? personNameById(targetPid) : "";
    if (labelSpan) {
      labelSpan.textContent = bulkPerson.active
        ? "Ukončit výběr"
        : (pids.length === 1 ? `Není tu „${targetName}“…` : "Osoba tu není…");
    }

    bar.classList.toggle("hidden", !bulkPerson.active);
    grid.classList.toggle("bulk-select-mode", bulkPerson.active);

    if (bulkPerson.active && targetPid) {
      const sel = $("#bulk-person-target");
      if (sel) {
        if (pids.length > 1) {
          sel.classList.remove("hidden");
          sel.innerHTML = pids
            .map((id) => `<option value="${id}">${escHtml(personNameById(id))}</option>`)
            .join("");
          sel.value = String(targetPid);
        } else {
          sel.classList.add("hidden");
        }
      }
      const n = bulkPerson.selected.size;
      const titleEl = $("#bulk-person-title");
      if (titleEl) {
        titleEl.textContent = n > 0
          ? `Vybráno ${n.toLocaleString("cs-CZ")} položek bez osoby „${targetName}“`
          : `Kliknutím označte fotky a videa, kde „${targetName}“ není`;
      }
      const applyBtn = $("#bulk-person-apply");
      if (applyBtn) {
        applyBtn.disabled = n === 0;
        applyBtn.textContent = `Odebrat „${targetName}“ z vybraných (${n})`;
      }
      const clearBtn = $("#bulk-person-clear");
      if (clearBtn) clearBtn.disabled = n === 0;
    }

    for (const card of grid.children) {
      const mid = Number(card.dataset.mediaId || 0);
      card.classList.toggle("bulk-selected", bulkPerson.active && bulkPerson.selected.has(mid));
    }
  }

  function toggleBulkCard(idx, mediaId, shiftKey) {
    if (shiftKey && bulkPerson.lastIdx >= 0 && bulkPerson.lastIdx < state.search.items.length) {
      const from = Math.min(bulkPerson.lastIdx, idx);
      const to = Math.max(bulkPerson.lastIdx, idx);
      const adding = !bulkPerson.selected.has(mediaId);
      for (let k = from; k <= to; k++) {
        const it = state.search.items[k];
        if (!it) continue;
        if (adding) bulkPerson.selected.add(it.id);
        else bulkPerson.selected.delete(it.id);
      }
    } else if (bulkPerson.selected.has(mediaId)) {
      bulkPerson.selected.delete(mediaId);
    } else {
      bulkPerson.selected.add(mediaId);
    }
    bulkPerson.lastIdx = idx;
    syncBulkPersonUi();
  }

  async function applyBulkPersonRemove(btn) {
    const pid = bulkPerson.personId || (state.search.person_ids || [])[0];
    const mediaIds = [...bulkPerson.selected];
    if (!pid || !mediaIds.length) return;
    await withBusy(btn, async () => {
      try {
        const res = await apiJson(`/api/persons/${pid}/remove-media`, {
          method: "POST",
          body: JSON.stringify({ media_ids: mediaIds }),
        });
        bulkPerson.selected.clear();
        bulkPerson.lastIdx = -1;
        mapUi.key = null;
        showToast(
          `Osoba „${res.person_name || personNameById(pid)}“ odebrána z ${Number(res.affected_media || 0).toLocaleString("cs-CZ")} položek — příště se k nim znovu nepřiřadí.`,
          "ok"
        );
        await Promise.all([loadFacets(), loadStatus()]);
        await runSearch(true);
        if (state.search.total === 0) setBulkPersonMode(false);
      } catch (e) {
        showToast(`Odebrání osoby selhalo: ${e.message}`, "err");
      }
    });
  }

  // --- Alba: hvězdička na kartě, hromadný výběr a složka pro DaVinci Resolve ---
  const album = {
    targetId: Number(localStorage.getItem("findex.albumTarget") || 0) || null,
    members: new Set(),
    selecting: false,
    selected: new Set(),
    lastIdx: -1,
    folderPoll: null,
    folderAlbumId: null,
  };

  function albumById(id) {
    return (scope.collections || []).find((c) => c.id === Number(id)) || null;
  }

  function albumClipFromItem(item) {
    if (item.media_type === "video" && item.shot && !item.shot.whole) {
      return { media_id: item.id, in_sec: item.shot.in_sec, out_sec: item.shot.out_sec };
    }
    return { media_id: item.id };
  }

  function refreshAlbumTargetSelect() {
    const sel = $("#album-target-select");
    if (!sel) return;
    if (album.targetId && !albumById(album.targetId)) setAlbumTarget(null, true);
    sel.innerHTML = '<option value="">Album: žádné</option>' +
      scope.collections.map((c) => `<option value="${c.id}">★ ${escHtml(c.name)} (${c.item_count})</option>`).join("") +
      '<option value="__new">+ Nové album…</option>';
    sel.value = album.targetId ? String(album.targetId) : "";
    sel.classList.toggle("has-album", Boolean(album.targetId));
  }

  async function loadAlbumMembers() {
    album.members = new Set();
    if (album.targetId) {
      try {
        const r = await apiJson(`/api/collections/${album.targetId}/media-ids`);
        album.members = new Set(r.media_ids || []);
      } catch (_) {
        /* album mezitím smazané */
      }
    }
    syncAlbumCards();
  }

  async function setAlbumTarget(id, quiet) {
    album.targetId = id ? Number(id) : null;
    if (album.targetId) localStorage.setItem("findex.albumTarget", String(album.targetId));
    else localStorage.removeItem("findex.albumTarget");
    if (!quiet) {
      const sel = $("#album-target-select");
      if (sel) {
        sel.value = album.targetId ? String(album.targetId) : "";
        sel.classList.toggle("has-album", Boolean(album.targetId));
      }
      await loadAlbumMembers();
      syncAlbumUi();
    }
  }

  async function createAlbumInteractive(defName) {
    const name = prompt("Název nového alba (např. „Video Rakety 2024“):", defName || "");
    if (!name || !name.trim()) return null;
    const existing = scope.collections.find((c) => c.name.toLowerCase() === name.trim().toLowerCase());
    if (existing) return existing;
    const res = await apiJson("/api/collections", { method: "POST", body: JSON.stringify({ name: name.trim() }) });
    scope.collections = res.collections || scope.collections;
    return res.collection;
  }

  /** Cílové album; když žádné není, nabídne založení nového. */
  async function ensureAlbumTarget() {
    if (album.targetId && albumById(album.targetId)) return albumById(album.targetId);
    const col = await createAlbumInteractive("");
    if (!col) return null;
    await setAlbumTarget(col.id, true);
    await loadScopes();
    await loadAlbumMembers();
    syncAlbumUi();
    return albumById(col.id) || col;
  }

  async function addToAlbum(clips) {
    const col = await ensureAlbumTarget();
    if (!col || !clips.length) return null;
    await apiJson(`/api/collections/${col.id}/items`, { method: "POST", body: JSON.stringify({ items: clips }) });
    for (const c of clips) album.members.add(c.media_id);
    localStorage.setItem("findex.lastCollection", col.name);
    loadScopes().catch(() => {});
    syncAlbumCards();
    return col;
  }

  async function removeFromAlbum(mediaIds) {
    if (!album.targetId || !mediaIds.length) return 0;
    const r = await apiJson(`/api/collections/${album.targetId}/remove-media`, {
      method: "POST",
      body: JSON.stringify({ media_ids: mediaIds }),
    });
    for (const id of mediaIds) album.members.delete(id);
    loadScopes().catch(() => {});
    syncAlbumCards();
    return r.removed || 0;
  }

  async function toggleCardAlbum(item, btn) {
    try {
      if (album.targetId && album.members.has(item.id)) {
        await removeFromAlbum([item.id]);
        const col = albumById(album.targetId);
        showToast(`Odebráno z alba „${col ? col.name : ""}“`);
      } else {
        const col = await addToAlbum([albumClipFromItem(item)]);
        if (col) showToast(`Přidáno do alba „${col.name}“`);
      }
    } catch (e) {
      showToast(`Album: ${e.message}`, "err");
    }
    if (btn) btn.blur();
  }

  function syncAlbumCards() {
    const grid = $("#media-grid");
    if (!grid) return;
    const col = albumById(album.targetId);
    for (const card of grid.children) {
      const mid = Number(card.dataset.mediaId || 0);
      const inAlbum = Boolean(album.targetId) && album.members.has(mid);
      card.classList.toggle("in-album", inAlbum);
      card.classList.toggle("album-selected", album.selecting && album.selected.has(mid));
      const b = card.querySelector(".card-album");
      if (b) {
        const t = col
          ? (inAlbum ? `V albu „${col.name}“ — kliknutím odebrat` : `Přidat do alba „${col.name}“`)
          : "Přidat do alba (založí nové)";
        b.title = t;
        b.setAttribute("aria-label", t);
        b.setAttribute("aria-pressed", inAlbum ? "true" : "false");
      }
    }
  }

  function syncAlbumUi() {
    const btn = $("#btn-album-select");
    const bar = $("#album-bar");
    const grid = $("#media-grid");
    if (!btn || !bar || !grid) return;
    btn.classList.toggle("active", album.selecting);
    btn.querySelector("span").textContent = album.selecting ? "Ukončit výběr" : "Vybrat do alba";
    bar.classList.toggle("hidden", !album.selecting);
    grid.classList.toggle("album-select-mode", album.selecting);
    if (album.selecting) {
      const col = albumById(album.targetId);
      const n = album.selected.size;
      const nIn = [...album.selected].filter((id) => album.members.has(id)).length;
      const name = col ? `„${col.name}“` : "(nové album)";
      $("#album-bar-title").textContent = n
        ? `Vybráno ${n.toLocaleString("cs-CZ")} · album ${name}`
        : `Kliknutím vyberte fotky a videa do alba ${name}`;
      const apply = $("#album-apply");
      apply.disabled = n === 0;
      apply.textContent = `Přidat do alba (${n})`;
      const rem = $("#album-remove");
      rem.disabled = nIn === 0;
      rem.textContent = `Odebrat z alba (${nIn})`;
      $("#album-clear").disabled = n === 0;
      $("#album-add-all").textContent = `Přidat všech ${Number(state.search.total || 0).toLocaleString("cs-CZ")} vyfiltrovaných`;
      $("#album-add-all").disabled = !state.search.total;
    }
    syncAlbumCards();
  }

  function setAlbumSelectMode(on) {
    if (on && bulkPerson.active) setBulkPersonMode(false);
    album.selecting = Boolean(on);
    album.selected.clear();
    album.lastIdx = -1;
    syncAlbumUi();
  }

  function toggleAlbumCard(idx, mediaId, shiftKey) {
    if (shiftKey && album.lastIdx >= 0 && album.lastIdx < state.search.items.length) {
      const from = Math.min(album.lastIdx, idx);
      const to = Math.max(album.lastIdx, idx);
      const adding = !album.selected.has(mediaId);
      for (let k = from; k <= to; k++) {
        const it = state.search.items[k];
        if (!it) continue;
        if (adding) album.selected.add(it.id);
        else album.selected.delete(it.id);
      }
    } else if (album.selected.has(mediaId)) {
      album.selected.delete(mediaId);
    } else {
      album.selected.add(mediaId);
    }
    album.lastIdx = idx;
    syncAlbumUi();
  }

  async function applyAlbumSelection(btn) {
    const byId = new Map(state.search.items.map((it) => [it.id, it]));
    const clips = [...album.selected].map((id) => (byId.has(id) ? albumClipFromItem(byId.get(id)) : { media_id: id }));
    if (!clips.length) return;
    await withBusy(btn, async () => {
      try {
        const col = await addToAlbum(clips);
        if (!col) return;
        showToast(`Do alba „${col.name}“ přidáno ${plural(clips.length, "položka", "položky", "položek")}.`, "ok");
        album.selected.clear();
        album.lastIdx = -1;
        syncAlbumUi();
      } catch (e) {
        showToast(`Album: ${e.message}`, "err");
      }
    });
  }

  async function removeAlbumSelection(btn) {
    const ids = [...album.selected].filter((id) => album.members.has(id));
    if (!ids.length) return;
    await withBusy(btn, async () => {
      try {
        const n = await removeFromAlbum(ids);
        const col = albumById(album.targetId);
        showToast(`Z alba „${col ? col.name : ""}“ odebráno ${plural(ids.length, "položka", "položky", "položek")}${n > ids.length ? " (včetně úseků)" : ""}.`);
        album.selected.clear();
        syncAlbumUi();
        if (state.search.collection_id && state.search.collection_id === album.targetId) runSearch(true);
      } catch (e) {
        showToast(`Album: ${e.message}`, "err");
      }
    });
  }

  async function addAllFilteredToAlbum(btn) {
    const total = Number(state.search.total || 0);
    if (!total) return;
    const col0 = await ensureAlbumTarget();
    if (!col0) return;
    if (total > 200 && !confirm(`Přidat do alba „${col0.name}“ všech ${total.toLocaleString("cs-CZ")} vyfiltrovaných fotek a videí?`)) return;
    await withBusy(btn, async () => {
      try {
        const params = filterParams();
        if (state.search.bbox) params.set("bbox", state.search.bbox.join(","));
        params.set("sort", state.search.sort);
        params.set("view", state.search.view);
        const sim = state.search.similar;
        if (sim) {
          params.set("similar_media_id", String(sim.media_id));
          if (sim.t != null) params.set("similar_t", String(sim.t));
        }
        params.set("fmt", "ids");
        const { ids } = await apiJson(`/api/search/export?${params.toString()}`);
        const byId = new Map(state.search.items.map((it) => [it.id, it]));
        const clips = (ids || []).map((id) => (byId.has(id) ? albumClipFromItem(byId.get(id)) : { media_id: id }));
        for (let i = 0; i < clips.length; i += 2000) await addToAlbum(clips.slice(i, i + 2000));
        showToast(`Do alba „${col0.name}“ přidáno ${plural(clips.length, "položka", "položky", "položek")}.`, "ok");
        syncAlbumUi();
      } catch (e) {
        showToast(`Album: ${e.message}`, "err");
      }
    });
  }

  // --- Složka z alba (odkazy / kopie) pro Media Pool v DaVinci Resolve ---

  function openAlbumFolderModal(col) {
    album.folderAlbumId = col.id;
    $("#album-folder-title").textContent = `Složka z alba „${col.name}“`;
    $("#album-folder-info").textContent =
      `${plural(col.item_count, "položka", "položky", "položek")} · vznikne skutečná složka v počítači, kterou si naimportujete do DaVinci Resolve.`;
    $("#album-folder-name").textContent = col.name.replace(/[<>:"/\\|?*\x00-\x1f]/g, "_").replace(/[. ]+$/, "") || "Album";
    $("#album-folder-root").value = localStorage.getItem("findex.albumFolderRoot") || "";
    const mode = localStorage.getItem("findex.albumFolderMode") || "link";
    $$('input[name="album-folder-mode"]').forEach((r) => (r.checked = r.value === mode));
    $("#album-folder-bytype").checked = localStorage.getItem("findex.albumFolderByType") !== "0";
    $("#album-folder-progress").classList.add("hidden");
    $("#album-folder-open").classList.add("hidden");
    $("#album-folder-modal").classList.remove("hidden");
    pollAlbumFolder(true);
  }

  function closeAlbumFolderModal() {
    $("#album-folder-modal").classList.add("hidden");
    clearTimeout(album.folderPoll);
  }

  function albumFolderSummary(st) {
    const parts = [];
    if (st.linked) parts.push(`${st.linked} odkazů`);
    if (st.hardlinked) parts.push(`${st.hardlinked} pevných odkazů`);
    if (st.copied) parts.push(`${st.copied} kopií`);
    if (st.kept) parts.push(`${st.kept} beze změny`);
    if (st.removed) parts.push(`${st.removed} odebráno`);
    if (st.missing) parts.push(`${st.missing} chybí (odpojený disk?)`);
    return parts.join(" · ") || "nic ke zpracování";
  }

  async function pollAlbumFolder(initial) {
    clearTimeout(album.folderPoll);
    if ($("#album-folder-modal").classList.contains("hidden")) return;
    let st;
    try {
      st = await apiJson("/api/export/files/status");
    } catch (_) {
      return;
    }
    const box = $("#album-folder-progress");
    const submit = $("#album-folder-submit");
    const stopBtn = $("#album-folder-stop");
    const mine = st.album != null;
    if (st.running) {
      box.classList.remove("hidden");
      box.classList.remove("err");
      const pct = st.total ? Math.round((st.done / st.total) * 100) : 0;
      box.innerHTML = mine
        ? `<div class="af-bar"><span style="width:${pct}%"></span></div>${st.done}/${st.total} · ${escHtml(albumFolderSummary(st))}<br><span class="muted-xs">${escHtml(st.current || "")}</span>`
        : "Právě běží jiný export souborů — počkejte, až doběhne.";
      submit.disabled = true;
      stopBtn.classList.toggle("hidden", !mine);
      album.folderPoll = setTimeout(() => pollAlbumFolder(false), 700);
      return;
    }
    submit.disabled = false;
    stopBtn.classList.add("hidden");
    if (initial || !mine) return;
    box.classList.remove("hidden");
    if (st.stage === "done") {
      let html = `<strong>Hotovo:</strong> ${escHtml(albumFolderSummary(st))}<br><span class="muted-xs">${escHtml(st.out_path || st.dest || "")}</span>`;
      if (st.mode === "link" && st.symlink_ok === false && st.copied) {
        html += `<p class="muted-xs af-warn">Windows nepovolil symbolické odkazy, a tak se soubory, které nejsou na stejném disku jako cíl, zkopírovaly.
          Odkazy zapnete v <strong>Nastavení → Systém → Pro vývojáře → Režim pro vývojáře</strong> (pak stačí kliknout znovu).</p>`;
      }
      if ((st.errors || []).length) html += `<p class="muted-xs af-warn">${escHtml(st.errors.slice(0, 3).join(" · "))}</p>`;
      box.innerHTML = html;
      $("#album-folder-open").classList.remove("hidden");
      submit.textContent = "Aktualizovat složku";
      showToast(`Složka alba je připravená (${albumFolderSummary(st)}).`, "ok");
    } else if (st.stage === "error") {
      box.classList.add("err");
      box.textContent = `Nepovedlo se: ${st.error || ""}`;
    } else if (st.stage === "stopped") {
      box.textContent = `Zastaveno · ${albumFolderSummary(st)}`;
    }
  }

  async function startAlbumFolder() {
    const id = album.folderAlbumId;
    if (!id) return;
    const root = $("#album-folder-root").value.trim();
    const modeEl = $$('input[name="album-folder-mode"]').find((r) => r.checked);
    const mode = modeEl ? modeEl.value : "link";
    const byType = $("#album-folder-bytype").checked;
    localStorage.setItem("findex.albumFolderRoot", root);
    localStorage.setItem("findex.albumFolderMode", mode);
    localStorage.setItem("findex.albumFolderByType", byType ? "1" : "0");
    const box = $("#album-folder-progress");
    try {
      await apiJson(`/api/collections/${id}/folder`, {
        method: "POST",
        body: JSON.stringify({ dest_root: root, mode, layout: byType ? "by_type" : "flat", prune: $("#album-folder-prune").checked }),
      });
      $("#album-folder-open").classList.add("hidden");
      pollAlbumFolder(false);
    } catch (e) {
      box.classList.remove("hidden");
      box.classList.add("err");
      box.textContent = e.message;
    }
  }

  function bindAlbumEvents() {
    const sel = $("#album-target-select");
    if (sel) {
      sel.addEventListener("change", async (e) => {
        const v = e.target.value;
        if (v === "__new") {
          try {
            const col = await createAlbumInteractive("");
            await loadScopes();
            await setAlbumTarget(col ? col.id : album.targetId);
          } catch (err) {
            showToast(`Album: ${err.message}`, "err");
            refreshAlbumTargetSelect();
          }
          return;
        }
        await setAlbumTarget(v ? Number(v) : null);
      });
    }
    $("#btn-album-select").addEventListener("click", () => setAlbumSelectMode(!album.selecting));
    $("#album-select-all").addEventListener("click", () => {
      for (const it of state.search.items) album.selected.add(it.id);
      album.lastIdx = state.search.items.length - 1;
      syncAlbumUi();
    });
    $("#album-clear").addEventListener("click", () => {
      album.selected.clear();
      album.lastIdx = -1;
      syncAlbumUi();
    });
    $("#album-apply").addEventListener("click", (e) => applyAlbumSelection(e.currentTarget));
    $("#album-remove").addEventListener("click", (e) => removeAlbumSelection(e.currentTarget));
    $("#album-add-all").addEventListener("click", (e) => addAllFilteredToAlbum(e.currentTarget));
    $("#album-done").addEventListener("click", () => setAlbumSelectMode(false));

    $("#album-folder-close").addEventListener("click", closeAlbumFolderModal);
    $("#album-folder-cancel").addEventListener("click", closeAlbumFolderModal);
    $("#album-folder-modal").addEventListener("click", (e) => {
      if (e.target.id === "album-folder-modal") closeAlbumFolderModal();
    });
    $("#album-folder-modal").addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeAlbumFolderModal();
    });
    $("#album-folder-form").addEventListener("submit", (e) => {
      e.preventDefault();
      startAlbumFolder();
    });
    $("#album-folder-stop").addEventListener("click", () => apiJson("/api/export/files/stop", { method: "POST" }).catch(() => {}));
    $("#album-folder-open").addEventListener("click", () =>
      apiJson("/api/export/files/open", { method: "POST" }).catch((e) => showToast(e.message, "err")));
    $("#album-folder-pick").addEventListener("click", async (e) => {
      await withBusy(e.currentTarget, async () => {
        try {
          const picked = await apiJson("/api/config/pick-folder", {
            method: "POST",
            body: JSON.stringify({ initial_dir: $("#album-folder-root").value.trim() }),
          });
          if (picked.selected) $("#album-folder-root").value = picked.path || picked.root || "";
        } catch (err) {
          showToast(`Výběr složky: ${err.message} — cestu můžete vložit ručně.`, "err");
        }
      });
    });
  }

  // --- Kopie vyfiltrovaných souborů do složky / ZIP (originály se jen čtou) ---
  let fileExportTimer = null;

  async function copySearchResults(mode) {
    if (!state.search.total) {
      showToast("Žádné vyfiltrované položky ke zkopírování.");
      return;
    }
    let dest = "";
    try {
      const picked = await apiJson("/api/config/pick-folder", { method: "POST", body: JSON.stringify({ initial_dir: "" }) });
      if (!picked.selected) return;
      dest = picked.path || picked.root || "";
    } catch (_) {
      dest = prompt(mode === "zip" ? "Do které složky uložit ZIP?" : "Do které složky zkopírovat soubory?", "") || "";
      if (!dest) return;
    }
    const keepFolders = confirm("Zachovat složky jako v archivu?\n\nOK = ano (zdroj/rok/akce/…)\nZrušit = všechny soubory do jedné složky");
    const params = filterParams();
    if (state.search.bbox) params.set("bbox", state.search.bbox.join(","));
    params.set("sort", state.search.sort);
    params.set("view", state.search.view);
    const sim = state.search.similar;
    if (sim) {
      params.set("similar_media_id", String(sim.media_id));
      if (sim.t != null) params.set("similar_t", String(sim.t));
    }
    params.set("fmt", "ids");
    try {
      const { ids } = await apiJson(`/api/search/export?${params.toString()}`);
      const st = await apiJson("/api/export/files", {
        method: "POST",
        body: JSON.stringify({ media_ids: ids, dest_dir: dest, mode, layout: keepFolders ? "folders" : "flat" }),
      });
      showToast(`Kopíruji ${st.total.toLocaleString("cs-CZ")} souborů (${st.bytes_total_human})…`);
      pollFileExport();
    } catch (e) {
      showToast(`Export souborů: ${e.message}`, "err");
    }
  }

  async function pollFileExport() {
    clearTimeout(fileExportTimer);
    let st;
    try {
      st = await apiJson("/api/export/files/status");
    } catch (_) {
      return;
    }
    const cnt = $("#results-count");
    if (st.running) {
      if (cnt && !cnt.querySelector(".export-progress")) cnt.insertAdjacentHTML("beforeend", ' <span class="export-progress muted-xs"></span>');
      const el = cnt && cnt.querySelector(".export-progress");
      if (el) el.textContent = `· kopíruji ${st.done}/${st.total} (${st.bytes_done_human} / ${st.bytes_total_human})`;
      fileExportTimer = setTimeout(pollFileExport, 1000);
      return;
    }
    const el = cnt && cnt.querySelector(".export-progress");
    if (el) el.remove();
    if (st.stage === "done") {
      const miss = st.missing ? ` · ${st.missing} chybí (odpojený disk?)` : "";
      showToast(`Hotovo: zkopírováno ${st.copied} souborů${miss}. Otevírám cíl…`);
      apiJson("/api/export/files/open", { method: "POST" }).catch(() => {});
    } else if (st.stage === "error") {
      showToast(`Export souborů selhal: ${st.error || ""}`, "err");
    } else if (st.stage === "stopped") {
      showToast("Export souborů zastaven.");
    }
  }

  function exportSearchResults(fmt) {
    if (!fmt) return;
    if (fmt === "copy-folder" || fmt === "copy-zip") {
      copySearchResults(fmt === "copy-zip" ? "zip" : "folder");
      return;
    }
    if (!state.search.total) {
      showToast("Žádné vyfiltrované položky k exportu.");
      return;
    }
    const params = filterParams();
    if (state.search.bbox) params.set("bbox", state.search.bbox.join(","));
    params.set("sort", state.search.sort);
    params.set("view", state.search.view);
    const sim = state.search.similar;
    if (sim) {
      params.set("similar_media_id", String(sim.media_id));
      if (sim.t != null) params.set("similar_t", String(sim.t));
    }
    params.set("fmt", fmt);
    const total = state.search.total;
    showToast(`Exportuji ${total.toLocaleString("cs-CZ")} položek (${fmt.toUpperCase()})…`, "ok");
    window.location.href = `/api/search/export?${params.toString()}`;
  }

  function renderMediaGrid(reset) {
    const grid = $("#media-grid");
    if (reset) grid.innerHTML = "";
    const startIdx = reset ? 0 : grid.children.length;
    const editIdx = buildEditClipIndex(edit.project);

    for (let i = startIdx; i < state.search.items.length; i++) {
      const item = state.search.items[i];
      const card = document.createElement("article");
      card.className = "media-card";
      card.dataset.idx = String(i);
      card.dataset.mediaId = String(item.id);
      if (bulkPerson.active && bulkPerson.selected.has(item.id)) {
        card.classList.add("bulk-selected");
      }
      if (album.targetId && album.members.has(item.id)) card.classList.add("in-album");
      if (album.selecting && album.selected.has(item.id)) card.classList.add("album-selected");

      const isVideo = item.media_type === "video";
      const seg = item.matched_segment;
      const extraSegs = (item.matched_segments || []).length - 1;
      const dateShort = item.taken_at ? item.taken_at.slice(0, 10) : "";

      let topLeftBadge = "";
      if (isVideo) {
        topLeftBadge = `<span class="badge-tl">${icon("film")}${escHtml(item.duration_str || "Video")}</span>`;
      }

      let bottomLeftBadge = "";
      if (item.shot) {
        const len = Math.max(0, item.shot.out_sec - item.shot.in_sec);
        bottomLeftBadge = item.shot.whole
          ? `<span class="badge-bl">${icon("film")}Celé video</span>`
          : `<span class="badge-bl shot"${item.shot.highlight ? ` title="Nejlepší moment: ${escHtml(item.shot.highlight)}"` : ""}>${icon(item.shot.highlight ? "bolt" : "play")}${escHtml(fmtTc(item.shot.in_sec))} · ${len.toFixed(1).replace(".", ",")} s</span>`;
      } else if (isVideo && seg) {
        const extra = extraSegs > 0 ? ` (+${extraSegs})` : "";
        bottomLeftBadge = `<span class="badge-bl">${icon("play")}${escHtml(seg.time_range)}${extra}</span>`;
      }

      let topRightBadge = "";
      if (item.score !== null && item.score !== undefined && (state.search.q || state.search.similar)) {
        const pct = Math.min(99, Math.max(1, Math.round(item.score * 100)));
        topRightBadge = `<span class="badge-tr">${pct}%</span>`;
      }

      const tagsHtml = [
        ...(item.persons || []).slice(0, 3).map((p) => `<span class="mini-tag person">${escHtml(p.name)}</span>`),
        ...(item.objects || []).slice(0, 3).map((o) => `<span class="mini-tag">${escHtml(o)}</span>`),
      ].join("");

      card.innerHTML = `
        <div class="card-thumb-wrap">
          ${
            item.thumb_rel_path
              ? `<img src="${thumbUrl(item.thumb_rel_path)}" alt="${escHtml(item.filename)}" loading="lazy" />`
              : `<div class="thumb-placeholder">${icon(isVideo ? "film" : "gallery")}</div>`
          }
          ${topLeftBadge}
          ${topRightBadge}
          ${bottomLeftBadge}
          ${qualityBadge(item)}
          <button type="button" class="card-add" title="Přidat do střihu${isVideo ? " (jen tenhle záběr)" : ""}" aria-label="Přidat do střihu">${icon("plus")}</button>
          <button type="button" class="card-album" title="Přidat do alba" aria-label="Přidat do alba">${icon("star")}</button>
          <button type="button" class="card-peek" title="Otevřít náhled fotky" aria-label="Otevřít náhled">${icon("search")}</button>
          <div class="card-bulk-badge"><span>✕ Není tu</span></div>
          <div class="card-album-badge"><span>✓ Do alba</span></div>
        </div>
        <div class="card-body">
          <div class="card-title" title="${escHtml(item.rel_path)}">${escHtml(item.filename)}</div>
          <div class="card-sub">
            <span>${escHtml(dateShort || "Bez data")}</span>
            <span title="${escHtml((item.source_alias ? item.source_alias + " / " : "") + item.folder)}">${escHtml(item.location || item.folder || item.source_alias || "")}</span>
          </div>
          ${tagsHtml ? `<div class="card-tags">${tagsHtml}</div>` : ""}
        </div>
      `;
      syncEditCard(card, item, editIdx);
      card.querySelector(".card-add").addEventListener("click", (e) => {
        e.stopPropagation();
        addToEdit([editClipPayloadFromItem(item)], e.currentTarget, {
          skipExisting: true,
          mediaTypes: [item.media_type],
          label: item.filename,
        });
      });
      card.querySelector(".card-album").addEventListener("click", (e) => {
        e.stopPropagation();
        toggleCardAlbum(item, e.currentTarget);
      });
      card.querySelector(".card-peek").addEventListener("click", (e) => {
        e.stopPropagation();
        openLightboxByIndex(i);
      });
      if (isVideo) attachHoverPreview(card, item);
      card.tabIndex = 0;
      card.setAttribute("aria-label", `${item.filename}${dateShort ? ", " + dateShort : ""}`);
      card.addEventListener("click", (e) => {
        if (bulkPerson.active) {
          toggleBulkCard(i, item.id, e.shiftKey);
        } else if (album.selecting) {
          toggleAlbumCard(i, item.id, e.shiftKey);
        } else {
          openLightboxByIndex(i);
        }
      });
      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          if (bulkPerson.active) toggleBulkCard(i, item.id, e.shiftKey);
          else if (album.selecting) toggleAlbumCard(i, item.id, e.shiftKey);
          else openLightboxByIndex(i);
        }
      });
      grid.appendChild(card);
    }
  }

  // --- Lightbox Detail ---

  async function openLightboxByIndex(idx) {
    if (idx < 0 || idx >= state.search.items.length) return;
    state.lightboxIndex = idx;
    const item = state.search.items[idx];
    const matchedStart = item.shot ? item.shot.in_sec : item.matched_segment ? item.matched_segment.start_sec : 0;
    const matchedSegments = item.matched_segments || [];
    const c = clipFromItem(item);
    lbClip.preset = item.media_type === "video" && !(item.shot && item.shot.whole) && (item.shot || item.matched_segment)
      ? { media_id: item.id, in_sec: c.in_sec, out_sec: c.out_sec }
      : null;
    await openLightboxByMediaId(item.id, matchedStart, matchedSegments, true);
  }

  let lightboxSeq = 0;

  async function openLightboxByMediaId(mediaId, seekSec = 0, matchedSegments = [], showNav = false) {
    const seq = ++lightboxSeq;
    try {
      const detail = await apiJson(`/api/media/${mediaId}`);
      if (seq !== lightboxSeq) return;
      if (!showNav) state.lightboxIndex = -1;
      state.lightboxDetail = detail;
      renderLightbox(detail, seekSec, matchedSegments, showNav);
      setupLightboxClip(detail);
      $("#lightbox-modal").classList.remove("hidden");
    } catch (e) {
      if (seq === lightboxSeq) showToast(`Nelze načíst detail: ${e.message}`, "err");
    }
  }

  const lbFaceFocus = { personId: null, boxIdx: 0, targetBox: null };

  function clearLightboxPersonFocus() {
    lbFaceFocus.personId = null;
    lbFaceFocus.boxIdx = 0;
    lbFaceFocus.targetBox = null;
    const vp = $("#lb-viewport");
    if (vp) {
      vp.style.transform = "";
      vp.classList.remove("zoomed");
    }
    const resetBtn = $("#lb-zoom-reset");
    if (resetBtn) resetBtn.classList.add("hidden");
    $$("#lb-persons .lb-person-chip").forEach((c) => c.classList.remove("active"));
    drawAnnotations();
  }

  function focusLightboxPerson(personId, personName) {
    const d = mark.detail || state.lightboxDetail;
    const vp = $("#lb-viewport");
    if (!d || !vp) return;
    if (mark.active) setMarkMode(false);
    const pid = Number(personId);
    const matches = (d.face_boxes || []).filter(
      (f) => Number(f.person_id) === pid && Array.isArray(f.bbox) && f.bbox.length === 4
    );
    if (!matches.length) {
      showToast(`Poloha obličeje osoby „${personName}“ není na tomto snímku uložená.`);
      return;
    }

    // Opakované kliknutí na stejnou osobu: u víc výskytů přepne na další, jinak zruší přiblížení
    if (lbFaceFocus.personId === pid) {
      if (matches.length > 1 && lbFaceFocus.boxIdx + 1 < matches.length) {
        lbFaceFocus.boxIdx += 1;
      } else {
        clearLightboxPersonFocus();
        return;
      }
    } else {
      lbFaceFocus.personId = pid;
      lbFaceFocus.boxIdx = 0;
    }

    // U videa seřadit výskyty podle kvality detekce a skočit přímo na danou sekundu
    const ordered = d.media_type === "video"
      ? [...matches].sort((a, b) => Number(b.det_score || 0) - Number(a.det_score || 0))
      : matches;
    const targetBox = ordered[lbFaceFocus.boxIdx] || ordered[0];
    lbFaceFocus.targetBox = targetBox;

    if (d.media_type === "video" && targetBox.timestamp_sec != null) {
      const video = $("#lb-video-player");
      if (video) {
        const ts = Number(targetBox.timestamp_sec);
        const seekNow = () => {
          try {
            video.pause();
            video.currentTime = ts;
          } catch (_) {}
        };
        if (video.readyState >= 1) seekNow();
        else video.addEventListener("loadedmetadata", seekNow, { once: true });
      }
    }

    layoutOverlay();
    const r = mediaContentRect();
    if (r && r.w > 0 && r.h > 0) {
      const [x1, y1, x2, y2] = targetBox.bbox;
      const faceW = Math.max(12, (x2 - x1) * r.w);
      const faceH = Math.max(12, (y2 - y1) * r.h);
      const vpW = vp.clientWidth || r.w;
      const vpH = vp.clientHeight || r.h;
      const rawScale = Math.min((vpW * 0.36) / faceW, (vpH * 0.36) / faceH);
      const scale = Math.max(1.25, Math.min(5.0, rawScale));
      const fx = r.x + ((x1 + x2) / 2) * r.w;
      const fy = r.y + ((y1 + y2) / 2) * r.h;
      let tx = vpW / 2 - fx * scale;
      let ty = vpH / 2 - fy * scale;
      // Jemně omezit, aby se při malém zoomu neodjelo mimo snímek
      const scaledW = r.w * scale;
      const scaledH = r.h * scale;
      if (scaledW > vpW) {
        const minTx = vpW - (r.x + r.w) * scale;
        const maxTx = -r.x * scale;
        tx = Math.min(maxTx, Math.max(minTx, tx));
      }
      if (scaledH > vpH) {
        const minTy = vpH - (r.y + r.h) * scale;
        const maxTy = -r.y * scale;
        ty = Math.min(maxTy, Math.max(minTy, ty));
      }
      vp.style.transform = `translate(${tx.toFixed(1)}px, ${ty.toFixed(1)}px) scale(${scale.toFixed(3)})`;
      vp.classList.add("zoomed");
    }

    const resetBtn = $("#lb-zoom-reset");
    if (resetBtn) {
      const extra = ordered.length > 1 ? ` (${lbFaceFocus.boxIdx + 1}/${ordered.length})` : "";
      resetBtn.textContent = `✕ Zrušit přiblížení · ${personName}${extra}`;
      resetBtn.classList.remove("hidden");
    }
    $$("#lb-persons .lb-person-chip").forEach((c) =>
      c.classList.toggle("active", Number(c.dataset.personId) === pid)
    );
    drawAnnotations();
  }

  async function removePersonFromLightboxMedia(personId, personName, mediaId, btn) {
    await withBusy(btn, async () => {
      try {
        await apiJson(`/api/persons/${personId}/remove-media`, {
          method: "POST",
          body: JSON.stringify({ media_ids: [mediaId] }),
        });
        if (lbFaceFocus.personId === Number(personId)) clearLightboxPersonFocus();
        mapUi.key = null;
        showToast(`Osoba „${personName}“ odebrána z této fotky — příště se k ní znovu nepřiřadí.`, "ok");
        const fresh = await apiJson(`/api/media/${mediaId}`);
        if (state.lightboxDetail && state.lightboxDetail.id === mediaId) {
          state.lightboxDetail = fresh;
          mark.detail = fresh;
          renderLightboxPersons(fresh);
          const hasFaces = Array.isArray(fresh.face_boxes) && fresh.face_boxes.length > 0;
          const faceBtn = $("#lb-faces-btn");
          if (faceBtn) faceBtn.classList.toggle("hidden", !hasFaces);
          layoutOverlay();
        }
        await Promise.all([loadFacets(), loadStatus()]);
        runSearch(true);
      } catch (e) {
        showToast(`Odebrání osoby selhalo: ${e.message}`, "err");
      }
    });
  }

  function renderLightboxPersons(d) {
    const personsSec = $("#lb-persons-section");
    const personsEl = $("#lb-persons");
    if (d.persons && d.persons.length) {
      personsSec.classList.remove("hidden");
      personsEl.innerHTML = "";
      for (const p of d.persons) {
        const chip = document.createElement("div");
        chip.className = "lb-person-chip";
        if (p.person_id) chip.dataset.personId = String(p.person_id);
        if (lbFaceFocus.personId !== null && Number(p.person_id) === lbFaceFocus.personId) {
          chip.classList.add("active");
        }
        chip.innerHTML = `
          <button type="button" class="lb-person-main" title="Kliknutím přiblížíte a zvýrazníte osobu „${escHtml(p.name)}“ na fotce">
            ${p.crop_rel_path ? `<img src="${faceUrl(p.crop_rel_path)}" alt="" />` : ""}
            <span>${escHtml(p.name)}</span>
          </button>
          ${p.person_id ? `
            <button type="button" class="lb-person-act filter" title="Zobrazit všechny fotky osoby „${escHtml(p.name)}“" aria-label="Filtrovat podle osoby">${icon("filter")}</button>
            <button type="button" class="lb-person-act remove" title="Osoba „${escHtml(p.name)}“ na této fotce není (odebrat)" aria-label="Odebrat osobu z této fotky">✕</button>
          ` : ""}
        `;
        if (p.person_id) {
          chip.querySelector(".lb-person-main").onclick = () => focusLightboxPerson(p.person_id, p.name);
          chip.querySelector(".lb-person-act.filter").onclick = () => {
            closeLightbox();
            filterByPerson(p.person_id);
          };
          chip.querySelector(".lb-person-act.remove").onclick = (ev) => {
            removePersonFromLightboxMedia(p.person_id, p.name, d.id, ev.currentTarget);
          };
        }
        personsEl.appendChild(chip);
      }
    } else {
      personsSec.classList.add("hidden");
    }
  }

  function renderLightbox(d, seekSec = 0, matchedSegments = [], showNav = false) {
    lbFaceFocus.personId = null;
    lbFaceFocus.boxIdx = 0;
    $("#lb-prev").classList.toggle("hidden", !showNav || state.lightboxIndex <= 0);
    $("#lb-next").classList.toggle("hidden", !showNav || state.lightboxIndex >= state.search.items.length - 1);

    const stage = $("#lb-stage");
    stage.innerHTML = "";
    const vp = document.createElement("div");
    vp.className = "lb-viewport";
    vp.id = "lb-viewport";
    vp.addEventListener("click", (e) => {
      if (lbFaceFocus.personId !== null && !mark.active && !e.target.closest(".ann-box")) {
        clearLightboxPersonFocus();
      }
    });
    stage.appendChild(vp);

    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "lb-zoom-reset hidden";
    resetBtn.id = "lb-zoom-reset";
    resetBtn.title = "Vrátit na celý obrázek (Esc)";
    resetBtn.onclick = clearLightboxPersonFocus;
    stage.appendChild(resetBtn);

    if (d.media_type === "video") {
      if (d.hdd_connected) {
        const video = document.createElement("video");
        video.id = "lb-video-player";
        video.controls = true;
        video.preload = "metadata";
        video.src = `/api/media/${d.id}/original`;
        if (d.thumb_rel_path) video.poster = thumbUrl(d.thumb_rel_path);
        if (seekSec > 0) {
          video.addEventListener("loadedmetadata", () => {
            video.currentTime = seekSec;
          }, { once: true });
        }
        vp.appendChild(video);
      } else {
        const img = document.createElement("img");
        img.id = "lb-preview-img";
        img.src = thumbUrl(d.thumb_rel_path);
        img.alt = d.filename;
        vp.appendChild(img);
        const note = document.createElement("div");
        note.className = "lb-offline-note";
        note.textContent = "Offline WebP náhled — pro přehrání videa připojte externí HDD";
        stage.appendChild(note);
      }
    } else {
      const img = document.createElement("img");
      img.id = "lb-preview-img";
      img.alt = d.filename;
      img.src = d.hdd_connected ? `/api/media/${d.id}/original` : thumbUrl(d.thumb_rel_path);
      img.onerror = () => {
        img.onerror = null;
        if (d.thumb_rel_path) img.src = thumbUrl(d.thumb_rel_path);
      };
      vp.appendChild(img);
      if (!d.hdd_connected) {
        const note = document.createElement("div");
        note.className = "lb-offline-note";
        note.textContent = "Offline WebP náhled ze SSD (externí HDD je odpojen)";
        stage.appendChild(note);
      }
    }

    $("#lb-filename").textContent = d.filename;
    renderLightboxCrumbs(d);

    // Akční tlačítka podle stavu HDD
    const actionsWrap = $("#lb-actions");
    actionsWrap.innerHTML = "";
    if (d.hdd_connected) {
      const btnOpen = document.createElement("button");
      btnOpen.className = "btn-primary";
      btnOpen.textContent = "Otevřít originál";
      btnOpen.onclick = async () => {
        try {
          await apiJson(`/api/media/${d.id}/open`, { method: "POST" });
          showToast("Otevírám originální soubor…");
        } catch (e) {
          showToast(e.message, "err");
        }
      };

      const btnReveal = document.createElement("button");
      btnReveal.className = "btn-secondary";
      btnReveal.textContent = "Ukázat ve složce";
      btnReveal.onclick = async () => {
        try {
          await apiJson(`/api/media/${d.id}/reveal`, { method: "POST" });
          showToast("Otevírám umístění souboru…");
        } catch (e) {
          showToast(e.message, "err");
        }
      };
      actionsWrap.appendChild(btnOpen);
      actionsWrap.appendChild(btnReveal);

      if (d.media_type === "video") {
        const btnAudio = document.createElement("button");
        btnAudio.className = "btn-secondary";
        btnAudio.textContent = "Vytáhnout zvuk";
        btnAudio.onclick = () => openToolsModal("audio", d);
        actionsWrap.appendChild(btnAudio);
      }
    }

    const btnCopy = document.createElement("button");
    btnCopy.className = d.hdd_connected ? "btn-ghost" : "btn-primary";
    btnCopy.textContent = "Zkopírovat cestu";
    btnCopy.onclick = () => copyText(d.abs_path || d.rel_path, "Cesta zkopírována");
    actionsWrap.appendChild(btnCopy);

    // Metadata tabulka (místo a zařízení jsou rovnou klikatelné filtry)
    const sourceLabels = { exif: "EXIF", video_meta: "Video", filename: "Název souboru", mtime: "Datum souboru" };
    const metaGrid = $("#lb-meta-grid");
    metaGrid.innerHTML = "";
    const addMetaRow = (label, value, onClick = null) => {
      const dt = document.createElement("dt");
      dt.textContent = label;
      const dd = document.createElement("dd");
      if (onClick && value && value !== "–") {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "lb-meta-link";
        btn.title = `Filtrovat podle: ${value}`;
        btn.textContent = value;
        btn.addEventListener("click", onClick);
        dd.appendChild(btn);
      } else {
        dd.textContent = value;
      }
      metaGrid.appendChild(dt);
      metaGrid.appendChild(dd);
    };
    addMetaRow("Typ", d.media_type === "video" ? `Video (${d.duration_str || "00:00"})` : "Fotografie");
    addMetaRow("Datum a čas", d.taken_at ? `${d.taken_at} (${sourceLabels[d.taken_at_source] || d.taken_at_source || ""})` : "–");
    addMetaRow("Rozlišení", d.width && d.height ? `${d.width} × ${d.height} px` : "–");
    addMetaRow("Velikost", `${d.file_size_human} (${Number(d.file_size || 0).toLocaleString("cs-CZ")} B)`);
    addMetaRow("Místo", d.location || "–", d.location ? () => { closeLightbox(); filterByLocation(d.location); } : null);
    addMetaRow("Zařízení", d.camera_model || "–", d.camera_model ? () => { closeLightbox(); filterByCamera(d.camera_model); } : null);
    if (d.gps_lat != null && d.gps_lon != null) {
      addMetaRow("GPS", `${Number(d.gps_lat).toFixed(5)}, ${Number(d.gps_lon).toFixed(5)} · na mapě`, () => showOnMap(d.gps_lat, d.gps_lon));
    }
    renderLightboxLocationRow(metaGrid, d);

    // EXIF pills
    const exif = d.exif || {};
    const pills = [];
    if (exif.aperture) pills.push(exif.aperture);
    if (exif.exposure) pills.push(exif.exposure);
    if (exif.iso) pills.push(`ISO ${exif.iso}`);
    if (exif.focal_length) pills.push(exif.focal_length);
    if (exif.lens) pills.push(exif.lens);
    if (exif.video_codec) pills.push(`Video: ${exif.video_codec}`);
    if (exif.audio_codec) pills.push(`Audio: ${exif.audio_codec}`);
    if (d.fps) pills.push(`${d.fps} FPS`);
    $("#lb-exif-pills").innerHTML = pills.map((p) => `<span class="exif-pill">${escHtml(p)}</span>`).join("");

    // Osoby (klik = přiblížit/zvýraznit na fotce, lupa = filtrovat, ✕ = osoba tu není)
    renderLightboxPersons(d);

    renderLightboxObjects(d);

    // OCR
    const ocrSec = $("#lb-ocr-section");
    if (d.ocr_text && d.ocr_text.trim()) {
      ocrSec.classList.remove("hidden");
      $("#lb-ocr-text").textContent = d.ocr_text;
      $("#lb-copy-ocr").onclick = () => copyText(d.ocr_text, "OCR text zkopírován");
    } else {
      ocrSec.classList.add("hidden");
    }

    // Časová osa videa (1 FPS scény + zvýraznění nalezených úseků)
    const tlSec = $("#lb-timeline-section");
    const tlEl = $("#lb-timeline");
    if (d.media_type === "video" && d.timeline && d.timeline.length) {
      tlSec.classList.remove("hidden");
      tlEl.innerHTML = "";
      for (const sc of d.timeline) {
        const isMatched = matchedSegments.some(
          (ms) => ms.start_sec <= sc.end_sec + 1 && ms.end_sec >= sc.start_sec - 1
        );
        const row = document.createElement("div");
        row.className = `timeline-item${isMatched ? " matched" : ""}`;
        const tagLine = [...(sc.persons || []), ...(sc.objects || [])].join(" • ") || "Scéna";
        row.innerHTML = `
          ${sc.thumb_rel_path ? `<img src="${thumbUrl(sc.thumb_rel_path)}" alt="" loading="lazy" />` : ""}
          <div class="timeline-info">
            <div class="timeline-time">${escHtml(sc.time_range)}${isMatched ? " · shoda" : ""}</div>
            <div class="timeline-tags" title="${escHtml(tagLine)}">${escHtml(tagLine)}</div>
            ${sc.ocr_text ? `<div class="timeline-tags">OCR: ${escHtml(sc.ocr_text)}</div>` : ""}
          </div>
        `;
        row.onclick = () => {
          const vp = $("#lb-video-player");
          if (vp) {
            vp.currentTime = sc.start_sec;
            vp.play().catch(() => {});
          } else {
            const pv = $("#lb-preview-img");
            if (pv && sc.thumb_rel_path) pv.src = thumbUrl(sc.thumb_rel_path);
          }
        };
        tlEl.appendChild(row);
      }
    } else {
      tlSec.classList.add("hidden");
    }

    renderLightboxAi(d);
    renderLightboxAnalysis(d);
    setupAnnotations(d);
  }

  // --- AI popis, děj videa a přepis řeči ---
  function seekLightbox(sec) {
    const vp = $("#lb-video-player");
    if (!vp) return;
    vp.currentTime = Math.max(0, sec);
    vp.play().catch(() => {});
  }

  // --- Poloha v detailu: odkud je, jak je přesná, ruční nastavení ---
  const GEO_SOURCE_LABELS = {
    exif: "ze souboru (GPS)",
    sidecar: "z doprovodného souboru",
    gopro: "z GPS telemetrie kamery",
    phone: "z originálu v telefonu",
    copy: "z jiné kopie téže fotky",
    manual: "zadaná ručně",
    track: "odhad podle importované trasy",
    nearby: "odhad podle fotek ze stejné doby",
    area: "přibližně podle okolních fotek",
  };
  const GEO_FILE_SOURCES = new Set(["exif", "sidecar", "gopro"]);

  function renderLightboxLocationRow(metaGrid, d) {
    const hasGps = d.gps_lat != null && d.gps_lon != null;
    const src = hasGps ? d.gps_source || "exif" : null;
    const dt = document.createElement("dt");
    dt.textContent = "Poloha";
    const dd = document.createElement("dd");
    const main = document.createElement("span");
    if (hasGps) {
      const acc = d.gps_accuracy_m ? ` · ${fmtAccuracy(d.gps_accuracy_m)}` : "";
      main.textContent = `${GEO_SOURCE_LABELS[src] || src}${acc}`;
    } else {
      main.textContent = "neznámá";
    }
    dd.appendChild(main);
    if (hasGps && d.gps_note) {
      const note = document.createElement("span");
      note.className = "lb-loc-note";
      note.textContent = d.gps_note;
      dd.appendChild(note);
    }
    if (!GEO_FILE_SOURCES.has(src)) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-link lb-loc-edit";
      btn.textContent = src === "manual" ? "Upravit polohu…" : hasGps ? "Opravit polohu…" : "Nastavit polohu…";
      btn.addEventListener("click", () => openLocationModal(d));
      dd.appendChild(document.createElement("br"));
      dd.appendChild(btn);
    }
    metaGrid.appendChild(dt);
    metaGrid.appendChild(dd);
  }

  const locUi = { map: null, marker: null, base: null, media: null, latlon: null };

  function parseCoords(text) {
    const m = String(text || "").match(/(-?\d+(?:[.,]\d+)?)\s*[,;\s]\s*(-?\d+(?:[.,]\d+)?)/);
    if (!m) return null;
    const lat = parseFloat(m[1].replace(",", "."));
    const lon = parseFloat(m[2].replace(",", "."));
    if (!isFinite(lat) || !isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) return null;
    return [lat, lon];
  }

  function setLocPoint(lat, lon, { pan = false, updateInput = true } = {}) {
    locUi.latlon = [lat, lon];
    if (updateInput) $("#loc-coords").value = `${lat.toFixed(6)}, ${lon.toFixed(6)}`;
    $("#loc-save").disabled = false;
    if (!locUi.map) return;
    if (locUi.marker) locUi.marker.setLatLng([lat, lon]);
    else locUi.marker = L.marker([lat, lon], { icon: L.divIcon({ className: "fx-pin focus", iconSize: [20, 20] }) }).addTo(locUi.map);
    if (pan) locUi.map.setView([lat, lon], Math.max(locUi.map.getZoom(), 14));
  }

  async function openLocationModal(d, scope = "single") {
    locUi.media = d;
    locUi.latlon = null;
    $("#loc-save").disabled = true;
    $("#loc-coords").value = "";
    $("#loc-clear").classList.toggle("hidden", d.gps_source !== "manual");
    $("#loc-title").textContent = d.gps_source === "manual" ? "Upravit ruční polohu" : "Nastavit polohu ručně";
    document.querySelector('input[name="loc-scope"][value="single"]').checked = true;
    $("#loc-modal").classList.remove("hidden");
    apiJson(`/api/media/${d.id}/location-scopes`)
      .then((sc) => {
        const lbl = {
          single: "jen tento soubor",
          day: `celý den ${String(d.taken_at || "").slice(0, 10)} ze stejného přístroje`,
          event: "celou akci",
          folder: `celou složku ${d.folder || "(kořen)"}`,
        };
        for (const k of Object.keys(lbl)) {
          const n = sc[k] || 0;
          $(`#loc-scope-${k}`).textContent = k === "single" ? lbl[k] : `${lbl[k]} (${countFiles(n)})`;
          const inp = document.querySelector(`input[name="loc-scope"][value="${k}"]`);
          inp.disabled = k !== "single" && n <= 1;
          inp.closest("label").classList.toggle("muted", inp.disabled);
        }
        const want = document.querySelector(`input[name="loc-scope"][value="${scope}"]`);
        if (want && !want.disabled) want.checked = true;
      })
      .catch(() => {});
    try {
      await ensureLeaflet();
    } catch (_) {
      $("#loc-hint").textContent = "Mapu se nepodařilo načíst — vložte souřadnice ručně.";
      return;
    }
    if (!locUi.map) {
      locUi.map = L.map("loc-map", { zoomSnap: 0.5 }).setView([49.8, 15.5], 7);
      const cfg = BASEMAPS.streets;
      let ok = 0, bad = 0, switched = false;
      const layer = L.tileLayer(cfg.url, cfg.opts);
      layer.on("tileload", () => { ok++; });
      layer.on("tileerror", () => {
        bad++;
        if (!switched && bad >= 4 && ok === 0 && cfg.fallbackUrl) {
          switched = true;
          locUi.map.removeLayer(layer);
          L.tileLayer(cfg.fallbackUrl, cfg.fallbackOpts || cfg.opts).addTo(locUi.map);
        }
      });
      layer.addTo(locUi.map);
      locUi.map.on("click", (e) => setLocPoint(e.latlng.lat, e.latlng.lng));
    }
    setTimeout(() => {
      locUi.map.invalidateSize();
      if (locUi.marker) {
        locUi.map.removeLayer(locUi.marker);
        locUi.marker = null;
      }
      if (d.gps_lat != null && d.gps_lon != null) {
        setLocPoint(Number(d.gps_lat), Number(d.gps_lon), { pan: true });
        $("#loc-save").disabled = d.gps_source !== "manual";
      } else if (mapUi.map) {
        locUi.map.setView(mapUi.map.getCenter(), mapUi.map.getZoom());
      }
    }, 0);
  }

  function closeLocationModal() {
    $("#loc-modal").classList.add("hidden");
  }

  async function saveLocation(clear = false) {
    const d = locUi.media;
    if (!d) return;
    const scope = (document.querySelector('input[name="loc-scope"]:checked') || {}).value || "single";
    const body = clear ? { lat: null, lon: null, scope } : { lat: locUi.latlon[0], lon: locUi.latlon[1], scope };
    $("#loc-save").disabled = true;
    try {
      const res = await apiJson(`/api/media/${d.id}/location`, { method: "POST", body: JSON.stringify(body) });
      closeLocationModal();
      showToast(clear ? "Ruční poloha smazána" : `Poloha uložena (${countFiles(res.updated)})`);
      if (!$("#lightbox-modal").classList.contains("hidden")) {
        openLightboxByMediaId(d.id, 0, [], state.lightboxIndex >= 0); // načíst detail s novou polohou
      }
      mapUi.key = null; // mapa se při příštím otevření načte znovu
    } catch (e) {
      showToast(e.message, "err");
      $("#loc-save").disabled = false;
    }
  }

  // --- Chybějící originály (proč se soubory přeskakují) ---
  const missingUi = { busy: false };
  const MISSING_HINTS = {
    source_offline: "Připojte disk / kartu a zkontrolujte znovu.",
    folder_missing: "Pokud složku jen přejmenujete zpět nebo ji přesunete do zdroje, příští indexace soubory přepojí bez nového počítání. Jinak je odeberte z indexu.",
    file_missing: "Smazané soubory odeberte z indexu. Přesunuté do jiné složky zdroje se po indexaci přepojí samy.",
    name_differs: "",
    moved: "",
    duplicate_record: "Soubor je v indexu i pod správnou cestou, tenhle starý záznam jde bez obav odebrat.",
  };

  async function checkMissing(manual) {
    if (missingUi.busy) return;
    missingUi.busy = true;
    const btn = $("#missing-check");
    btn.disabled = true;
    try {
      renderMissing(await apiJson("/api/originals/missing"), manual);
    } catch (e) {
      if (manual) showToast(e.message, "err");
    } finally {
      missingUi.busy = false;
      btn.disabled = false;
    }
  }

  function renderMissing(rep, manual) {
    const panel = $("#missing-panel");
    const fmt = (n) => Number(n || 0).toLocaleString("cs-CZ");
    const cnt = (rep && rep.counts) || {};
    const gone = (cnt.file_missing || 0) + (cnt.folder_missing || 0) + (cnt.source_offline || 0);
    const dupes = cnt.duplicate_record || 0;
    const fixedNow = ((rep && rep.renamed) || 0) + ((rep && rep.relinked) || 0);
    if (!rep || (!gone && !dupes && !fixedNow)) {
      if (manual) {
        $("#missing-title").textContent = "Všechny originály jsou na disku";
        panel.classList.remove("warn"); panel.classList.add("ok");
        $("#missing-line").textContent = `zkontrolováno ${fmt(rep && rep.total)} souborů`;
        $("#missing-reasons").innerHTML = "";
        $("#missing-folders").innerHTML = "";
        $("#missing-details").classList.add("hidden");
        $("#missing-remove").classList.add("hidden");
      } else {
        panel.classList.add("hidden");
      }
      return;
    }
    panel.classList.remove("hidden");
    panel.classList.toggle("warn", !!gone);
    panel.classList.toggle("ok", !gone);
    $("#missing-title").textContent = gone
      ? `${fmt(gone)} souborů v indexu nemá originál na disku`
      : dupes
        ? `${fmt(dupes)} starých dvojníků v indexu — soubory na disku jsou`
        : "Všechny originály jsou na disku";
    const vids = rep.by_type && rep.by_type.video ? Object.values(rep.by_type.video).reduce((a, b) => a + b, 0) : 0;
    $("#missing-line").textContent =
      `z ${fmt(rep.total)} v indexu` + (vids ? ` · z toho ${fmt(vids)} videí` : "") +
      " — tyto soubory úlohy na pozadí přeskakují (přepis řeči i hodnocení záběrů potřebují originál)." +
      (fixedNow ? ` Přepojeno ${fmt(fixedNow)} souborů, které jsou na disku jinde nebo s jinak zapsaným jménem — popisy zůstaly.` : "");
    $("#missing-reasons").innerHTML = Object.entries(rep.counts || {})
      .filter(([k, n]) => n > 0 && k !== "name_differs" && k !== "moved")
      .map(([k, n]) => `<li><b>${fmt(n)}</b> — ${escHtml(rep.reasons[k] || k)}. ${escHtml(MISSING_HINTS[k] || "")}</li>`)
      .join("");
    const folders = rep.folders || [];
    $("#missing-details").classList.toggle("hidden", !folders.length);
    $("#missing-folders").innerHTML = folders
      .filter((f) => f.reason !== "name_differs" && f.reason !== "moved")
      .map((f) => `<li>${escHtml(f.source)}: <code>${escHtml(f.folder)}</code> — ${fmt(f.count)} (${escHtml(rep.reasons[f.reason] || f.reason)})</li>`)
      .join("");
    const rm = $("#missing-remove");
    rm.classList.toggle("hidden", !rep.removable);
    rm.textContent = `Odebrat ${fmt(rep.removable)} záznamů z indexu (na disku se nic nemaže)`;
    $("#missing-note").textContent = rep.counts && rep.counts.source_offline
      ? "Záznamy z odpojených disků se neodebírají — disk se může vrátit."
      : "";
  }

  async function removeMissing() {
    const btn = $("#missing-remove");
    if (!confirm("Odebrat z indexu záznamy souborů, které na disku nejsou, a staré dvojníky? Žádný soubor na disku se nesmaže ani nepřesune — zmizí jen řádky v databázi Findexu (a jejich popisy).")) return;
    btn.disabled = true;
    try {
      const res = await apiJson("/api/originals/missing/remove", { method: "POST" });
      showToast(`Odebráno z indexu: ${res.removed.toLocaleString("cs-CZ")}`, "ok");
      await checkMissing(true);
      pollAiStatus && pollAiStatus();
    } catch (e) {
      showToast(e.message, "err");
    } finally {
      btn.disabled = false;
    }
  }

  // --- Panel „Poloha“ v okně indexace ---
  const geoUi = { timer: null, st: null };

  function renderGeoStatus(st) {
    geoUi.st = st;
    const panel = $("#geo-panel");
    if (!panel || !st) return;
    const t = st.totals || {};
    const fmt = (n) => Number(n || 0).toLocaleString("cs-CZ");
    const parts = [`s polohou ${fmt(t.with_location)} z ${fmt(t.media)}`];
    if (t.from_file) parts.push(`ze souboru ${fmt(t.from_file)}`);
    if (t.from_phone) parts.push(`z telefonu ${fmt(t.from_phone)}`);
    const nCopy = (t.by_source || {}).copy || 0;
    if (nCopy) parts.push(`z jiné kopie ${fmt(nCopy)}`);
    if (t.derived - nCopy > 0) parts.push(`odhadnuto ${fmt(t.derived - nCopy)}`);
    if (t.manual) parts.push(`ručně ${fmt(t.manual)}`);
    $("#geo-line").textContent = parts.join(" · ");
    const running = !!st.running;
    let title = "Poloha fotek a videí";
    let cls = "";
    if (running) {
      title = st.stage_label || "Dohledávám polohu…";
      cls = "ok";
    } else if (st.stage === "error") {
      title = "Dohledání polohy selhalo";
      cls = "warn";
    } else if (t.media && !t.without) {
      title = "Všechny soubory mají polohu";
      cls = "ok";
    } else if (t.without) {
      title = `Bez polohy: ${fmt(t.without)} souborů`;
    }
    panel.classList.toggle("ok", cls === "ok");
    panel.classList.toggle("warn", cls === "warn");
    $("#geo-title").textContent = title;
    $("#geo-run").textContent = running ? "Zastavit" : "Dohledat";
    $("#geo-track").classList.toggle("hidden", !running || !st.total);
    if (running && st.total) $("#geo-fill").style.width = `${Math.min(100, (100 * (st.done || 0)) / st.total).toFixed(1)}%`;
    let cur = "";
    if (st.stage === "error" && st.error) {
      cur = st.error;
    } else if (running) {
      cur = [st.current, st.total ? `${fmt(st.done)} / ${fmt(st.total)}` : ""].filter(Boolean).join(" · ");
    } else if (st.result) {
      const r = st.result;
      const bits = [];
      const found = (r.probe && r.probe.found) || {};
      const nFound = (found.sidecar || 0) + (found.gopro || 0);
      if (found.exif) bits.push(`nově přečteno ze souborů: ${fmt(found.exif)}`);
      if (nFound) bits.push(`ze souborů vedle fotek a telemetrie: ${fmt(nFound)}`);
      if (r.probe && r.probe.time_fixed) bits.push(`opraven čas u ${fmt(r.probe.time_fixed)} souborů`);
      if (r.infer) {
        const bs = r.infer.by_source || {};
        if (bs.copy) bits.push(`z jiné kopie téže fotky: ${fmt(bs.copy)}`);
        if (bs.nearby) bits.push(`podle fotek ze stejné doby: ${fmt(bs.nearby)}`);
        if (bs.track) bits.push(`podle trasy: ${fmt(bs.track)}`);
        if (bs.area) bits.push(`přibližně (okolí): ${fmt(bs.area)}`);
        if (r.infer.clock_shifted_devices) bits.push(`posun hodin zjištěn u ${fmt(r.infer.clock_shifted_devices)} přístrojů`);
        if (r.infer.no_time) bits.push(`${fmt(r.infer.no_time)} bez spolehlivého data (jen datum souboru)`);
      }
      if (r.probe && r.probe.unavailable) bits.push(`${fmt(r.probe.unavailable)} souborů nejde otevřít`);
      cur = bits.length ? `Poslední běh — ${bits.join(" · ")}` : "";
    }
    $("#geo-current").textContent = cur;
    const list = $("#geo-track-list");
    list.innerHTML = "";
    for (const tr of st.tracks || []) {
      const li = document.createElement("li");
      const range = tr.t_from_str === tr.t_to_str ? tr.t_from_str : `${tr.t_from_str} – ${tr.t_to_str}`;
      li.innerHTML = `<svg class="icon"><use href="#i-pin"/></svg><span class="geo-track-name" title="${escHtml(tr.name)}">${escHtml(tr.name)} · ${escHtml(range)} · ${fmt(tr.point_count)} bodů</span>`;
      const del = document.createElement("button");
      del.type = "button";
      del.className = "btn-link";
      del.textContent = "Odebrat";
      del.addEventListener("click", async () => {
        if (!confirm(`Odebrat trasu „${tr.name}“? Polohy odhadnuté podle ní se přepočítají.`)) return;
        try {
          renderGeoStatus(await apiJson(`/api/geo/tracks/${tr.id}`, { method: "DELETE" }));
          setTimeout(pollGeoStatus, 600);
        } catch (e) {
          showToast(e.message, "err");
        }
      });
      li.appendChild(del);
      list.appendChild(li);
    }
  }

  /** Přehled příčin: co polohu nemá a proč, a jak jsou na tom jednotlivé přístroje. */
  async function loadGeoWhy() {
    const box = $("#geo-why-body");
    geoUi.whyFor = geoUi.st ? geoUi.st.finished_at : null;
    const fmt = (n) => Number(n || 0).toLocaleString("cs-CZ");
    let d;
    try {
      d = await apiJson("/api/geo/diagnosis");
    } catch (e) {
      box.textContent = e.message;
      return;
    }
    if (!d.missing) {
      box.textContent = "Všechny soubory mají přesnou polohu.";
      return;
    }
    const cams = (d.cameras || []).filter((c) => c.exact < c.total);
    const why = (c) => {
      const seen = c.wiped + c.empty + c.none;
      if (!c.from_file && seen >= 20 && c.none >= 0.95 * seen) return "nikdy ji nezapsal (přístroj bez GPS nebo vypnuté)";
      const top = [["wiped", "prázdné pole pro polohu"], ["empty", "vypnuté ukládání polohy"], ["none", "v souboru není"]]
        .filter(([k]) => c[k]).sort((a, b) => c[b[0]] - c[a[0]])[0];
      return top ? `${top[1]} (${fmt(c[top[0]])})` : "–";
    };
    box.innerHTML = `
      <p>Bez přesné polohy: ${fmt(d.missing)} ${pluralWord(d.missing, "soubor", "soubory", "souborů")}. Část z nich může mít odhad podle okolních fotek.</p>
      <ul>${d.reasons.map((r) => `<li><b>${fmt(r.count)}</b> · ${escHtml(r.label)}</li>`).join("")}</ul>
      ${cams.length ? `<div class="geo-why-scroll"><table class="geo-why-table">
        <thead><tr><th scope="col">Přístroj</th><th scope="col">S přesnou polohou</th><th scope="col">Odhad</th><th scope="col">Nejčastější důvod u zbytku</th></tr></thead>
        <tbody>${cams.map((c) => `<tr><th scope="row">${escHtml(c.camera)}</th><td>${fmt(c.exact)} z ${fmt(c.total)}</td><td>${fmt(c.estimated)}</td><td>${escHtml(why(c))}</td></tr>`).join("")}</tbody>
      </table></div>` : ""}
      ${(d.years || []).length ? `<h4 class="geo-why-h">Podle roku</h4>
        <p>U let, kde polohy chybí, pomůže starší historie polohy Google nebo trasa z hodinek.</p>
        <div class="geo-why-scroll"><table class="geo-why-table">
        <thead><tr><th scope="col">Rok</th><th scope="col">Přesná</th><th scope="col">Odhad</th><th scope="col">Bez polohy</th></tr></thead>
        <tbody>${d.years.map((y) => `<tr><th scope="row">${escHtml(y.year)}</th><td>${fmt(y.exact)}</td><td>${fmt(y.estimated)}</td><td>${fmt(y.missing)}</td></tr>`).join("")}</tbody>
      </table></div>` : ""}
      ${(d.folders || []).length ? `<h4 class="geo-why-h">Největší složky bez polohy</h4>
        <p>Když je celá složka z jednoho místa, nastavíte ji najednou. Přesných poloh se to nedotkne.</p>
        <ul class="geo-why-folders">${d.folders.map((g) => `<li><span class="geo-why-name" title="${escHtml(g.folder)}">${escHtml(g.folder)}</span>
          <span>${fmt(g.count)}${g.from ? ` · ${escHtml(g.from === g.to ? g.from : `${g.from} – ${g.to}`)}` : ""}</span>
          <button type="button" class="btn-link" data-media="${g.media_id}" aria-label="Nastavit polohu složce ${escHtml(g.folder)}">Nastavit polohu…</button></li>`).join("")}</ul>` : ""}`;
  }

  async function pollGeoStatus() {
    clearTimeout(geoUi.timer);
    try {
      renderGeoStatus(await apiJson("/api/geo/status"));
    } catch (_) {
      return;
    }
    const modalOpen = !$("#index-modal").classList.contains("hidden");
    if (geoUi.st && geoUi.st.running) {
      geoUi.timer = setTimeout(pollGeoStatus, 1000);
      geoUi.wasRunning = true;
    } else {
      if (geoUi.wasRunning) mapUi.key = null;
      // Přehled otevřený během dohledávání by jinak ukazoval stará čísla
      if ($("#geo-why").open && geoUi.whyFor !== geoUi.st.finished_at) loadGeoWhy();
      geoUi.wasRunning = false;
      if (modalOpen) geoUi.timer = setTimeout(pollGeoStatus, 6000);
    }
  }

  async function toggleGeoJob(btn) {
    btn.disabled = true;
    try {
      const running = geoUi.st && geoUi.st.running;
      renderGeoStatus(await apiJson(`/api/geo/${running ? "stop" : "run"}`, { method: "POST" }));
    } catch (e) {
      showToast(e.message, "err");
    } finally {
      btn.disabled = false;
      setTimeout(pollGeoStatus, 400);
    }
  }

  async function uploadGeoTrack(input) {
    const file = input.files && input.files[0];
    input.value = "";
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    showToast(`Načítám ${file.name}…`);
    try {
      const res = await fetch("/api/geo/tracks", { method: "POST", body: fd });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      showToast(`Trasa načtena: ${Number(data.track.point_count).toLocaleString("cs-CZ")} bodů — dopočítávám polohu`);
      renderGeoStatus(data.status);
      setTimeout(pollGeoStatus, 400);
    } catch (e) {
      showToast(`Trasu nejde načíst: ${e.message}`, "err");
    }
  }

  function renderLightboxAi(d) {
    const ai = d.ai || {};
    const isVideo = d.media_type === "video";
    const sec = $("#lb-ai-section");
    const enabled = ai.enabled || { captions: true, transcripts: true };
    sec.classList.toggle("hidden", !enabled.captions && !(isVideo && enabled.transcripts));
    sec.classList.remove("loading");
    $("#lb-ai-title").textContent = isVideo ? "O čem je video" : "Co je na fotce";
    $("#lb-ai-caption").textContent = ai.caption || "";

    const scenes = isVideo ? ai.scenes || [] : [];
    const segs = isVideo ? ai.transcript || [] : [];
    const missing = (enabled.captions && !ai.caption_done) || (isVideo && enabled.transcripts && !ai.transcript_done);
    const empty = $("#lb-ai-empty");
    empty.classList.toggle("hidden", !missing);
    $("#lb-ai-redo").classList.toggle("hidden", missing || !ai.caption_done);
    if (missing) {
      const err = ai.caption_error || ai.transcript_error;
      $("#lb-ai-empty-text").textContent = err
        ? ai.error_retryable
          ? "Popis se naposledy nepovedl kvůli paměti grafické karty — program ho zkusí znovu automaticky."
          : `Popis se nepovedl: ${err}`
        : isVideo
          ? "Popis a přepis řeči se teprve připravují na pozadí."
          : "Popis se teprve připravuje na pozadí.";
    }

    const scWrap = $("#lb-ai-scenes-wrap");
    scWrap.classList.toggle("hidden", !scenes.length);
    $("#lb-ai-scenes").innerHTML = scenes
      .map(
        (s) => `<li data-t="${s.timestamp_sec}" data-end="${s.end_timestamp_sec ?? s.timestamp_sec}">
          <span class="lb-ai-time">${fmtDuration(s.timestamp_sec)}</span><span>${escHtml(s.caption)}</span></li>`
      )
      .join("");

    const trWrap = $("#lb-ai-transcript-wrap");
    trWrap.classList.toggle("hidden", !segs.length);
    $("#lb-ai-transcript").innerHTML = segs
      .map(
        (s) => `<li data-t="${s.start}" data-end="${s.end}">
          <span class="lb-ai-time">${fmtDuration(s.start)}</span><span>${escHtml(s.text)}</span></li>`
      )
      .join("");
    $("#lb-copy-transcript").onclick = () =>
      copyText(segs.map((s) => `[${fmtDuration(s.start)}] ${s.text}`).join("\n"), "Přepis zkopírován");

    const note = $("#lb-ai-note");
    const noSpeech = isVideo && ai.transcript_done && !segs.length;
    note.classList.toggle("hidden", !noSpeech);
    note.textContent = noSpeech ? (ai.has_audio === false ? "Video nemá zvukovou stopu." : "Ve videu nikdo nemluví.") : "";

    for (const li of sec.querySelectorAll(".lb-ai-list li")) {
      li.onclick = () => seekLightbox(parseFloat(li.dataset.t));
    }

    const vp = $("#lb-video-player");
    if (vp) {
      vp.addEventListener("timeupdate", () => {
        const t = vp.currentTime;
        for (const list of ["#lb-ai-transcript", "#lb-ai-scenes"]) {
          const items = [...$(list).children];
          let cur = null;
          for (const li of items) {
            if (parseFloat(li.dataset.t) <= t + 0.05) cur = li;
          }
          for (const li of items) li.classList.toggle("now", li === cur);
          if (cur && list === "#lb-ai-transcript" && cur.dataset.shown !== "1") {
            items.forEach((x) => (x.dataset.shown = ""));
            cur.dataset.shown = "1";
            const box = $(list);
            if (cur.offsetTop < box.scrollTop || cur.offsetTop > box.scrollTop + box.clientHeight - 30) {
              box.scrollTop = cur.offsetTop - box.offsetTop - 40;
            }
          }
        }
      });
    }

    const run = async (force) => {
      sec.classList.add("loading");
      $("#lb-ai-describe").disabled = true;
      $("#lb-ai-empty-text").textContent = isVideo ? "Popisuji video a přepisuji řeč… (může to chvíli trvat)" : "Popisuji fotku…";
      empty.classList.remove("hidden");
      try {
        const fresh = await apiJson(`/api/media/${d.id}/describe${force ? "?force=true" : ""}`, { method: "POST" });
        if (state.lightboxDetail && state.lightboxDetail.id === d.id) {
          d.ai = fresh;
          renderLightboxAi(d);
        }
      } catch (e) {
        showToast(e.message, "err");
        if (state.lightboxDetail && state.lightboxDetail.id === d.id) renderLightboxAi(d);
      } finally {
        $("#lb-ai-describe").disabled = false;
      }
    };
    $("#lb-ai-describe").onclick = () => run(false);
    $("#lb-ai-redo").onclick = () => run(true);
  }

  function renderLightboxObjects(d) {
    const objSec = $("#lb-objects-section");
    const objEl = $("#lb-objects");
    if (d.objects && d.objects.length) {
      objSec.classList.remove("hidden");
      objEl.innerHTML = "";
      for (const o of d.objects) {
        const btn = document.createElement("button");
        btn.className = "obj-chip";
        btn.innerHTML = `<span>${escHtml(o.label_cs)}</span><span class="chip-count">${Math.round(o.max_confidence * 100)}%</span>`;
        btn.onclick = () => {
          closeLightbox();
          if (!state.search.objects.includes(o.label_en)) {
            state.search.objects.push(o.label_en);
          }
          switchTab("gallery");
          renderSidebarObjects();
          runSearch(true);
        };
        objEl.appendChild(btn);
      }
    } else {
      objSec.classList.add("hidden");
    }

  }

  function setLightboxBw(on) {
    state.lightboxBw = Boolean(on);
    const stage = $("#lb-stage");
    if (stage) stage.classList.toggle("lb-bw", state.lightboxBw);
    const btn = $("#lb-bw-btn");
    if (btn) {
      btn.classList.toggle("active", state.lightboxBw);
      btn.setAttribute("aria-pressed", state.lightboxBw ? "true" : "false");
    }
  }

  function closeLightbox() {
    teardownAnnotations();
    setLightboxBw(false);
    const vp = $("#lb-video-player");
    if (vp) vp.pause();
    $("#lightbox-modal").classList.add("hidden");
    lbClip.detail = null;
    state.lightboxIndex = -1;
    state.lightboxDetail = null;
  }

  function filterByPerson(personId) {
    state.search.person_ids = [personId];
    switchTab("gallery");
    renderSidebarPersons();
    runSearch(true);
  }

  function filterByLocation(location) {
    state.search.location = location;
    $("#filter-location").value = location;
    switchTab("gallery");
    runSearch(true);
  }

  function filterByCamera(camera) {
    state.search.cameras = camera ? [camera] : [];
    renderSidebarCameras();
    switchTab("gallery");
    runSearch(true);
  }

  // ==========================================================================
  // Vlastní předměty — označování v lightboxu, záložka Moje předměty, kontrola návrhů
  // ==========================================================================

  const co = {
    objects: [],
    job: null,
    pollTimer: null,
    current: null, // detail předmětu
    status: "review",
    items: [],
    total: 0,
    offset: 0,
    rescoreTimer: null,
    sensTimer: null,
  };
  const mark = {
    active: false,
    showFaces: false,
    overlay: null,
    draft: null,
    start: null,
    pop: null,
    detail: null,
    ro: null,
  };

  function customCropUrl(rel) {
    return `/custom-crops/${rel.split("/").map(encodeURIComponent).join("/")}`;
  }

  // Obdélník, který zabírá obsah (object-fit: contain) uvnitř prvku o velikosti boxW × boxH
  function containRect(natW, natH, boxW, boxH) {
    if (!natW || !natH || !boxW || !boxH) return { x: 0, y: 0, w: boxW, h: boxH };
    const scale = Math.min(boxW / natW, boxH / natH);
    const w = natW * scale;
    const h = natH * scale;
    return { x: (boxW - w) / 2, y: (boxH - h) / 2, w, h };
  }

  async function loadCustomObjects() {
    try {
      const data = await apiJson("/api/custom-objects");
      co.objects = data.objects || [];
      co.job = data.job;
    } catch (_) {
      return;
    }
    setNavCount("#nav-objects-count", co.objects.length);
    const known = new Set(co.objects.map((o) => o.id));
    const before = state.search.custom_object_ids.length;
    state.search.custom_object_ids = state.search.custom_object_ids.filter((id) => known.has(id));
    renderSidebarCustomObjects();
    renderCoNames();
    if (state.tab === "objects") renderObjectsView();
    renderCoJob(co.job);
    if (co.job && co.job.running) scheduleCoPoll();
    if (before !== state.search.custom_object_ids.length) runSearch(true);
  }

  function renderCoNames() {
    $("#co-names").innerHTML = co.objects.map((o) => `<option value="${escHtml(o.name)}"></option>`).join("");
  }

  function renderSidebarCustomObjects() {
    const group = $("#sidebar-custom-group");
    const wrap = $("#sidebar-custom-objects");
    group.classList.toggle("hidden", !co.objects.length);
    wrap.innerHTML = "";
    for (const o of co.objects) {
      const active = state.search.custom_object_ids.includes(o.id);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `obj-chip custom${active ? " active" : ""}`;
      btn.innerHTML = `<span class="chip-dot"></span><span>${escHtml(o.name)}</span><span class="chip-count">${o.media_count}</span>`;
      btn.addEventListener("click", () => {
        const idx = state.search.custom_object_ids.indexOf(o.id);
        if (idx >= 0) state.search.custom_object_ids.splice(idx, 1);
        else state.search.custom_object_ids.push(o.id);
        renderSidebarCustomObjects();
        runSearch(true);
      });
      wrap.appendChild(btn);
    }
  }

  function filterByCustomObject(objectId) {
    state.search.custom_object_ids = [objectId];
    switchTab("gallery");
    renderSidebarCustomObjects();
    runSearch(true);
  }

  // --- Úloha hledání na pozadí ---

  function scheduleCoPoll() {
    if (co.pollTimer) return;
    co.pollTimer = setTimeout(async () => {
      co.pollTimer = null;
      let st;
      try {
        st = await apiJson("/api/custom-objects/status");
      } catch (_) {
        scheduleCoPoll();
        return;
      }
      const wasRunning = co.job && co.job.running;
      co.job = st;
      renderCoJob(st);
      if (st.running) {
        scheduleCoPoll();
      } else if (wasRunning) {
        await onCoJobFinished(st);
      }
    }, 1000);
  }

  async function onCoJobFinished(st) {
    const prev = new Map(co.objects.map((o) => [o.id, o]));
    await loadCustomObjects();
    if (st.stage === "error") {
      showToast(`Hledání předmětů selhalo: ${st.error || "neznámá chyba"}`, "err");
    } else if (!st.rescore_only && st.stage === "done") {
      const parts = [];
      for (const o of co.objects) {
        if (st.object_ids.length && !st.object_ids.includes(o.id)) continue;
        const p = prev.get(o.id);
        const gain = o.media_count - (p ? p.media_count : 0);
        parts.push(`„${o.name}“: ${o.media_count}× nalezeno${o.review ? `, ${o.review} ke kontrole` : ""}${gain > 0 ? ` (+${gain})` : ""}`);
      }
      if (parts.length) showToast(`Hledání dokončeno — ${parts.slice(0, 2).join(" · ")}`);
    }
    if (co.current) await refreshCoDetail(false);
    if (state.search.custom_object_ids.length || state.search.q) runSearch(true);
    if (mark.detail) refreshLightboxAnnotations();
  }

  function renderCoJob(st) {
    const box = $("#co-job");
    if (!st || !st.running) {
      box.classList.add("hidden");
      return;
    }
    box.classList.remove("hidden");
    $("#co-job-label").textContent = st.stage_label || "Hledám…";
    const determinate = ["regions", "refining"].includes(st.stage) && st.total > 0;
    $("#co-job-count").textContent = determinate ? `${st.done.toLocaleString("cs-CZ")} / ${st.total.toLocaleString("cs-CZ")}` : "";
    const track = $("#co-job-track");
    track.classList.toggle("indeterminate", !determinate);
    $("#co-job-fill").style.width = determinate ? `${Math.round((100 * st.done) / st.total)}%` : "0%";
  }

  async function startCoScan(body, btn) {
    const run = async () => {
      try {
        const st = await apiJson("/api/custom-objects/scan", { method: "POST", body: JSON.stringify(body) });
        co.job = st;
        renderCoJob(st);
        scheduleCoPoll();
      } catch (e) {
        showToast(e.message, "err");
      }
    };
    if (btn) await withBusy(btn, run);
    else await run();
  }

  function scheduleRescore(objectId) {
    clearTimeout(co.rescoreTimer);
    co.rescoreTimer = setTimeout(() => {
      // Dokud se ukládají odpovědi, s přepočtem počkat (jinak by se hledání spouštělo pořád dokola)
      if (apiQueue.pending > 0) return scheduleRescore(objectId);
      startCoScan({ object_ids: [objectId], rescore_only: true });
    }, 2500);
  }

  // --- Záložka Moje předměty ---

  function renderObjectsView() {
    const grid = $("#co-grid");
    const detail = $("#co-detail");
    $("#co-empty").classList.toggle("hidden", co.objects.length > 0 || !!co.current);
    $("#btn-co-rescan").classList.toggle("hidden", !co.objects.length);
    if (co.current) {
      grid.classList.add("hidden");
      detail.classList.remove("hidden");
      return;
    }
    detail.classList.add("hidden");
    grid.classList.remove("hidden");
    grid.innerHTML = "";
    co.objects.forEach((o, i) => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "co-card";
      card.style.animationDelay = `${Math.min(i, 12) * 30}ms`;
      card.innerHTML = `
        <div class="co-card-cover">
          ${o.cover_rel_path ? `<img src="${customCropUrl(o.cover_rel_path)}" alt="" loading="lazy" />` : `<svg class="icon"><use href="#i-tag"/></svg>`}
          ${o.review ? `<span class="co-card-badge" title="Návrhy čekající na kontrolu">${o.review} ke kontrole</span>` : ""}
        </div>
        <div class="co-card-body">
          <h3>${escHtml(o.name)}</h3>
          <div class="co-card-stats">
            <span>${o.media_count.toLocaleString("cs-CZ")}× v archivu</span>
            <span>${o.positive_examples} ${o.positive_examples === 1 ? "příklad" : o.positive_examples < 5 ? "příklady" : "příkladů"}</span>
            ${o.mistaken_for.length ? `<span>AI: „${escHtml(o.mistaken_for.join(", "))}“</span>` : ""}
          </div>
        </div>`;
      card.addEventListener("click", () => openCoDetail(o.id));
      grid.appendChild(card);
    });
  }

  async function openCoDetail(objectId, status = null) {
    const o = co.objects.find((x) => x.id === objectId);
    co.current = o ? { ...o } : { id: objectId };
    if (status) co.status = status;
    else co.status = o && o.review ? "review" : "found";
    renderObjectsView();
    await refreshCoDetail(true);
  }

  function closeCoDetail() {
    co.current = null;
    renderObjectsView();
  }

  async function refreshCoDetail(resetMatches = true) {
    if (!co.current) return;
    try {
      co.current = await apiJson(`/api/custom-objects/${co.current.id}`);
    } catch (e) {
      co.current = null;
      renderObjectsView();
      return;
    }
    const o = co.current;
    $("#co-detail-name").textContent = o.name;
    const sub = [];
    sub.push(`${o.media_count.toLocaleString("cs-CZ")}× v archivu`);
    if (o.last_scan_at) sub.push(`prohledáno ${o.scanned_units.toLocaleString("cs-CZ")} fotek a scén`);
    else sub.push("čeká na první hledání");
    $("#co-detail-sub").textContent = sub.join(" · ");
    $("#co-sens").value = String(o.sensitivity);
    $("#co-count-review").textContent = o.review;
    $("#co-count-found").textContent = o.confirmed + o.auto;
    $("#co-count-rejected").textContent = o.rejected;
    $$("#co-tabs .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.status === co.status));

    const ex = $("#co-examples");
    ex.innerHTML = "";
    for (const e of o.examples) {
      const el = document.createElement("div");
      el.className = `co-example${e.is_negative ? " neg" : ""}`;
      el.title = e.is_negative ? "Negativní příklad — tohle to není" : (e.source === "manual" ? "Vaše označení" : "Potvrzený nález");
      el.innerHTML = `${e.crop_rel_path ? `<img src="${customCropUrl(e.crop_rel_path)}" alt="" loading="lazy" />` : ""}<button type="button" title="Odebrat příklad" aria-label="Odebrat příklad">✕</button>`;
      el.querySelector("button").addEventListener("click", async (ev) => {
        ev.stopPropagation();
        if (!e.is_negative && o.positive_examples <= 1) {
          showToast("Předmět potřebuje aspoň jeden příklad — smažte raději celý předmět.", "err");
          return;
        }
        try {
          await apiJson(`/api/custom-objects/examples/${e.id}`, { method: "DELETE" });
          scheduleCoPoll();
          await refreshCoDetail(false);
        } catch (err) {
          showToast(err.message, "err");
        }
      });
      if (e.media_id) {
        el.style.cursor = "zoom-in";
        el.addEventListener("click", () => openLightboxByMediaId(e.media_id));
      }
      ex.appendChild(el);
    }
    $("#co-mistaken").textContent = o.mistaken_for.length
      ? `AI tento předmět dřív označovala jako: ${o.mistaken_for.join(", ")}. Tyto chybné štítky se u nalezených výskytů skryjí.`
      : "";

    const hints = {
      review: "Návrhy, kde si Findex není jistý. Potvrďte nebo odmítněte — každé rozhodnutí zpřesní hledání.",
      found: "Jisté nálezy — jsou ve vyhledávání. Když je nějaký špatně, odmítněte ho.",
      rejected: "Odmítnuté návrhy se už neobjeví a Findex se z nich učí, co předmět není.",
    };
    $("#co-tab-hint").textContent = hints[co.status] || "";
    renderCoLearn(o);
    if (resetMatches) await loadCoMatches(true);
  }

  function renderCoLearn(o) {
    const L = o.learning || {};
    const uncertain = (o.review || 0) + (o.auto || 0);
    const box = $("#co-learn");
    box.classList.toggle("quiet", uncertain === 0);
    $("#co-learn-title").textContent = uncertain
      ? `Pomozte Findexu se učit — ${uncertain.toLocaleString("cs-CZ")} ${uncertain === 1 ? "nepotvrzené místo" : uncertain < 5 ? "nepotvrzená místa" : "nepotvrzených míst"}`
      : "Všechno je zkontrolované";
    const pos = L.positives || o.positive_examples || 0;
    const neg = L.negatives || o.negative_examples || 0;
    const bits = [`Učí se z ${pos} ${pos === 1 ? "ukázky" : "ukázek"} a ${neg} ${neg === 1 ? "odmítnutí" : "odmítnutí"}`];
    if (L.features) bits.push(L.features);
    if (L.classifier) bits.push("naučený klasifikátor");
    if (L.auc != null) bits.push(`rozlišuje ${Math.round(L.auc * 100)} %`);
    let sub = bits.join(" · ");
    if (!L.classifier) sub += ". Až odmítnete první omyl, naučí se, čím se předmět liší od podobných věcí.";
    if (L.instance_error) sub += " DINOv2 se nepodařilo načíst — hledá se jen podle SigLIP 2.";
    $("#co-learn-sub").textContent = sub;
    $("#co-quick-btn").disabled = uncertain === 0;
  }

  // --- Rychlá kontrola: jedno nejisté místo po druhém, odpovědi klávesami ---

  const quick = { open: false, objectId: null, name: "", items: [], idx: 0, history: [], answered: 0, sinceScan: 0, busy: false };

  async function openQuickReview() {
    if (!co.current) return;
    Object.assign(quick, { open: true, objectId: co.current.id, name: co.current.name, items: [], idx: 0, history: [], answered: 0, sinceScan: 0, busy: false });
    $("#co-quick").classList.remove("hidden");
    $("#co-quick-q").textContent = `Je tohle „${quick.name}“?`;
    await loadQuickQueue();
  }

  async function closeQuickReview() {
    if (!quick.open) return;
    quick.open = false;
    $("#co-quick").classList.add("hidden");
    $("#co-quick-full").replaceChildren();
    if (quick.sinceScan > 0) startCoScan({ object_ids: [quick.objectId] });
    if (co.current) await refreshCoDetail(true);
  }

  function quickState(html) {
    const el = $("#co-quick-state");
    el.classList.toggle("hidden", !html);
    el.innerHTML = html || "";
  }

  async function loadQuickQueue() {
    quickState("Načítám nejistá místa…");
    try {
      const data = await apiJson(`/api/custom-objects/${quick.objectId}/matches?status=learn&limit=40`);
      quick.items = data.items;
      quick.idx = 0;
    } catch (e) {
      quickState(escHtml(e.message));
      return;
    }
    renderQuick();
  }

  function renderQuick() {
    const m = quick.items[quick.idx];
    $("#co-quick-progress").textContent = quick.answered ? `${quick.answered} ${quick.answered === 1 ? "odpověď" : quick.answered < 5 ? "odpovědi" : "odpovědí"}` : "";
    $("#co-quick-undo").disabled = !quick.history.length || quick.busy;
    const disabled = !m || quick.busy;
    $("#co-quick-yes").disabled = disabled;
    $("#co-quick-no").disabled = disabled;
    $("#co-quick-skip").disabled = disabled;
    if (!m) {
      quickState(`<strong>Hotovo — nic nejistého teď nezbývá.</strong><span class="muted-sm">${quick.answered ? "Díky, Findex se z odpovědí naučil a hledá znovu." : "Zkuste to po dalším hledání nebo po přidání fotek."}</span>`);
      return;
    }
    quickState("");
    const archiveOnline = !!(state.status && state.status.archive && state.status.archive.connected);
    const src = m.media_type === "photo" && archiveOnline && m.frame_id == null ? `/api/media/${m.media_id}/original` : thumbUrl(m.thumb_rel_path);
    $("#co-quick-file").textContent = m.media_type === "video" && m.timestamp_sec != null ? `${m.filename} · ▶ ${fmtDuration(m.timestamp_sec)}` : m.filename;
    $("#co-quick-score").textContent = `${m.is_auto ? "Zatím bere jako jisté" : "Návrh"} · ${Math.round(m.score * 100)} %`;
    const full = $("#co-quick-full");
    full.replaceChildren();
    const img = new Image();
    img.alt = "";
    img.addEventListener("load", () => {
      if (quick.items[quick.idx] !== m) return;
      const r = containRect(img.naturalWidth, img.naturalHeight, full.clientWidth, full.clientHeight);
      img.style.cssText = `left:${r.x}px;top:${r.y}px;width:${r.w}px;height:${r.h}px`;
      full.appendChild(img);
      if (m.bbox && m.bbox.length === 4) {
        const [x1, y1, x2, y2] = m.bbox;
        const box = document.createElement("span");
        box.className = "match-box";
        box.style.cssText = `left:${r.x + x1 * r.w}px;top:${r.y + y1 * r.h}px;width:${(x2 - x1) * r.w}px;height:${(y2 - y1) * r.h}px`;
        full.appendChild(box);
        drawQuickZoom(img, m.bbox);
      }
    }, { once: true });
    img.addEventListener("error", () => {
      if (img.src.includes("/original") && m.thumb_rel_path) img.src = thumbUrl(m.thumb_rel_path);
    });
    img.src = src;
    // další obrázek dopředu, ať je přechod okamžitý
    const nx = quick.items[quick.idx + 1];
    if (nx) new Image().src = nx.media_type === "photo" && archiveOnline && nx.frame_id == null ? `/api/media/${nx.media_id}/original` : thumbUrl(nx.thumb_rel_path);
  }

  function drawQuickZoom(img, bbox) {
    const cv = $("#co-quick-zoom");
    const ctx = cv.getContext("2d");
    const W = img.naturalWidth, H = img.naturalHeight;
    const [x1, y1, x2, y2] = bbox;
    const bw = (x2 - x1) * W, bh = (y2 - y1) * H;
    const side = Math.max(bw, bh) * 1.35;
    const cx = (x1 + x2) / 2 * W, cy = (y1 + y2) / 2 * H;
    ctx.fillStyle = "#0f1019";
    ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, cx - side / 2, cy - side / 2, side, side, 0, 0, cv.width, cv.height);
    const k = cv.width / side;
    ctx.strokeStyle = "rgba(245,165,28,0.9)";
    ctx.lineWidth = 2;
    ctx.strokeRect((x1 * W - (cx - side / 2)) * k, (y1 * H - (cy - side / 2)) * k, bw * k, bh * k);
  }

  async function answerQuick(decision) {
    const m = quick.items[quick.idx];
    if (!m || quick.busy) return;
    const card = $(".co-quick-card");
    card.classList.add(decision === "confirmed" ? "flash-yes" : "flash-no");
    setTimeout(() => card.classList.remove("flash-yes", "flash-no"), 220);
    // Hned na další kartu — odpověď se uloží na pozadí (fronta, při výpadku se zopakuje)
    quick.history.push(m);
    quick.answered += 1;
    quick.sinceScan += 1;
    quick.idx += 1;
    apiQueue
      .push(`/api/custom-objects/matches/${m.id}/decision`, { method: "POST", body: JSON.stringify({ decision }) })
      .catch((e) => {
        showToast(`${m.filename}: odpověď se neuložila — ${e.message}`, "err");
        quick.history = quick.history.filter((x) => x !== m);
        quick.answered = Math.max(0, quick.answered - 1);
      });
    if (quick.sinceScan >= 10 || quick.idx >= quick.items.length) await relearnQuick();
    else renderQuick();
  }

  async function relearnQuick() {
    if (!quick.sinceScan) return renderQuick();
    quick.busy = true;
    renderQuick();
    quickState(`<strong>Ukládám odpovědi…</strong><span class="muted-sm">Čeká ${apiQueue.pending}.</span>`);
    await apiQueue.idle();
    quickState(`<strong>Učím se z vašich odpovědí…</strong><span class="muted-sm">Přepočítávám „${escHtml(quick.name)}“ v celém archivu.</span>`);
    try {
      await apiJson("/api/custom-objects/scan", { method: "POST", body: JSON.stringify({ object_ids: [quick.objectId] }) });
      scheduleCoPoll();
      const t0 = Date.now();
      while (quick.open && Date.now() - t0 < 10 * 60 * 1000) {
        await new Promise((r) => setTimeout(r, 700));
        const st = await apiJson("/api/custom-objects/status");
        if (!st.running) break;
      }
      quick.sinceScan = 0;
    } catch (e) {
      showToast(e.message, "err"); // např. běží indexace — učení proběhne po ní
    }
    quick.busy = false;
    if (quick.open) await loadQuickQueue();
  }

  async function undoQuick() {
    if (quick.busy) return;
    const m = quick.history.pop();
    if (!m) return;
    try {
      await apiQueue.push(`/api/custom-objects/matches/${m.id}/decision`, { method: "POST", body: JSON.stringify({ decision: "clear" }) });
      quick.answered = Math.max(0, quick.answered - 1);
      quick.sinceScan = Math.max(1, quick.sinceScan);
      quick.items.splice(quick.idx, 0, m);
    } catch (e) {
      showToast(e.message, "err");
    }
    renderQuick();
  }

  async function loadCoMatches(reset = true) {
    if (!co.current) return;
    if (reset) {
      co.offset = 0;
      co.items = [];
    }
    const objId = co.current.id;
    const status = co.status;
    let data;
    try {
      data = await apiJson(`/api/custom-objects/${objId}/matches?status=${status}&limit=48&offset=${co.offset}`);
    } catch (e) {
      showToast(e.message, "err");
      return;
    }
    if (!co.current || co.current.id !== objId || co.status !== status) return;
    co.items = co.items.concat(data.items);
    co.total = data.total;
    co.offset = co.items.length;
    renderCoMatches(reset);
  }

  function renderCoMatches(reset) {
    const wrap = $("#co-matches");
    if (reset) wrap.innerHTML = "";
    if (!co.items.length) {
      const empty = {
        review: co.current && co.current.last_scan_at ? "Nic ke kontrole. 🎉" : "Hledání ještě neproběhlo — za chvíli tu budou návrhy.",
        found: "Zatím žádné jisté nálezy.",
        rejected: "Nic jste zatím neodmítli.",
      };
      wrap.innerHTML = `<div class="muted-sm">${escHtml(empty[co.status] || "")}</div>`;
    } else {
      const start = reset ? 0 : wrap.querySelectorAll(".co-match").length;
      co.items.slice(start).forEach((m) => wrap.appendChild(buildCoMatchCard(m)));
    }
    $("#co-more-row").classList.toggle("hidden", co.items.length >= co.total);
  }

  function buildCoMatchCard(m) {
    const card = document.createElement("div");
    card.className = "co-match";
    const pct = Math.round(m.score * 100);
    const isVideo = m.media_type === "video";
    card.innerHTML = `
      <div class="co-match-thumb" title="Otevřít">
        <div class="thumb-frame">${m.thumb_rel_path ? `<img src="${thumbUrl(m.thumb_rel_path)}" alt="" loading="lazy" />` : ""}</div>
        ${isVideo && m.timestamp_sec != null ? `<span class="co-match-time">▶ ${fmtDuration(m.timestamp_sec)}</span>` : ""}
      </div>
      <div class="co-match-info"><span title="${escHtml(m.rel_path)}">${escHtml(m.filename)}</span><span>${m.decision === "confirmed" ? "potvrzeno" : `${pct} %`}</span></div>
      <div class="co-match-actions">
        <button type="button" class="btn-secondary btn-yes${m.decision === "confirmed" ? " active" : ""}"><svg class="icon"><use href="#i-check"/></svg>Ano</button>
        <button type="button" class="btn-secondary btn-no${m.decision === "rejected" ? " active" : ""}"><svg class="icon"><use href="#i-x"/></svg>Ne</button>
      </div>`;
    const img = card.querySelector("img");
    const frame = card.querySelector(".thumb-frame");
    if (img && m.bbox && m.bbox.length === 4) {
      img.addEventListener("load", () => {
        const r = containRect(img.naturalWidth, img.naturalHeight, frame.clientWidth, frame.clientHeight);
        img.style.cssText = `position:absolute;left:${r.x}px;top:${r.y}px;width:${r.w}px;height:${r.h}px;max-width:none;max-height:none`;
        const box = document.createElement("span");
        box.className = "match-box";
        const [x1, y1, x2, y2] = m.bbox;
        box.style.cssText = `left:${r.x + x1 * r.w}px;top:${r.y + y1 * r.h}px;width:${(x2 - x1) * r.w}px;height:${(y2 - y1) * r.h}px`;
        frame.appendChild(box);
      }, { once: true });
    }
    card.querySelector(".co-match-thumb").addEventListener("click", () =>
      openLightboxByMediaId(m.media_id, m.timestamp_sec || 0, m.timestamp_sec != null ? [{ start_sec: m.timestamp_sec, end_sec: m.end_timestamp_sec ?? m.timestamp_sec }] : [])
    );
    const paint = () => {
      card.classList.toggle("decided", co.status !== "found" && m.decision !== null);
      card.querySelector(".btn-yes").classList.toggle("active", m.decision === "confirmed");
      card.querySelector(".btn-no").classList.toggle("active", m.decision === "rejected");
    };
    const decide = (decision) => {
      const prev = m.decision;
      const next = m.decision === decision ? "clear" : decision;
      // Okamžitě v UI; na server postupně přes frontu (rychlé klikání nic nezahltí)
      m.decision = next === "clear" ? null : next;
      paint();
      card.classList.add("saving");
      apiQueue
        .push(`/api/custom-objects/matches/${m.id}/decision`, { method: "POST", body: JSON.stringify({ decision: next }) })
        .then((obj) => {
          const idx = co.objects.findIndex((x) => x.id === obj.id);
          if (idx >= 0) co.objects[idx] = obj;
          if (co.current && co.current.id === obj.id) {
            co.current = obj;
            $("#co-count-review").textContent = obj.review;
            $("#co-count-found").textContent = obj.confirmed + obj.auto;
            $("#co-count-rejected").textContent = obj.rejected;
          }
          scheduleRescore(obj.id);
        })
        .catch((e) => {
          m.decision = prev;
          paint();
          showToast(`${m.filename}: ${e.message}`, "err");
        })
        .finally(() => card.classList.remove("saving"));
    };
    card.querySelector(".btn-yes").addEventListener("click", () => decide("confirmed"));
    card.querySelector(".btn-no").addEventListener("click", () => decide("rejected"));
    return card;
  }

  async function renameCoCurrent() {
    if (!co.current) return;
    const name = window.prompt("Nový název předmětu:", co.current.name);
    if (name === null || !name.trim() || name.trim() === co.current.name) return;
    try {
      await apiJson(`/api/custom-objects/${co.current.id}`, { method: "PATCH", body: JSON.stringify({ name: name.trim() }) });
      await loadCustomObjects();
      await refreshCoDetail(false);
      showToast("Přejmenováno");
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  async function deleteCoCurrent() {
    if (!co.current) return;
    if (!window.confirm(`Smazat předmět „${co.current.name}“? Fotky na disku zůstanou beze změny, jen se zapomene, co jste Findex naučili.`)) return;
    try {
      await apiJson(`/api/custom-objects/${co.current.id}`, { method: "DELETE" });
      co.current = null;
      await loadCustomObjects();
      renderObjectsView();
      showToast("Předmět smazán");
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  // --- Lightbox: rámečky a označování ---

  function setupAnnotations(d) {
    teardownAnnotations();
    mark.detail = d;
    mark.showFaces = false;
    const stage = $("#lb-stage");
    const mount = $("#lb-viewport") || stage;
    const overlay = document.createElement("div");
    overlay.className = "lb-overlay";
    overlay.id = "lb-overlay";
    mount.appendChild(overlay);
    mark.overlay = overlay;
    const media = $("#lb-video-player") || $("#lb-preview-img");
    if (media) {
      media.addEventListener("load", layoutOverlay);
      media.addEventListener("loadedmetadata", layoutOverlay);
      if (media.tagName === "VIDEO") {
        media.addEventListener("timeupdate", updateVideoAnnotations);
        media.addEventListener("seeked", updateVideoAnnotations);
      }
    }
    mark.ro = new ResizeObserver(layoutOverlay);
    mark.ro.observe(stage);
    overlay.addEventListener("pointerdown", onMarkPointerDown);
    $("#lb-mark-btn").classList.remove("active");
    const hasFaces = Array.isArray(d.face_boxes) && d.face_boxes.length > 0;
    const faceBtn = $("#lb-faces-btn");
    if (faceBtn) {
      faceBtn.classList.toggle("hidden", !hasFaces);
      faceBtn.classList.remove("active");
      faceBtn.setAttribute("aria-pressed", "false");
    }
    layoutOverlay();
    renderLightboxCustomSection(d);
  }

  function teardownAnnotations() {
    setMarkMode(false);
    mark.showFaces = false;
    lbFaceFocus.personId = null;
    lbFaceFocus.boxIdx = 0;
    lbFaceFocus.targetBox = null;
    const faceBtn = $("#lb-faces-btn");
    if (faceBtn) {
      faceBtn.classList.remove("active");
      faceBtn.setAttribute("aria-pressed", "false");
    }
    closeMarkPop();
    if (mark.ro) mark.ro.disconnect();
    mark.ro = null;
    if (mark.overlay) mark.overlay.remove();
    mark.overlay = null;
    mark.detail = null;
  }

  function setShowFaces(on) {
    const d = mark.detail;
    const hasFaces = Boolean(d && Array.isArray(d.face_boxes) && d.face_boxes.length > 0);
    mark.showFaces = Boolean(on) && hasFaces;
    const faceBtn = $("#lb-faces-btn");
    if (faceBtn) {
      faceBtn.classList.toggle("active", mark.showFaces);
      faceBtn.setAttribute("aria-pressed", mark.showFaces ? "true" : "false");
    }
    layoutOverlay();
  }

  function mediaContentRect() {
    const media = $("#lb-video-player") || $("#lb-preview-img");
    if (!media) return null;
    const natW = media.tagName === "VIDEO" ? media.videoWidth : media.naturalWidth;
    const natH = media.tagName === "VIDEO" ? media.videoHeight : media.naturalHeight;
    if (!natW || !natH) return null;
    // offsetLeft/Top/Width/Height jsou netransformované souřadnice uvnitř #lb-viewport,
    // takže zůstávají přesné i při CSS zoomu (transform: translate(...) scale(...)).
    const mw = media.offsetWidth;
    const mh = media.offsetHeight;
    if (!mw || !mh) return null;
    const r = containRect(natW, natH, mw, mh);
    return { x: media.offsetLeft + r.x, y: media.offsetTop + r.y, w: r.w, h: r.h };
  }

  function layoutOverlay() {
    const ov = mark.overlay;
    if (!ov) return;
    const r = mediaContentRect();
    if (!r) {
      ov.style.display = "none";
      return;
    }
    ov.style.display = "";
    Object.assign(ov.style, { left: `${r.x}px`, top: `${r.y}px`, width: `${r.w}px`, height: `${r.h}px` });
    drawAnnotations();
  }

  function boxStyle(b) {
    const [x1, y1, x2, y2] = b;
    return `left:${x1 * 100}%;top:${y1 * 100}%;width:${(x2 - x1) * 100}%;height:${(y2 - y1) * 100}%`;
  }

  function drawAnnotations() {
    const ov = mark.overlay;
    const d = mark.detail;
    if (!ov || !d) return;
    ov.querySelectorAll(".ann-box").forEach((el) => el.remove());
    const isVideo = d.media_type === "video";
    // Rámečky YOLO (jen u fotek, viditelné v režimu označování) — kliknutím „tohle je ve skutečnosti…“
    if (!isVideo) {
      for (const det of d.detections || []) {
        const el = document.createElement("div");
        el.className = `ann-box det${det.corrected ? " corrected" : ""}`;
        el.style.cssText = boxStyle(det.bbox);
        el.innerHTML = `<span class="ann-label">${escHtml(det.label_cs)} ${Math.round(det.confidence * 100)} %</span>`;
        el.title = `AI si myslí: ${det.label_cs}. Klikněte a napište, co to doopravdy je.`;
        el.addEventListener("pointerdown", (e) => e.stopPropagation());
        el.addEventListener("click", (e) => {
          e.stopPropagation();
          if (!mark.active) return;
          openMarkPop(det.bbox, { detection: det });
        });
        ov.appendChild(el);
      }
    }
    for (const c of d.custom_objects || []) {
      if (!c.bbox || c.bbox.length !== 4) continue;
      const el = document.createElement("div");
      el.className = "ann-box custom";
      el.style.cssText = boxStyle(c.bbox);
      el.dataset.ts = c.timestamp_sec ?? "";
      el.dataset.te = c.end_timestamp_sec ?? "";
      el.innerHTML = `<span class="ann-label">${escHtml(c.name)}</span>`;
      el.title = `${c.name}${c.confirmed ? " (potvrzeno)" : ` · shoda ${Math.round(c.score * 100)} %`}`;
      el.addEventListener("pointerdown", (e) => e.stopPropagation());
      el.addEventListener("click", (e) => {
        e.stopPropagation();
        openCustomPop(c);
      });
      ov.appendChild(el);
    }
    // Volitelné rámečky obličejů a jmen osob + zvýraznění osoby při kliknutí na její tag
    const focusPid = lbFaceFocus.personId;
    if (mark.showFaces || focusPid !== null) {
      for (const f of d.face_boxes || []) {
        if (!f.bbox || f.bbox.length !== 4) continue;
        const isFocusedTarget =
          focusPid !== null &&
          Number(f.person_id) === focusPid &&
          (lbFaceFocus.targetBox === f || !lbFaceFocus.targetBox);
        if (!mark.showFaces && !isFocusedTarget) continue;
        const el = document.createElement("div");
        el.className = `ann-box face${isFocusedTarget ? " focused" : ""}`;
        el.style.cssText = boxStyle(f.bbox);
        el.dataset.ts = f.timestamp_sec ?? "";
        el.dataset.personId = f.person_id ?? "";
        el.innerHTML = `<span class="ann-label">${escHtml(f.name)}</span>` +
          (f.face_id ? `<button type="button" class="ann-notface" title="Tohle není obličej — schovat a naučit se to" aria-label="Není obličej">✕</button>` : "");
        const nf = el.querySelector(".ann-notface");
        if (nf) {
          nf.addEventListener("click", async (e) => {
            e.stopPropagation();
            try {
              await markNotFace([f.face_id]);
              el.remove();
              refreshLightboxAnnotations();
            } catch (err) {
              showToast(`Nepodařilo se uložit: ${err.message}`, "err");
            }
          });
        }
        el.title = isFocusedTarget
          ? `${f.name} — klikněte mimo rámeček nebo stiskněte Esc pro oddálení`
          : (f.person_id ? `${f.name} — kliknutím zobrazíte všechny fotky této osoby` : f.name);
        el.addEventListener("pointerdown", (e) => e.stopPropagation());
        el.addEventListener("click", (e) => {
          e.stopPropagation();
          if (mark.active || !f.person_id) return;
          closeLightbox();
          filterByPerson(f.person_id);
        });
        ov.appendChild(el);
      }
    }
    updateVideoAnnotations();
  }

  function updateVideoAnnotations() {
    const v = $("#lb-video-player");
    if (!v || !mark.overlay) return;
    const t = v.currentTime;
    mark.overlay.querySelectorAll(".ann-box.custom").forEach((el) => {
      const ts = parseFloat(el.dataset.ts);
      const te = parseFloat(el.dataset.te);
      const visible = !Number.isNaN(ts) && t >= ts - 0.25 && t <= (Number.isNaN(te) ? ts : te) + 0.75;
      el.style.display = visible ? "" : "none";
    });
    mark.overlay.querySelectorAll(".ann-box.face").forEach((el) => {
      const ts = parseFloat(el.dataset.ts);
      if (Number.isNaN(ts)) {
        el.style.display = "";
        return;
      }
      if (el.classList.contains("focused") && v.paused) {
        el.style.display = "";
        return;
      }
      const visible = t >= ts - 0.5 && t <= ts + 0.75;
      el.style.display = visible ? "" : "none";
    });
  }

  function renderLightboxCustomSection(d) {
    const sec = $("#lb-custom-section");
    const wrap = $("#lb-custom");
    const seen = new Map();
    for (const c of d.custom_objects || []) if (!seen.has(c.object_id)) seen.set(c.object_id, c);
    sec.classList.toggle("hidden", !seen.size);
    wrap.innerHTML = "";
    for (const c of seen.values()) {
      const btn = document.createElement("button");
      btn.className = "obj-chip custom";
      btn.innerHTML = `<span class="chip-dot"></span><span>${escHtml(c.name)}</span>`;
      btn.title = "Zobrazit všechny fotky a videa s tímto předmětem";
      btn.onclick = () => {
        closeLightbox();
        filterByCustomObject(c.object_id);
      };
      wrap.appendChild(btn);
    }
  }

  function setMarkMode(on) {
    mark.active = Boolean(on) && Boolean(mark.overlay);
    if (mark.active && lbFaceFocus.personId !== null) clearLightboxPersonFocus();
    if (mark.overlay) mark.overlay.classList.toggle("marking", mark.active);
    $("#lb-mark-btn").classList.toggle("active", mark.active);
    $("#lb-mark-hint").classList.toggle("hidden", !mark.active);
    if (mark.active) {
      const v = $("#lb-video-player");
      if (v && !v.paused) v.pause();
      $("#lb-mark-hint").textContent = mark.detail && mark.detail.media_type === "video"
        ? "Video je zastavené — táhnutím orámujte předmět v tomto snímku · Esc zruší"
        : ((mark.detail && (mark.detail.detections || []).length)
          ? "Táhnutím orámujte předmět, nebo klikněte na rámeček, který AI pojmenovala špatně · Esc zruší"
          : "Táhnutím orámujte předmět · Esc zruší");
      layoutOverlay();
    } else if (mark.draft) {
      mark.draft.remove();
      mark.draft = null;
    }
  }

  function onMarkPointerDown(e) {
    if (!mark.active || e.button !== 0) return;
    closeMarkPop();
    const ov = mark.overlay;
    const r = ov.getBoundingClientRect();
    mark.start = { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height };
    if (mark.draft) mark.draft.remove();
    mark.draft = document.createElement("div");
    mark.draft.className = "ann-draft";
    ov.appendChild(mark.draft);
    ov.setPointerCapture(e.pointerId);
    const clamp = (v) => Math.max(0, Math.min(1, v));
    const cur = (ev) => [clamp((ev.clientX - r.left) / r.width), clamp((ev.clientY - r.top) / r.height)];
    const move = (ev) => {
      const [x, y] = cur(ev);
      const b = [Math.min(mark.start.x, x), Math.min(mark.start.y, y), Math.max(mark.start.x, x), Math.max(mark.start.y, y)];
      mark.draft.style.cssText = boxStyle(b);
      mark.draft.dataset.bbox = JSON.stringify(b);
    };
    const up = (ev) => {
      ov.removeEventListener("pointermove", move);
      ov.removeEventListener("pointerup", up);
      ov.removeEventListener("pointercancel", up);
      move(ev);
      const b = JSON.parse(mark.draft.dataset.bbox || "[0,0,0,0]");
      const pxW = (b[2] - b[0]) * r.width;
      const pxH = (b[3] - b[1]) * r.height;
      if (pxW < 10 || pxH < 10) {
        mark.draft.remove();
        mark.draft = null;
        return;
      }
      openMarkPop(b, {});
    };
    ov.addEventListener("pointermove", move);
    ov.addEventListener("pointerup", up);
    ov.addEventListener("pointercancel", up);
  }

  function placePop(pop, bbox) {
    const stage = $("#lb-stage");
    const vp = $("#lb-viewport");
    const r = mediaContentRect();
    stage.appendChild(pop);
    if (!r) return;
    const ox = vp ? vp.offsetLeft : 0;
    const oy = vp ? vp.offsetTop : 0;
    const rx = ox + r.x;
    const ry = oy + r.y;
    const sw = stage.clientWidth;
    const sh = stage.clientHeight;
    const pw = pop.offsetWidth;
    const ph = pop.offsetHeight;
    let left = rx + bbox[2] * r.w + 12;
    if (left + pw > sw - 8) left = rx + bbox[0] * r.w - pw - 12;
    if (left < 8) left = Math.min(sw - pw - 8, Math.max(8, rx + bbox[0] * r.w));
    let top = ry + bbox[1] * r.h;
    if (left === Math.max(8, rx + bbox[0] * r.w) || left === sw - pw - 8) top = ry + bbox[3] * r.h + 12;
    top = Math.max(8, Math.min(sh - ph - 8, top));
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;
  }

  function closeMarkPop() {
    if (mark.pop) mark.pop.remove();
    mark.pop = null;
  }

  function openMarkPop(bbox, { detection = null } = {}) {
    closeMarkPop();
    const d = mark.detail;
    if (!d) return;
    if (detection) {
      if (mark.draft) mark.draft.remove();
      mark.draft = document.createElement("div");
      mark.draft.className = "ann-draft";
      mark.draft.style.cssText = boxStyle(bbox);
      mark.overlay.appendChild(mark.draft);
    }
    const pop = document.createElement("div");
    pop.className = "mark-pop";
    pop.setAttribute("role", "dialog");
    pop.setAttribute("aria-label", "Pojmenovat předmět");
    const quick = co.objects.slice(0, 6);
    pop.innerHTML = `
      <h5>Co to je?</h5>
      <p class="muted-xs">${detection ? `AI si myslí „${escHtml(detection.label_cs)}“. Napište, co to doopravdy je.` : "Findex si to zapamatuje a najde to i na dalších fotkách a ve videích."}</p>
      <input type="text" class="input-sm" list="co-names" maxlength="80" placeholder="např. Voltino TriSense senzor" autocomplete="off" />
      ${quick.length ? `<div class="mark-quick">${quick.map((o) => `<button type="button" class="obj-chip custom" data-name="${escHtml(o.name)}"><span class="chip-dot"></span><span>${escHtml(o.name)}</span></button>`).join("")}</div>` : ""}
      <div class="mark-actions">
        <button type="button" class="btn-ghost" data-act="cancel">Zrušit</button>
        <button type="button" class="btn-primary" data-act="save"><svg class="icon"><use href="#i-search"/></svg>Uložit a najít</button>
      </div>`;
    placePop(pop, bbox);
    mark.pop = pop;
    const input = pop.querySelector("input");
    input.focus();
    pop.addEventListener("pointerdown", (e) => e.stopPropagation());
    pop.querySelectorAll(".mark-quick .obj-chip").forEach((b) =>
      b.addEventListener("click", () => {
        input.value = b.dataset.name;
        input.focus();
      })
    );
    const save = async (btn) => {
      const name = input.value.trim();
      if (!name) {
        input.focus();
        showToast("Napište, co to je.", "err");
        return;
      }
      const video = $("#lb-video-player");
      await withBusy(btn, async () => {
        try {
          const obj = await apiJson("/api/custom-objects/examples", {
            method: "POST",
            body: JSON.stringify({
              media_id: d.id,
              bbox,
              name,
              detection_id: detection ? detection.id : null,
              timestamp_sec: video ? video.currentTime : null,
            }),
          });
          closeMarkPop();
          setMarkMode(false);
          const lowRes = obj.from_original === false ? " (z náhledu — pro přesnost připojte disk)" : "";
          showToast(obj.scan_blocked
            ? `Uloženo „${obj.name}“${lowRes}. ${obj.scan_blocked}`
            : `Uloženo „${obj.name}“${lowRes} — hledám ho v celém archivu…`);
          await loadCustomObjects();
          scheduleCoPoll();
          await refreshLightboxAnnotations();
        } catch (e) {
          showToast(e.message, "err");
        }
      });
    };
    pop.querySelector('[data-act="save"]').addEventListener("click", (e) => save(e.currentTarget));
    pop.querySelector('[data-act="cancel"]').addEventListener("click", () => {
      closeMarkPop();
      if (mark.draft) {
        mark.draft.remove();
        mark.draft = null;
      }
    });
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        save(pop.querySelector('[data-act="save"]'));
      }
    });
  }

  function openCustomPop(c) {
    closeMarkPop();
    const pop = document.createElement("div");
    pop.className = "mark-pop";
    pop.innerHTML = `
      <h5>${escHtml(c.name)}</h5>
      <p class="muted-xs">${c.confirmed ? "Potvrzeno vámi." : `Findex si je jistý na ${Math.round(c.score * 100)} %.`}</p>
      <div class="mark-actions">
        <button type="button" class="btn-ghost btn-no" data-act="reject">Tohle není ${escHtml(c.name)}</button>
        <button type="button" class="btn-secondary" data-act="all">Zobrazit všechny</button>
      </div>`;
    placePop(pop, c.bbox);
    mark.pop = pop;
    pop.addEventListener("pointerdown", (e) => e.stopPropagation());
    pop.querySelector('[data-act="all"]').addEventListener("click", () => {
      closeLightbox();
      filterByCustomObject(c.object_id);
    });
    pop.querySelector('[data-act="reject"]').addEventListener("click", async (e) => {
      await withBusy(e.currentTarget, async () => {
        try {
          await apiJson(`/api/custom-objects/matches/${c.match_id}/decision`, {
            method: "POST",
            body: JSON.stringify({ decision: "rejected" }),
          });
          closeMarkPop();
          showToast(`Díky — „${c.name}“ se tu už nezobrazí a Findex se z toho poučí.`);
          scheduleRescore(c.object_id);
          await loadCustomObjects();
          await refreshLightboxAnnotations();
        } catch (err) {
          showToast(err.message, "err");
        }
      });
    });
  }

  async function refreshLightboxAnnotations() {
    const d = mark.detail;
    if (!d) return;
    try {
      const fresh = await apiJson(`/api/media/${d.id}`);
      if (!mark.detail || mark.detail.id !== d.id) return;
      mark.detail.detections = fresh.detections;
      mark.detail.custom_objects = fresh.custom_objects;
      if (state.lightboxDetail) {
        state.lightboxDetail.detections = fresh.detections;
        state.lightboxDetail.custom_objects = fresh.custom_objects;
        state.lightboxDetail.objects = fresh.objects;
      }
      drawAnnotations();
      renderLightboxCustomSection(mark.detail);
      renderLightboxObjects(fresh);
    } catch (_) {}
  }

  function bindCustomObjectEvents() {
    $("#lb-mark-btn").addEventListener("click", () => {
      closeMarkPop();
      setMarkMode(!mark.active);
    });
    const facesBtn = $("#lb-faces-btn");
    if (facesBtn) {
      facesBtn.addEventListener("click", () => setShowFaces(!mark.showFaces));
    }
    const bwBtn = $("#lb-bw-btn");
    if (bwBtn) {
      bwBtn.addEventListener("click", () => setLightboxBw(!state.lightboxBw));
    }
    $("#co-back").addEventListener("click", closeCoDetail);
    $("#co-show-gallery").addEventListener("click", () => co.current && filterByCustomObject(co.current.id));
    $("#co-rename").addEventListener("click", renameCoCurrent);
    $("#co-delete").addEventListener("click", deleteCoCurrent);
    $("#co-thorough").addEventListener("click", (e) =>
      co.current && startCoScan({ object_ids: [co.current.id], thorough: true }, e.currentTarget)
    );
    $("#btn-co-rescan").addEventListener("click", (e) => startCoScan({}, e.currentTarget));
    $("#co-job-stop").addEventListener("click", async () => {
      try {
        await apiJson("/api/custom-objects/stop", { method: "POST" });
      } catch (_) {}
    });
    $("#co-more").addEventListener("click", (e) => withBusy(e.currentTarget, () => loadCoMatches(false)));
    $$("#co-tabs .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        co.status = b.dataset.status;
        $$("#co-tabs .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
        refreshCoDetail(true);
      })
    );
    $("#co-quick-btn").addEventListener("click", openQuickReview);
    $("#co-quick-close").addEventListener("click", closeQuickReview);
    $("#co-quick").addEventListener("click", (e) => {
      if (e.target.id === "co-quick") closeQuickReview();
    });
    $("#co-quick-yes").addEventListener("click", () => answerQuick("confirmed"));
    $("#co-quick-no").addEventListener("click", () => answerQuick("rejected"));
    $("#co-quick-skip").addEventListener("click", () => {
      quick.idx += 1;
      if (quick.idx >= quick.items.length) relearnQuick();
      else renderQuick();
    });
    $("#co-quick-undo").addEventListener("click", undoQuick);
    document.addEventListener(
      "keydown",
      (e) => {
        if (!quick.open || e.ctrlKey || e.metaKey || e.altKey) return;
        const k = e.key.toLowerCase();
        const act = {
          a: "yes", arrowright: "yes", n: "no", arrowleft: "no", " ": "skip", s: "skip",
          z: "undo", backspace: "undo", escape: "close",
        }[k];
        if (!act) return;
        e.preventDefault();
        e.stopImmediatePropagation();
        if (act === "close") closeQuickReview();
        else if (act === "undo") undoQuick();
        else if (!quick.busy) $({ yes: "#co-quick-yes", no: "#co-quick-no", skip: "#co-quick-skip" }[act]).click();
      },
      true
    );
    $("#co-sens").addEventListener("input", (e) => {
      const val = parseInt(e.target.value, 10);
      clearTimeout(co.sensTimer);
      co.sensTimer = setTimeout(async () => {
        if (!co.current) return;
        try {
          await apiJson(`/api/custom-objects/${co.current.id}`, { method: "PATCH", body: JSON.stringify({ sensitivity: val }) });
          await loadCustomObjects();
          await refreshCoDetail(true);
        } catch (err) {
          showToast(err.message, "err");
        }
      }, 350);
    });
    // Esc / M / F v lightboxu — zachytit dřív než obecný handler (zavření lightboxu)
    document.addEventListener(
      "keydown",
      (e) => {
        if ($("#lightbox-modal").classList.contains("hidden")) return;
        const typing = e.target instanceof HTMLElement && e.target.matches("input, textarea");
        if (e.key === "Escape" && (mark.pop || mark.active)) {
          e.stopImmediatePropagation();
          e.preventDefault();
          if (mark.pop) {
            closeMarkPop();
            if (mark.draft) {
              mark.draft.remove();
              mark.draft = null;
            }
          } else setMarkMode(false);
          return;
        }
        if (typing) return; // obecný handler psaní do políček ignoruje
        if ((e.key === "m" || e.key === "M") && !e.ctrlKey && !e.metaKey && !e.altKey && mark.overlay) {
          e.preventDefault();
          closeMarkPop();
          setMarkMode(!mark.active);
        } else if ((e.key === "f" || e.key === "F") && !e.ctrlKey && !e.metaKey && !e.altKey && mark.detail && (mark.detail.face_boxes || []).length) {
          e.preventDefault();
          setShowFaces(!mark.showFaces);
        } else if ((e.key === "b" || e.key === "B") && !e.ctrlKey && !e.metaKey && !e.altKey) {
          e.preventDefault();
          setLightboxBw(!state.lightboxBw);
        } else if (!e.ctrlKey && !e.metaKey && !e.altKey && !mark.active && lbClip.detail) {
          const k = e.key.toLowerCase();
          if (k === "i" && lbClip.isVideo) { e.preventDefault(); markLbPoint("in"); }
          else if (k === "o" && lbClip.isVideo) { e.preventDefault(); markLbPoint("out"); }
          else if (k === "p") { e.preventDefault(); addLbClip(); }
          else if (k === "s") { e.preventDefault(); findSimilarFromLightbox(); }
          else if (k === "k") { e.preventDefault(); addLbToCollection($("#lb-collect-btn")); }
        }
      },
      true
    );
  }

  // --- Záložka Lidé ---

  const personZoom = { person: null, faces: [], activeIdx: 0 };

  function closePersonZoomModal() {
    $("#person-zoom-modal").classList.add("hidden");
    personZoom.person = null;
    personZoom.faces = [];
    personZoom.activeIdx = 0;
  }

  function renderPersonZoomActive() {
    const p = personZoom.person;
    if (!p) return;
    const face = personZoom.faces[personZoom.activeIdx] || null;
    const imgEl = $("#person-zoom-img");
    const capEl = $("#person-zoom-caption");
    const openBtn = $("#person-zoom-open-photo");
    const crop = face ? face.crop_rel_path : p.cover_crop;
    if (crop) {
      imgEl.src = faceUrl(crop);
      imgEl.alt = p.name;
      imgEl.classList.remove("hidden");
    } else {
      imgEl.src = "";
      imgEl.classList.add("hidden");
    }
    if (face) {
      const dateStr = face.taken_at ? ` · ${face.taken_at.slice(0, 10)}` : "";
      capEl.textContent = `${face.filename}${dateStr}`;
      openBtn.classList.remove("hidden");
    } else {
      capEl.textContent = p.cover_crop ? "Úvodní fotka obličeje" : "Bez náhledu obličeje";
      openBtn.classList.add("hidden");
    }
    const thumbsEl = $("#person-zoom-thumbs");
    thumbsEl.innerHTML = "";
    if (personZoom.faces.length > 1) {
      personZoom.faces.forEach((f, idx) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = `person-zoom-thumb${idx === personZoom.activeIdx ? " active" : ""}`;
        b.title = f.filename;
        b.innerHTML = `<img src="${faceUrl(f.crop_rel_path)}" alt="" loading="lazy" />`;
        b.addEventListener("click", () => {
          personZoom.activeIdx = idx;
          renderPersonZoomActive();
        });
        thumbsEl.appendChild(b);
      });
    }
  }

  // --- „Tohle není obličej“: ruční opravy, ze kterých se Findex učí ---
  async function markNotFace(faceIds) {
    const res = await apiQueue.push("/api/faces/not-face", { method: "POST", body: JSON.stringify({ face_ids: faceIds }) });
    showToast(faceIds.length === 1 ? "Označeno — tohle není obličej. Podobné chyby se schovají samy." : `Označeno ${faceIds.length} výřezů jako ne-obličeje.`);
    loadFaceSuspectsBadge();
    return res;
  }

  async function loadFaceSuspectsBadge() {
    const bar = $("#face-suspects-bar");
    if (!bar) return;
    try {
      const d = await apiJson("/api/faces/suspects?limit=1");
      const n = d.total || 0;
      bar.classList.toggle("hidden", n === 0);
      $("#face-suspects-count").textContent = n.toLocaleString("cs-CZ");
      $("#face-learning-info").textContent = d.learning
        ? `Naučeno z ${d.learning.user_not_face} oprav.`
        : "";
    } catch (_) {
      bar.classList.add("hidden");
    }
  }

  const suspectsUi = { items: [], offset: 0, total: 0 };

  async function openFaceSuspects(reset = true) {
    if (reset) {
      suspectsUi.items = [];
      suspectsUi.offset = 0;
    }
    $("#face-suspects-modal").classList.remove("hidden");
    try {
      const d = await apiJson(`/api/faces/suspects?limit=120&offset=${suspectsUi.offset}`);
      suspectsUi.total = d.total;
      suspectsUi.items = suspectsUi.items.concat(d.items || []);
      suspectsUi.offset = suspectsUi.items.length;
      renderFaceSuspects();
    } catch (e) {
      showToast(`Chyba: ${e.message}`, "err");
    }
  }

  function renderFaceSuspects() {
    const grid = $("#face-suspects-grid");
    grid.innerHTML = "";
    $("#face-suspects-summary").textContent = suspectsUi.total
      ? `${suspectsUi.total.toLocaleString("cs-CZ")} výřezů vypadá jako chyba detektoru. Výchozí volba je „není obličej“ — opravte jen skutečné obličeje.`
      : "Nic ke kontrole.";
    suspectsUi.items.forEach((it) => {
      const card = document.createElement("div");
      card.className = "suspect-card";
      card.innerHTML = `<img src="${faceUrl(it.crop_rel_path)}" alt="" loading="lazy" />
        <div class="suspect-meta muted-xs" title="${escHtml(it.filename)}">${escHtml(it.reason || "")} · ${Math.round((it.prob || 0) * 100)} %</div>
        <div class="suspect-actions">
          <button type="button" class="btn-ghost btn-xs" data-act="face" title="Je to skutečný obličej — vrátit">Je obličej</button>
          <button type="button" class="btn-ghost btn-xs" data-act="open" title="Otevřít fotku">Fotka</button>
        </div>`;
      card.querySelector('[data-act="face"]').onclick = async () => {
        try {
          await apiQueue.push("/api/faces/is-face", { method: "POST", body: JSON.stringify({ face_ids: [it.face_id] }) });
          suspectsUi.items = suspectsUi.items.filter((x) => x !== it);
          suspectsUi.total -= 1;
          renderFaceSuspects();
          loadFaceSuspectsBadge();
        } catch (e) {
          showToast(`Chyba: ${e.message}`, "err");
        }
      };
      card.querySelector('[data-act="open"]').onclick = () => {
        $("#face-suspects-modal").classList.add("hidden");
        openLightboxByMediaId(it.media_id, it.timestamp_sec || 0, [], false);
      };
      grid.appendChild(card);
    });
    $("#face-suspects-more").classList.toggle("hidden", suspectsUi.items.length >= suspectsUi.total);
  }

  async function confirmAllSuspects() {
    const ids = suspectsUi.items.map((x) => x.face_id);
    if (!ids.length) return;
    try {
      await markNotFace(ids);
      openFaceSuspects(true);
    } catch (e) {
      showToast(`Chyba: ${e.message}`, "err");
    }
  }

  async function openPersonZoomModal(person) {
    personZoom.person = person;
    personZoom.faces = [];
    personZoom.activeIdx = 0;
    $("#person-zoom-name").textContent = person.name;
    $("#person-zoom-counts").textContent = `${person.photo_count} fotek · ${person.video_count} videí`;
    renderPersonZoomActive();
    $("#person-zoom-modal").classList.remove("hidden");
    try {
      const data = await apiJson(`/api/persons/${person.id}/faces?limit=24`);
      if (!personZoom.person || personZoom.person.id !== person.id) return;
      personZoom.faces = data.faces || [];
      personZoom.activeIdx = 0;
      renderPersonZoomActive();
    } catch (_) {}
  }

  /**
   * Úpravy osob (sloučení, přejmenování, skrytí) se na obrazovce projeví hned a na server jdou po jedné.
   * Seznam načtený mezitím by už sloučené osoby vrátil zpět: proto se zahodí a načte se až po poslední úpravě.
   */
  const peopleSync = { epoch: 0, mergedInto: new Map(), done: 0, lastName: "", timer: null };

  function resolvePersonId(id) {
    while (peopleSync.mergedInto.has(id)) id = peopleSync.mergedInto.get(id);
    return id;
  }

  /** Načte data osob; vrátí null, když je mezitím předběhla úprava (nové načtení se naplánuje samo). */
  async function fetchPeopleData(url) {
    const epoch = peopleSync.epoch;
    if (!apiQueue.pending) {
      const data = await apiJson(url);
      if (!apiQueue.pending && epoch === peopleSync.epoch) return data;
    }
    schedulePeopleReload();
    return null;
  }

  async function loadPeople() {
    const includeHidden = $("#toggle-hidden-people").checked;
    try {
      const data = await fetchPeopleData(`/api/persons?include_hidden=${includeHidden}`);
      if (!data) return;
      state.people.items = data.persons || [];
      renderPeopleGrid();
      loadPersonSuggestions();
      loadFaceSuspectsBadge();
    } catch (e) {
      showToast(`Chyba načtení osob: ${e.message}`, "err");
    }
  }

  const pairKey = (pair) => [Math.min(pair.target.id, pair.source.id), Math.max(pair.target.id, pair.source.id)].join(":");

  async function loadPersonSuggestions() {
    try {
      const data = await fetchPeopleData("/api/persons/suggestions?min_similarity=0.42&limit=12");
      if (!data) return;
      // Zobrazené návrhy zůstanou na svém místě, nové přibudou na konec (ať tlačítko neuteče pod myší)
      const order = new Map((state.people.suggestions || []).map((p, i) => [pairKey(p), i]));
      const pos = (p) => order.get(pairKey(p)) ?? Infinity;
      state.people.suggestions = (data.suggestions || []).sort((a, b) => (pos(a) === pos(b) ? 0 : pos(a) - pos(b)));
    } catch (_) {
      state.people.suggestions = [];
    }
    renderPersonSuggestions();
  }

  /** Srovná děti kontejneru podle seznamu a nezměněné karty nechá být (nebliká a stíhá i stovky osob). */
  function reconcileCards(box, list, keyOf, sigOf, build) {
    const old = new Map([...box.children].map((el) => [el.dataset.key, el]));
    let at = box.firstElementChild;
    for (const item of list) {
      const key = String(keyOf(item));
      const sig = sigOf(item);
      let el = old.get(key);
      old.delete(key);
      if (!el || el.cardSig !== sig) {
        const fresh = build(item);
        fresh.dataset.key = key;
        fresh.cardSig = sig;
        if (el) {
          if (at === el) at = fresh;
          el.replaceWith(fresh);
        }
        el = fresh;
      }
      if (el === at) at = at.nextElementSibling;
      else box.insertBefore(el, at);
    }
    old.forEach((el) => el.remove());
  }

  function renderPersonSuggestions() {
    const box = $("#people-suggestions");
    const listEl = $("#people-suggestions-list");
    if (!box || !listEl) return;
    const active = (state.people.suggestions || []).filter((pair) => {
      return !state.people.dismissedPairs.has(pairKey(pair));
    });
    box.classList.toggle("hidden", !active.length);
    reconcileCards(listEl, active, pairKey, JSON.stringify, (pair) => {
      const key = pairKey(pair);
      const card = document.createElement("div");
      card.className = "suggest-pair";
      const simPct = Math.round((pair.similarity || 0) * 100);
      const renderSide = (p, side) => `
        <div class="suggest-person">
          <button type="button" class="suggest-person-avatar-btn" data-side="${side}" title="Zvětšit obličej">
            ${p.cover_crop ? `<img src="${faceUrl(p.cover_crop)}" alt="${escHtml(p.name)}" loading="lazy" />` : `<div class="suggest-avatar-empty"></div>`}
          </button>
          <div class="suggest-person-meta">
            <div class="suggest-person-name" title="${escHtml(p.name)}">${escHtml(p.name)}</div>
            <div class="suggest-person-count">${p.photo_count} fotek · ${p.video_count} videí</div>
          </div>
        </div>`;
      card.innerHTML = `
        <div class="suggest-pair-faces">
          ${renderSide(pair.target, "target")}
          <span class="suggest-sim" title="Vizuální podobnost obličejů">${simPct} %</span>
          ${renderSide(pair.source, "source")}
        </div>
        <div class="suggest-pair-actions">
          <button type="button" class="btn-ghost btn-xs act-dismiss">Nejsou stejní</button>
          <button type="button" class="btn-primary btn-xs act-merge-pair">Sloučit do jedné</button>
        </div>
      `;
      card.querySelector('[data-side="target"]').addEventListener("click", () => openPersonZoomModal(pair.target));
      card.querySelector('[data-side="source"]').addEventListener("click", () => openPersonZoomModal(pair.source));
      card.querySelector(".act-dismiss").addEventListener("click", () => {
        state.people.dismissedPairs.add(key);
        try {
          localStorage.setItem("findex.dismissedPairs", JSON.stringify([...state.people.dismissedPairs].slice(-3000)));
        } catch (_) {}
        renderPersonSuggestions();
      });
      card.querySelector(".act-merge-pair").addEventListener("click", () => queueMerge(pair.target.id, [pair.source.id]));
      return card;
    });
  }

  function schedulePeopleReload() {
    clearTimeout(peopleSync.timer);
    peopleSync.timer = setTimeout(async () => {
      if (apiQueue.pending > 0) return schedulePeopleReload();
      if (peopleSync.done) {
        showToast(peopleSync.done === 1 ? `Sloučeno do osoby „${peopleSync.lastName}“` : `Sloučení hotová: ${peopleSync.done}`);
        peopleSync.done = 0;
      }
      await Promise.all([loadPeople(), loadFacets(), loadStatus()]);
    }, 1200);
  }

  /** Změna osob: hned na obrazovku, na server do fronty, seznam se obnoví až po poslední úpravě. */
  function queuePeopleChange(url, options, errText, onOk, onFail = () => {}) {
    peopleSync.epoch += 1;
    renderPersonSuggestions();
    renderPeopleGrid();
    schedulePeopleReload();
    return apiQueue
      .push(url, options)
      .then(onOk)
      .catch((e) => {
        onFail();
        showToast(`${errText}: ${e.message}`, "err");
      })
      .finally(schedulePeopleReload);
  }

  /** Sloučení osob ze všech míst (návrhy, okno Sloučit, výběr více osob, přejmenování na existující jméno). */
  function queueMerge(targetId, sourceIds, newName = null) {
    const target = resolvePersonId(targetId);
    const sources = [...new Set(sourceIds.map(resolvePersonId))].filter((id) => id !== target);
    if (!sources.length) return;
    const items = state.people.items || [];
    const gone = items.filter((p) => sources.includes(p.id));
    const old = items.find((p) => p.id === target);
    const named = [old, ...gone].find((p) => p && p.is_named);
    const name = newName || (named || old || { name: "" }).name;
    const sum = (k) => [old, ...gone].reduce((n, p) => n + ((p && p[k]) || 0), 0);
    const merged = old && {
      ...old, name, is_named: Boolean(newName || named), is_hidden: false,
      photo_count: sum("photo_count"), video_count: sum("video_count"), media_count: sum("media_count"),
    };
    sources.forEach((id) => peopleSync.mergedInto.set(id, target));
    state.people.items = items.filter((p) => !sources.includes(p.id)).map((p) => (p.id === target ? merged : p));
    state.people.mergeSelection = [...new Set(state.people.mergeSelection.map(resolvePersonId))];
    // Zbylé návrhy: kdo ukazoval na sloučenou osobu, teď ukazuje na cíl (opakované dvojice a cíl–cíl zmizí)
    const seen = new Set();
    const side = (p) => (resolvePersonId(p.id) === target ? { ...p, ...merged, id: target } : p);
    state.people.suggestions = (state.people.suggestions || [])
      .map((p) => ({ ...p, target: side(p.target), source: side(p.source) }))
      .filter((p) => p.target.id !== p.source.id && !seen.has(pairKey(p)) && seen.add(pairKey(p)));
    queuePeopleChange(
      "/api/persons/merge",
      { method: "POST", body: JSON.stringify({ target_id: target, source_ids: sources, new_name: newName }) },
      "Sloučení se nepovedlo",
      (res) => {
        peopleSync.done += 1;
        peopleSync.lastName = res.target_name || name;
      },
      () => sources.forEach((id) => peopleSync.mergedInto.delete(id))
    ).then(updateMergeBanner);
  }

  async function dissolvePerson(p) {
    const norm = (t) => String(t || "").normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().trim().replace(/\s+/g, " ");
    const same = (state.people.items || []).filter((x) => norm(x.name) === norm(p.name));
    let body;
    if (p.is_named && same.length > 1) {
      const all = confirm(
        `Osob se jménem „${p.name}“ je ${same.length}.\n\nOK = rozpustit VŠECHNY (${same.length})\nZrušit = jen tuto jednu`
      );
      body = all ? { name: p.name } : { person_ids: [p.id] };
    } else {
      body = { person_ids: [p.id] };
    }
    const label = body.name ? `všechny osoby „${p.name}“` : `osobu „${p.name}“`;
    if (!confirm(`Rozpustit ${label}?\n\nFotky ani obličeje se nesmažou — jen se zruší přiřazení. Při příštím seskupení osob se obličeje rozdělí znovu (k jiným pojmenovaným osobám nebo do nových skupin).`)) return;
    try {
      const r = await apiQueue.push("/api/persons/dissolve", { method: "POST", body: JSON.stringify(body) });
      showToast(`Rozpuštěno ${r.dissolved} ${r.dissolved === 1 ? "osoba" : "osob"} — uvolněno ${r.faces_released.toLocaleString("cs-CZ")} obličejů.`);
      await Promise.all([loadPeople(), loadFacets(), loadStatus()]);
    } catch (e) {
      showToast(`Rozpuštění se nepovedlo: ${e.message}`, "err");
    }
  }

  /** Tlačítko pod dlouhým seznamem karet: velký archiv má tisíce osob i akcí a vykreslit je naráz by zdržovalo. */
  function renderShowMore(sel, total, shown, onMore) {
    const btn = $(sel);
    btn.classList.toggle("hidden", shown >= total);
    btn.textContent = `Zobrazit další (zbývá ${(total - shown).toLocaleString("cs-CZ")})`;
    btn.onclick = onMore;
  }

  const CARDS_STEP = 300;

  function renderPeopleGrid() {
    const grid = $("#people-grid");
    const q = ($("#people-search-input").value || "").trim().toLowerCase();
    const found = state.people.items.filter((p) => !q || p.name.toLowerCase().includes(q));
    const list = found.slice(0, state.people.shown || CARDS_STEP);
    renderShowMore("#people-more", found.length, list.length, () => {
      state.people.shown = list.length + CARDS_STEP;
      renderPeopleGrid();
    });

    $("#people-empty").classList.toggle("hidden", list.length > 0);
    const sigOf = (p) => JSON.stringify([p, state.people.mergeMode, Math.min(state.people.mergeSelection.indexOf(p.id), 1)]);
    reconcileCards(grid, list, (p) => p.id, sigOf, (p) => {
      const selIdx = state.people.mergeSelection.indexOf(p.id);
      const card = document.createElement("div");
      card.className = `person-card${selIdx >= 0 ? " selected" : ""}${p.is_hidden ? " hidden-person" : ""}`;

      const badge =
        selIdx === 0
          ? `<span class="merge-order-badge">Cíl</span>`
          : selIdx > 0
          ? `<span class="merge-order-badge">+Sloučit</span>`
          : "";

      card.innerHTML = `
        ${badge}
        <button type="button" class="person-avatar-btn" title="${state.people.mergeMode ? "Vybrat ke sloučení" : "Zvětšit úvodní fotku obličeje"}">
          ${
            p.cover_crop
              ? `<img class="person-avatar" src="${faceUrl(p.cover_crop)}" alt="${escHtml(p.name)}" loading="lazy" />`
              : `<div class="person-avatar"></div>`
          }
        </button>
        <div class="person-name">${escHtml(p.name)}</div>
        <div class="person-counts">${p.photo_count} fotek · ${p.video_count} videí</div>
        <div class="person-card-actions">
          <button type="button" class="btn-card-sm act-gallery" title="Zobrazit všechny fotky a videa této osoby">Fotky</button>
          <button type="button" class="btn-card-sm act-rename">Přejmenovat</button>
          <button type="button" class="btn-card-sm act-merge" title="Sloučit tuto osobu s jinou">Sloučit</button>
          <button type="button" class="btn-card-sm act-hide">${p.is_hidden ? "Obnovit" : "Skrýt šum"}</button>
          <button type="button" class="btn-card-sm act-dissolve" title="Zrušit tuto osobu — obličeje zůstanou, jen bez přiřazení (při příštím seskupení se rozdělí znovu)">Rozpustit</button>
          ${p.is_named ? "" : '<button type="button" class="btn-card-sm act-notface" title="Tahle „osoba“ jsou samé předměty, vzory nebo sochy — schovat a naučit se to">Nejsou obličeje</button>'}
        </div>
      `;

      const handlePrimaryClick = () => {
        if (state.people.mergeMode) {
          const i = state.people.mergeSelection.indexOf(p.id);
          if (i >= 0) state.people.mergeSelection.splice(i, 1);
          else state.people.mergeSelection.push(p.id);
          updateMergeBanner();
          renderPeopleGrid();
        } else {
          openPersonZoomModal(p);
        }
      };

      card.querySelector(".person-avatar-btn").onclick = handlePrimaryClick;
      if (state.people.mergeMode) {
        card.onclick = (e) => {
          if (e.target.closest(".person-card-actions")) return;
          handlePrimaryClick();
        };
      }

      const notFaceBtn = card.querySelector(".act-notface");
      if (notFaceBtn) {
        notFaceBtn.onclick = async () => {
          if (!confirm(`Opravdu „${p.name}“ nejsou obličeje? Výřezy se schovají a Findex se z nich naučí poznávat podobné chyby.`)) return;
          peopleSync.epoch += 1;
          state.people.items = state.people.items.filter((x) => x.id !== p.id);
          card.remove();
          try {
            const r = await apiQueue.push(`/api/persons/${p.id}/not-faces`, { method: "POST" });
            showToast(`Schováno ${r.faces} výřezů — Findex se z nich učí.`);
          } catch (e) {
            showToast(`Chyba: ${e.message}`, "err");
          }
          schedulePeopleReload();
        };
      }
      card.querySelector(".act-gallery").onclick = () => filterByPerson(p.id);
      card.querySelector(".act-dissolve").onclick = () => dissolvePerson(p);
      card.querySelector(".act-rename").onclick = () => openRenameModal(p);
      card.querySelector(".act-merge").onclick = () => openDirectMergeModal(p);
      card.querySelector(".act-hide").onclick = () => {
        const hide = !p.is_hidden;
        const showHidden = $("#toggle-hidden-people").checked;
        state.people.items = state.people.items.flatMap((x) => (x.id !== p.id ? [x] : hide && !showHidden ? [] : [{ ...x, is_hidden: hide }]));
        if (hide) state.people.suggestions = (state.people.suggestions || []).filter((s) => s.target.id !== p.id && s.source.id !== p.id);
        queuePeopleChange(`/api/persons/${p.id}`, { method: "PATCH", body: JSON.stringify({ is_hidden: hide }) }, "Změna se nepovedla",
          () => showToast(hide ? "Shluk skryt jako šum" : "Osoba obnovena"));
      };

      return card;
    });
  }

  function updateMergeBanner() {
    const banner = $("#merge-banner");
    banner.classList.toggle("hidden", !state.people.mergeMode);
    const n = state.people.mergeSelection.length;
    const btn = $("#btn-confirm-merge");
    btn.disabled = n < 2;
    if (n === 0) {
      $("#merge-status-text").textContent = "Vyberte 2 nebo více osob ke sloučení. První vybraná osoba bude cílová.";
    } else if (n === 1) {
      const target = state.people.items.find((x) => x.id === state.people.mergeSelection[0]);
      $("#merge-status-text").textContent = `Cílová osoba: ${target ? target.name : "#" + state.people.mergeSelection[0]}. Vyberte další shluk(y) ke sloučení.`;
    } else {
      const target = state.people.items.find((x) => x.id === state.people.mergeSelection[0]);
      $("#merge-status-text").textContent = `Sloučit ${n - 1} shluk(y) do osoby „${target ? target.name : ""}“.`;
    }
  }

  function findExistingPersonByName(rawName, excludeId) {
    const clean = (rawName || "").trim().toLowerCase();
    if (!clean) return null;
    const pool = state.people.items.length ? state.people.items : (state.facets.persons || []);
    return pool.find((p) => p.id !== excludeId && !p.is_hidden && (p.name || "").trim().toLowerCase() === clean) || null;
  }

  function updateRenameMergeHint() {
    const pid = Number($("#rename-person-id").value);
    const val = $("#rename-person-input").value.trim();
    const match = findExistingPersonByName(val, pid);
    const hint = $("#rename-merge-hint");
    const submitBtn = $("#rename-submit-btn");
    if (match) {
      hint.classList.add("rename-merge-alert");
      hint.textContent = `Osoba „${match.name}“ už existuje (${match.media_count} médií) — po potvrzení se oba shluky sloučí do jedné osoby.`;
      submitBtn.textContent = `Sloučit s „${match.name}“`;
    } else {
      hint.classList.remove("rename-merge-alert");
      hint.textContent = "Tip: zadáním jména již existující osoby můžete oba shluky rovnou sloučit do jednoho.";
      submitBtn.textContent = "Uložit jméno";
    }
  }

  function openRenameModal(person) {
    $("#rename-person-id").value = String(person.id);
    $("#rename-person-input").value = person.name;
    updateRenameMergeHint();
    $("#rename-modal").classList.remove("hidden");
    setTimeout(() => {
      const inp = $("#rename-person-input");
      inp.focus();
      inp.select();
    }, 40);
  }

  function closeDirectMergeModal() {
    $("#merge-person-modal").classList.add("hidden");
    state.people.directMerge = { source: null, targetId: null, candidates: [] };
  }

  function renderDirectMergePreview() {
    const dm = state.people.directMerge;
    const box = $("#merge-preview");
    const submitBtn = $("#merge-person-submit");
    if (!box || !dm.source) return;
    const src = dm.source;
    const tgtCand = dm.candidates.find((c) => c.person.id === dm.targetId);
    const tgt = tgtCand ? tgtCand.person : null;
    submitBtn.disabled = !tgt;

    const sideHtml = (p, placeholder) => {
      if (!p) {
        return `<div class="merge-preview-person"><div class="merge-preview-avatar-empty"></div><div><div class="merge-target-name muted-xs">${escHtml(placeholder)}</div></div></div>`;
      }
      return `
        <div class="merge-preview-person">
          ${p.cover_crop ? `<img src="${faceUrl(p.cover_crop)}" alt="${escHtml(p.name)}" />` : `<div class="merge-preview-avatar-empty"></div>`}
          <div class="merge-target-info">
            <div class="merge-target-name">${escHtml(p.name)}</div>
            <div class="merge-target-meta">${p.photo_count} fotek · ${p.video_count} videí</div>
          </div>
        </div>`;
    };

    box.innerHTML = `${sideHtml(src, "")}<span class="merge-preview-arrow" aria-hidden="true">→</span>${sideHtml(tgt, "Vyberte osobu níže…")}`;
  }

  function renderDirectMergeTargets() {
    const dm = state.people.directMerge;
    const listEl = $("#merge-target-list");
    if (!listEl) return;
    const q = ($("#merge-target-search").value || "").trim().toLowerCase();
    const filtered = dm.candidates.filter((c) => !q || (c.person.name || "").toLowerCase().includes(q));
    listEl.innerHTML = "";

    if (!filtered.length) {
      listEl.innerHTML = '<div class="muted-xs">Žádná další osoba ke sloučení.</div>';
      return;
    }

    for (const c of filtered) {
      const p = c.person;
      const selected = dm.targetId === p.id;
      const row = document.createElement("button");
      row.type = "button";
      row.className = `merge-target-row${selected ? " selected" : ""}`;
      const simBadge = c.similarity != null && c.similarity >= 0.35
        ? `<span class="merge-sim-badge">${Math.round(c.similarity * 100)} % shoda</span>`
        : "";
      row.innerHTML = `
        ${p.cover_crop ? `<img src="${faceUrl(p.cover_crop)}" alt="${escHtml(p.name)}" loading="lazy" />` : `<div class="merge-target-avatar-empty"></div>`}
        <div class="merge-target-info">
          <div class="merge-target-name">${escHtml(p.name)}</div>
          <div class="merge-target-meta">${p.photo_count} fotek · ${p.video_count} videí</div>
        </div>
        ${simBadge}
      `;
      row.addEventListener("click", () => {
        dm.targetId = p.id;
        // Předvyplnit výsledné jméno — upřednostnit již pojmenovanou osobu
        const preferred = p.is_named ? p.name : (dm.source && dm.source.is_named ? dm.source.name : p.name);
        $("#merge-result-name").value = preferred;
        renderDirectMergePreview();
        renderDirectMergeTargets();
      });
      listEl.appendChild(row);
    }
  }

  async function openDirectMergeModal(sourcePerson) {
    const allOthers = state.people.items.filter((p) => p.id !== sourcePerson.id && !p.is_hidden);
    if (!allOthers.length) {
      showToast("Neexistuje žádná další osoba, se kterou by šlo tento shluk sloučit.", "err");
      return;
    }

    state.people.directMerge = {
      source: sourcePerson,
      targetId: null,
      candidates: allOthers.map((p) => ({ person: p, similarity: null })),
    };

    $("#merge-person-title").textContent = `Sloučit „${sourcePerson.name}“`;
    $("#merge-target-search").value = "";
    $("#merge-result-name").value = sourcePerson.is_named ? sourcePerson.name : "";
    renderDirectMergePreview();
    renderDirectMergeTargets();
    $("#merge-person-modal").classList.remove("hidden");

    // Doplnit řazení podle vizuální podobnosti 512D embeddingů
    try {
      const data = await apiJson(`/api/persons/suggestions?person_id=${sourcePerson.id}&limit=100`);
      if (!state.people.directMerge.source || state.people.directMerge.source.id !== sourcePerson.id) return;
      const simMap = new Map();
      for (const s of data.suggestions || []) {
        simMap.set(s.person.id, s.similarity);
      }
      const merged = allOthers.map((p) => ({
        person: p,
        similarity: simMap.has(p.id) ? simMap.get(p.id) : null,
      }));
      merged.sort((a, b) => {
        const sa = a.similarity ?? -1;
        const sb = b.similarity ?? -1;
        if (sb !== sa) return sb - sa;
        return (b.person.media_count || 0) - (a.person.media_count || 0);
      });
      state.people.directMerge.candidates = merged;
      // Pokud je první návrh velmi podobný (>= 0.45), rovnou ho předvybrat pro rychlé potvrzení
      if (!state.people.directMerge.targetId && merged.length && (merged[0].similarity ?? 0) >= 0.45) {
        const top = merged[0].person;
        state.people.directMerge.targetId = top.id;
        $("#merge-result-name").value = top.is_named ? top.name : (sourcePerson.is_named ? sourcePerson.name : top.name);
        renderDirectMergePreview();
      }
      renderDirectMergeTargets();
    } catch (_) {}
  }

  // --- Záložka Duplicity ---

  // --- Série a téměř stejné fotky ---
  const seriesUi = { mode: "dups", offset: 0, groups: [], total: 0 };

  function setDupMode(mode) {
    seriesUi.mode = mode;
    $$("#dup-mode-seg .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
    const series = mode === "series";
    $("#series-section").classList.toggle("hidden", !series);
    ["#dup-list", "#dup-kpis", "#hl-panel", "#dup-linked-note", "#dup-level-filter", "#btn-export-dup-csv", "#btn-export-dup-txt", "#btn-scan-dups"].forEach(
      (sel) => $(sel) && $(sel).classList.toggle("hidden", series)
    );
    if (series) {
      $("#dup-empty").classList.add("hidden");
      loadSeries(true);
    } else {
      loadDuplicates();
    }
  }

  async function loadSeries(reset = true) {
    if (reset) {
      seriesUi.offset = 0;
      seriesUi.groups = [];
    }
    const kind = $("#series-kind").value;
    try {
      const d = await apiJson(`/api/series?limit=30&offset=${seriesUi.offset}${kind ? `&kind=${kind}` : ""}`);
      seriesUi.total = d.total;
      seriesUi.groups = seriesUi.groups.concat(d.groups || []);
      seriesUi.offset = seriesUi.groups.length;
      const s = d.summary;
      $("#series-summary").textContent = s.series
        ? `Skupin: ${s.series.toLocaleString("cs-CZ")} (série ${s.bursts}, téměř stejné ${s.similar}) · ${s.photos.toLocaleString("cs-CZ")} fotek · bez nejlepších ${s.hidden_by_best.toLocaleString("cs-CZ")} fotek navíc (${s.extra_human}).`
        : "Žádné série ani téměř stejné fotky zatím nejsou. Klikněte na „Znovu najít série“.";
      renderSeries();
    } catch (e) {
      showToast(`Chyba načtení sérií: ${e.message}`, "err");
    }
  }

  function renderSeries() {
    const list = $("#series-list");
    list.innerHTML = "";
    for (const g of seriesUi.groups) {
      const card = document.createElement("section");
      card.className = "dup-group-card";
      const when = g.taken_from ? g.taken_from.slice(0, 16) : "bez data";
      card.innerHTML = `
        <div class="dup-group-head">
          <div class="dup-group-title">
            <span class="dup-level-badge ${g.kind === "burst" ? "exact" : "meta"}">${g.kind === "burst" ? "Série" : "Téměř stejné"}</span>
            <strong>${g.item_count}× fotka</strong>
            <span class="muted-xs">${escHtml(when)}</span>
          </div>
        </div>
        <div class="dup-items-grid"></div>`;
      const grid = card.querySelector(".dup-items-grid");
      for (const it of g.items) {
        const box = document.createElement("div");
        box.className = `dup-item${it.is_best ? " series-best" : ""}`;
        box.innerHTML = `
          ${it.thumb_rel_path ? `<img class="dup-item-thumb" src="${thumbUrl(it.thumb_rel_path)}" alt="${escHtml(it.filename)}" loading="lazy" />` : `<div class="dup-item-thumb"></div>`}
          <div class="dup-item-info">
            <div class="dup-path">${it.is_best ? "⭐ " : ""}${escHtml(it.filename)}</div>
            <div class="dup-meta">${it.width && it.height ? `${it.width}×${it.height} · ` : ""}${escHtml(it.file_size_human)}${it.score != null ? ` · kvalita ${Math.round(it.score * 100)} %` : ""}</div>
            <div class="dup-item-actions">${it.is_best ? '<span class="muted-xs">Nejlepší</span>' : '<button type="button" class="btn-card-sm" data-best>Zvolit jako nejlepší</button>'}</div>
          </div>`;
        box.querySelector(".dup-item-thumb").onclick = () => openLightboxByMediaId(it.id, 0, [], false);
        const bb = box.querySelector("[data-best]");
        if (bb) {
          bb.onclick = async () => {
            try {
              await apiJson(`/api/series/best/${it.id}`, { method: "POST" });
              g.items.forEach((x) => (x.is_best = x.id === it.id));
              renderSeries();
            } catch (e) {
              showToast(`Chyba: ${e.message}`, "err");
            }
          };
        }
        grid.appendChild(box);
      }
      list.appendChild(card);
    }
    $("#series-more").classList.toggle("hidden", seriesUi.groups.length >= seriesUi.total);
  }

  async function loadDuplicates() {
    if (seriesUi.mode === "series") {
      loadSeries(true);
      return;
    }
    const level = $("#dup-level-filter").value;
    const qs = level ? `?match_level=${encodeURIComponent(level)}` : "";
    try {
      const data = await apiJson(`/api/duplicates${qs}`);
      state.duplicates = data;
      const s = data.summary;
      $("#dup-linked-note").textContent = s.linked_bytes
        ? `Už sloučeno: ${s.linked_human} ušetřeno (${s.linked_groups.toLocaleString("cs-CZ")} ${pluralWord(s.linked_groups, "skupina", "skupiny", "skupin")} kopií sdílí jedna data).` : "";
      $("#kpi-dup-groups").textContent = s.group_count.toLocaleString("cs-CZ");
      $("#kpi-dup-files").textContent = s.total_duplicate_files.toLocaleString("cs-CZ");
      $("#kpi-dup-wasted").textContent = s.wasted_human;
      $("#kpi-dup-split").textContent = `${s.exact_binary_groups} / ${s.metadata_size_groups}`;
      renderDuplicatesList(data.groups || []);
    } catch (e) {
      showToast(`Chyba načtení duplicit: ${e.message}`, "err");
    }
  }

  // --- Sloučení duplicit pevnými odkazy: hledání (jen čte) → náhled → potvrzení → sloučení ---
  const linkUi = { timer: null, status: null };

  async function startLinkAnalysis(btn) {
    await withBusy(btn, async () => {
      try {
        renderLinkStatus(await apiJson("/api/duplicates/link/analyze", { method: "POST" }));
        pollLink();
      } catch (e) {
        showToast(e.message, "err");
      }
    });
  }

  async function pollLink() {
    clearTimeout(linkUi.timer);
    let st;
    try {
      st = await apiJson("/api/duplicates/link/status");
    } catch (_) {
      linkUi.timer = setTimeout(pollLink, 2000);
      return;
    }
    const was = linkUi.status;
    renderLinkStatus(st);
    if (st.running) {
      linkUi.timer = setTimeout(pollLink, 700);
      return;
    }
    if (was && was.running && st.stage === "ready") {
      try { // štítky u jednotlivých skupin
        state.hardlink = await apiJson("/api/duplicates/hardlink-check");
        renderDuplicatesList((state.duplicates && state.duplicates.groups) || []);
      } catch (_) {}
    }
    if (was && was.running && ["linking", "checking"].includes(was.stage)) {
      state.hardlink = null;
      if (st.result) showToast(`Sloučeno ${st.result.linked.toLocaleString("cs-CZ")} ${pluralWord(st.result.linked, "soubor", "soubory", "souborů")} · uvolněno ${st.result.freed_human}`);
      if (state.tab === "duplicates") loadDuplicates();
      loadStatus().catch(() => {});
    }
  }

  function renderLinkStatus(st) {
    linkUi.status = st;
    const n = (x) => Number(x || 0).toLocaleString("cs-CZ");
    const files = (x) => `${n(x)} ${pluralWord(x, "soubor", "soubory", "souborů")}`;
    $("#hl-progress").classList.toggle("hidden", !st.running);
    $("#btn-hl-check").disabled = st.running;
    const box = $("#hl-result");
    if (st.running) {
      box.classList.add("hidden");
      const linking = st.stage === "linking";
      const max = linking ? st.bytes_total : st.total, val = linking ? st.bytes_done : st.done;
      const bar = $("#hl-bar");
      if (max) { bar.max = max; bar.value = val; } else bar.removeAttribute("value");
      $("#hl-stage").textContent = st.stage_label;
      $("#hl-count").textContent = linking
        ? `sloučeno ${n(st.linked)} · uvolněno ${st.freed_human}${st.eta_sec != null ? ` · zbývá ${fmtDuration(st.eta_sec)}` : ""}`
        : st.stage === "scanning" ? files(st.scanned) : `${n(st.done)} / ${n(st.total)}`;
      $("#hl-current").textContent = st.current || "\u00a0";
      return;
    }
    const warn = (t) => `<p class="hl-warn">${escHtml(t)}</p>`;
    let html = "";
    if (st.error) html += warn(st.error);
    if (st.stage === "stopped") html += warn("Zastaveno. Co je hotové, zůstává; ostatní soubory jsou beze změny.");
    const rec = st.recovered;
    if (rec && rec.missing) {
      html += `${warn(`Po minulém přerušeném slučování ${files(rec.missing)} chybí nebo se mezitím změnily:`)}<ul class="hl-examples">${rec.missing_list.map((x) => `<li>${escHtml(x)}</li>`).join("")}</ul>`;
    } else if (rec) {
      html += `<p class="muted-sm">Minulé slučování se přerušilo. Kontrola: prošlo ${files(rec.checked)}, nechybí ani jeden${rec.restored.length ? ` (${files(rec.restored.length)} Findex vrátil na místo)` : ""}.</p>`;
    }
    const r = st.result;
    if (r) {
      html += `<div class="hl-stats">
        <div class="hl-stat accent"><span>Uvolněno</span><strong>${escHtml(r.freed_human)}</strong><em>${files(r.linked)} sdílí data s jinou kopií</em></div>
        ${r.skipped ? `<div class="hl-stat"><span>Přeskočeno</span><strong>${n(r.skipped)}</strong><em>zůstaly beze změny</em></div>` : ""}</div>
        ${r.missing ? `${warn(`${files(r.missing)} po sloučení chybí nebo se mezitím změnily. Zkontrolujte, jestli je disk připojený.`)}<ul class="hl-examples">${r.missing_list.map((x) => `<li>${escHtml(x)}</li>`).join("")}</ul>`
          : r.checked ? `<p class="muted-sm">Kontrola po sloučení: prošlo ${files(r.checked)}, nechybí ani jeden.</p>` : ""}
        ${r.skipped ? `<details class="ph-folders-box"><summary>Přeskočené soubory a proč</summary><ul class="hl-examples">${r.skipped_list.map((i) => `<li>${escHtml(i.path)} <span class="muted-xs">${escHtml(i.reason)}</span></li>`).join("")}</ul></details>` : ""}
        ${r.log ? `<p class="muted-xs">Seznam všech sloučených souborů: ${escHtml(r.log)}</p>` : ""}`;
    } else if (st.plan) {
      html += renderLinkPlan(st, n, files, warn);
    }
    box.innerHTML = html;
    box.classList.toggle("hidden", !html);
  }

  function renderLinkPlan(st, n, files, warn) {
    const p = st.plan;
    const vols = p.volumes.map((v) => `
      <li><strong>${escHtml(v.label ? `${v.label} (${v.root})` : v.root || "Disk")}</strong> <span class="muted-xs">${escHtml(v.fs)}</span>
        ${v.supports_hardlinks === true ? '<span class="hl-ok">sloučit jde</span>' : v.supports_hardlinks === false ? '<span class="hl-no">sloučit nejde</span>' : '<span class="hl-unk">vyzkouší se</span>'}
        <span class="muted-xs">· ${escHtml(v.savings_human)}</span></li>`).join("");
    const bad = p.volumes.find((v) => v.supports_hardlinks === false);
    return `
      ${p.files ? `<div class="hl-stats">
        <div class="hl-stat accent"><span>Uvolní se až</span><strong>${escHtml(p.savings_human)}</strong><em>${files(p.files)}, z toho ${n(p.videos)} ${pluralWord(p.videos, "video", "videa", "videí")}</em></div>
        ${p.already_linked_files ? `<div class="hl-stat"><span>Už sloučeno</span><strong>${escHtml(p.already_linked_human)}</strong><em>${files(p.already_linked_files)}</em></div>` : ""}
        ${p.cross_volume_files ? `<div class="hl-stat"><span>Na různých discích</span><strong>${n(p.cross_volume_files)}</strong><em>kopií, sloučit nejde</em></div>` : ""}
      </div>` : `<p class="muted-sm">Není co sloučit.${p.already_linked_files ? ` Už sloučeno: ${escHtml(p.already_linked_human)}.` : ""}</p>`}
      ${vols ? `<ul class="hl-vols">${vols}</ul>` : ""}
      ${bad ? warn(`Disk ${bad.root} má formát ${bad.fs}, který pevné odkazy neumí. ${files(p.unsupported_files)} (${p.unsupported_human}) zůstane, jak je. Pomohlo by jen zálohovat disk a naformátovat ho na NTFS.`) : ""}
      ${p.files ? `<details class="ph-folders-box"><summary>Ukázka: největší skupiny</summary><ul class="hl-examples">${p.examples.map((g) => `<li><b>${escHtml(g.size_human)}</b><br>${g.paths.map(escHtml).join("<br>")}</li>`).join("")}</ul></details>
        <p class="muted-sm">Každá kopie se před nahrazením porovná celá (přečte se ${escHtml(p.read_human)}). Když se liší nebo ji má otevřenou jiný program, zůstane beze změny.
          Soubory pak mají <strong>společný obsah</strong>: úprava uložená v jedné složce se může projevit i v ostatních.</p>
        <button type="button" class="btn-primary" id="btn-hl-link">Sloučit ${files(p.files)}</button>` : ""}`;
  }

  async function confirmLink(btn) {
    const st = linkUi.status;
    if (!st || !st.plan_id) return;
    const files = `${st.plan.files.toLocaleString("cs-CZ")} ${pluralWord(st.plan.files, "kopii", "kopie", "kopií")}`;
    if (!window.confirm(`Sloučit ${files} a uvolnit až ${st.plan.savings_human}?\n\nSoubory zůstanou ve všech složkách, data budou na disku jednou. `
      + "Během slučování disk neodpojujte. Vrátit to najednou nejde, jednotlivý soubor osamostatníte jeho zkopírováním.")) return;
    await withBusy(btn, async () => {
      try {
        renderLinkStatus(await apiJson("/api/duplicates/link/start", { method: "POST", body: JSON.stringify({ plan_id: st.plan_id, confirm: true }) }));
        pollLink();
      } catch (e) {
        showToast(e.message, "err");
      }
    });
  }

  function renderDuplicatesList(groups) {
    const list = $("#dup-list");
    $("#dup-empty").classList.toggle("hidden", groups.length > 0);
    list.innerHTML = "";
    const connected = Boolean(state.status && state.status.archive && state.status.archive.connected);
    const hlGroups = (state.hardlink && state.hardlink.groups) || {};
    const hlBadge = (gid) => {
      const h = hlGroups[String(gid)];
      if (!h) return "";
      const extra = h.savings_bytes > 0 ? ` · ${escHtml(h.savings_human)}` : "";
      return `<span class="hl-badge hl-${escHtml(h.status)}" title="Kontrola pevných odkazů (jen čtení)">${escHtml(h.label)}${extra}</span>`;
    };
    const linkedOf = (gid, mid) => {
      const h = hlGroups[String(gid)];
      return Boolean(h && (h.linked_sets || []).some((set) => set.includes(mid)));
    };

    for (const g of groups) {
      const card = document.createElement("section");
      card.className = "dup-group-card";
      const isExact = g.match_level === "exact_binary";
      const resStr = g.width && g.height ? `${g.width}×${g.height}` : "–";

      card.innerHTML = `
        <div class="dup-group-head">
          <div class="dup-group-title">
            <span class="dup-level-badge ${isExact ? "exact" : "meta"}">${escHtml(g.match_label)}</span>
            <strong>${g.item_count}× soubor · ${escHtml(g.file_size_human)}</strong>
            <span class="muted-xs">${escHtml(resStr)} · ${escHtml(g.taken_at || "bez EXIF")} · ${escHtml(g.camera_model || "–")}</span>
          </div>
          <div class="dup-wasted">Navíc zabírá <strong>${escHtml(g.wasted_human)}</strong>${hlBadge(g.id)}</div>
        </div>
        <div class="dup-items-grid"></div>
      `;

      const itemsGrid = card.querySelector(".dup-items-grid");
      for (const it of g.items) {
        const box = document.createElement("div");
        box.className = "dup-item";
        box.innerHTML = `
          ${
            it.thumb_rel_path
              ? `<img class="dup-item-thumb" src="${thumbUrl(it.thumb_rel_path)}" alt="${escHtml(it.filename)}" loading="lazy" />`
              : `<div class="dup-item-thumb"></div>`
          }
          <div class="dup-item-info">
            <div class="dup-path">${escHtml(it.rel_path)}${linkedOf(g.id, it.id) ? ' <span class="hl-linked" title="Sdílí data s jinou kopií v této skupině (pevný odkaz)">🔗 propojeno</span>' : ""}</div>
            <div class="dup-meta">${escHtml(it.file_size_human)} · ${escHtml(it.taken_at || "bez data")}${it.location ? " · " + escHtml(it.location) : ""}</div>
            <div class="dup-item-actions"></div>
          </div>
        `;
        const thumb = box.querySelector(".dup-item-thumb");
        thumb.onclick = () => openLightboxByMediaId(it.id, 0, [], false);

        const act = box.querySelector(".dup-item-actions");
        const btnDetail = document.createElement("button");
        btnDetail.className = "btn-card-sm";
        btnDetail.textContent = "Detail";
        btnDetail.onclick = () => openLightboxByMediaId(it.id, 0, [], false);
        act.appendChild(btnDetail);

        if (connected) {
          const btnRev = document.createElement("button");
          btnRev.className = "btn-card-sm";
          btnRev.textContent = "Ve složce";
          btnRev.onclick = async () => {
            try {
              await apiJson(`/api/media/${it.id}/reveal`, { method: "POST" });
            } catch (e) {
              showToast(e.message, "err");
            }
          };
          act.appendChild(btnRev);
        }

        const btnCp = document.createElement("button");
        btnCp.className = "btn-card-sm";
        btnCp.textContent = "Kopírovat cestu";
        btnCp.onclick = () => copyText(it.rel_path, "Relativní cesta zkopírována");
        act.appendChild(btnCp);

        itemsGrid.appendChild(box);
      }

      list.appendChild(card);
    }
  }

  // --- Nastavení HDD modal ---

  // --- Zdroje: složky a disky s vlastními názvy ---
  const srcUi = { picked: null };

  function sourcesList() {
    return (state.status && state.status.sources) || [];
  }

  function sourceAlias(id) {
    const s = sourcesList().find((x) => x.id === id);
    return s ? s.alias : "";
  }

  function fmtDateShort(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    return isNaN(d) ? "" : d.toLocaleDateString("cs-CZ", { day: "numeric", month: "numeric", year: "numeric" });
  }

  function sourceStatsText(src) {
    if (!src.files) return "Zatím nezaindexováno";
    const parts = [`${src.photos.toLocaleString("cs-CZ")} fotek`];
    if (src.videos) parts.push(`${src.videos.toLocaleString("cs-CZ")} videí`);
    parts.push(src.size_human);
    if (src.last_indexed_at) parts.push(`naposledy ${fmtDateShort(src.last_indexed_at)}`);
    return parts.join(" · ");
  }

  function renderSourceList() {
    const ul = $("#src-list");
    const list = sourcesList();
    ul.innerHTML = "";
    if (!list.length) {
      ul.innerHTML = '<li class="src-empty">Zatím žádná složka — přidejte první níže.</li>';
      return;
    }
    for (const src of list) {
      const li = document.createElement("li");
      li.className = `src-item${src.connected ? " online" : ""}`;
      li.innerHTML = `
        <span class="src-dot" title="${src.connected ? "Připojeno" : "Odpojeno"}"></span>
        <div class="src-main">
          <div class="src-name-row">
            <strong class="src-alias">${escHtml(src.alias)}</strong>
            <span class="src-state">${src.connected ? "připojeno" : "odpojeno"}</span>
          </div>
          <code class="src-path" title="${escHtml(src.resolved_path || src.root || "")}">${escHtml(src.resolved_path || src.root || (src.volume_label ? `svazek ${src.volume_label}` : "–"))}</code>
          <div class="muted-xs">${escHtml(sourceStatsText(src))}</div>
        </div>
        <div class="src-actions">
          <button type="button" class="btn-secondary btn-xs" data-act="index" ${src.connected ? "" : "disabled"} title="Zaindexovat nové a změněné soubory z tohoto zdroje">Indexovat</button>
          <button type="button" class="btn-ghost btn-xs" data-act="rename">Přejmenovat</button>
          <button type="button" class="btn-ghost btn-xs danger" data-act="remove">Odebrat</button>
        </div>`;
      li.querySelector('[data-act="index"]').onclick = () => {
        $("#settings-modal").classList.add("hidden");
        openIndexModal([src.id], true);
      };
      li.querySelector('[data-act="rename"]').onclick = () => renameSourceInline(li, src);
      li.querySelector('[data-act="remove"]').onclick = (e) => removeSource(src, e.currentTarget);
      ul.appendChild(li);
    }
  }

  function renameSourceInline(li, src) {
    const nameEl = li.querySelector(".src-alias");
    const input = document.createElement("input");
    input.className = "input-sm src-rename";
    input.value = src.alias;
    input.maxLength = 60;
    nameEl.replaceWith(input);
    input.focus();
    input.select();
    let done = false;
    const finish = async (save) => {
      if (done) return;
      done = true;
      const val = input.value.trim();
      if (save && val && val !== src.alias) {
        try {
          await apiJson(`/api/sources/${src.id}`, { method: "PATCH", body: JSON.stringify({ alias: val }) });
          showToast(`Přejmenováno na „${val}“`);
          await Promise.all([loadStatus(), loadFacets()]);
          runSearch(true);
        } catch (e) {
          showToast(e.message, "err");
        }
      }
      renderSourceList();
    };
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") finish(true);
      if (e.key === "Escape") {
        e.stopPropagation();
        finish(false);
      }
    });
    input.addEventListener("blur", () => finish(true));
  }

  async function removeSource(src, btn) {
    const msg =
      `Odebrat „${src.alias}“?\n\n` +
      (src.files
        ? `Z indexu se smaže ${src.files.toLocaleString("cs-CZ")} souborů (popisy, obličeje, předměty). ` +
          "Fotky a videa na disku zůstanou netknuté — kdykoli je můžete přidat znovu."
        : "Fotky a videa na disku zůstanou netknuté.");
    if (!window.confirm(msg)) return;
    await withBusy(btn, async () => {
      try {
        const res = await apiJson(`/api/sources/${src.id}?purge=true`, { method: "DELETE" });
        state.search.source_ids = state.search.source_ids.filter((x) => x !== src.id);
        showToast(res.deleted_files ? `Odebráno — ${res.deleted_files} souborů smazáno z indexu` : "Odebráno");
        await Promise.all([loadStatus(), loadFacets()]);
        renderSourceList();
        runSearch(true);
      } catch (e) {
        showToast(e.message, "err");
      }
    });
  }

  function openSettingsModal() {
    renderSourceList();
    closeNewSource();
    $("#settings-modal").classList.remove("hidden");
    loadStatus().then(renderSourceList);
  }

  function closeNewSource() {
    srcUi.picked = null;
    $("#src-new").classList.add("hidden");
    $("#btn-pick-folder").classList.remove("hidden");
  }

  async function pickSourceFolder(btn) {
    await withBusy(btn, async () => {
      $("#src-pick-hint").textContent = "Otevírám Průzkumník… (okno se může objevit za prohlížečem)";
      try {
        const res = await apiJson("/api/config/pick-folder", { method: "POST", body: JSON.stringify({ initial_dir: "" }) });
        if (!res.selected) return;
        srcUi.picked = res;
        const name = res.path.replace(/[\\/]+$/, "").split(/[\\/]/).pop() || res.volume_label || "";
        $("#src-new-path").textContent = res.path + (res.volume_label ? `  ·  svazek „${res.volume_label}“` : "");
        $("#src-new-alias").value = name.replace(/:$/, "") || res.volume_label || "";
        $("#btn-pick-folder").classList.add("hidden");
        $("#src-new").classList.remove("hidden");
        $("#src-new-alias").focus();
        $("#src-new-alias").select();
      } catch (err) {
        $("#cfg-advanced").open = true;
        showToast(`${err.message} — zadejte cestu ručně.`, "err");
      } finally {
        $("#src-pick-hint").textContent = "Otevře Průzkumník — vyberte složku s fotkami a videi";
      }
    });
  }

  async function addSource(payload, btn, thenIndex = true) {
    await withBusy(btn, async () => {
      try {
        const res = await apiJson("/api/sources", { method: "POST", body: JSON.stringify(payload) });
        const adoptedIds = Array.isArray(res.adopted_source_ids) ? res.adopted_source_ids : [];
        if (adoptedIds.length) {
          state.search.source_ids = state.search.source_ids.filter((x) => !adoptedIds.includes(x));
        }
        const adoptedFiles = Number(res.adopted_files || 0);
        const adoptedNames = Array.isArray(res.adopted_sources) ? res.adopted_sources : [];
        if (adoptedNames.length) {
          const preview = adoptedNames.slice(0, 3).join(", ") + (adoptedNames.length > 3 ? ` (+${adoptedNames.length - 3})` : "");
          showToast(
            `Přidáno „${res.source.alias}“ — převzato ${adoptedFiles.toLocaleString("cs-CZ")} už hotových souborů z podsložek (${preview}), nic se nebude dělat znovu.`,
            "ok"
          );
        } else {
          showToast(`Přidáno: „${res.source.alias}“`);
        }
        closeNewSource();
        $("#src-manual").reset();
        $("#cfg-advanced").open = false;
        await Promise.all([loadStatus(), loadFacets()]);
        renderSourceList();
        if (adoptedNames.length) runSearch(true);
        if (thenIndex && res.source.connected) {
          $("#settings-modal").classList.add("hidden");
          openIndexModal([res.source.id], true);
        }
      } catch (e) {
        showToast(e.message, "err");
      }
    });
  }

  function renderSidebarCameras() {
    const wrap = $("#filter-cameras");
    if (!wrap) return;
    const cams = (state.facets && state.facets.cameras) || [];
    const unkCnt = Number((state.facets && state.facets.unknown_camera_count) || 0);
    wrap.innerHTML = "";
    if (!cams.length && !unkCnt) {
      wrap.innerHTML = '<div class="muted-xs">Zatím žádná zařízení</div>';
      return;
    }

    const selected = state.search.cameras || [];
    const totalCount = cams.reduce((acc, c) => acc + Number(c.count || 0), 0) + unkCnt;

    const addItem = (value, label, count, active) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `camera-item${active ? " active" : ""}`;
      btn.setAttribute("aria-pressed", active ? "true" : "false");
      btn.title = label;
      btn.innerHTML = `<span class="camera-check" aria-hidden="true">${icon("check")}</span><span class="camera-name">${escHtml(label)}</span><span class="chip-count">${Number(count || 0).toLocaleString("cs-CZ")}</span>`;
      btn.onclick = () => {
        if (value === "") {
          if (!state.search.cameras.length) return;
          state.search.cameras = [];
        } else {
          const cur = state.search.cameras;
          state.search.cameras = cur.includes(value) ? cur.filter((x) => x !== value) : [...cur, value];
        }
        renderSidebarCameras();
        runSearch(true);
      };
      wrap.appendChild(btn);
    };

    addItem("", "Všechna zařízení", totalCount, selected.length === 0);
    for (const cam of cams) {
      addItem(cam.camera, cam.camera, cam.count, selected.includes(cam.camera));
    }
    if (unkCnt > 0 && cams.length > 0) {
      addItem("__unknown__", "Bez údaje o zařízení", unkCnt, selected.includes("__unknown__"));
    }
  }

  function setExcludedOrigins(ids) {
    state.search.exclude_origins = ids;
    try {
      localStorage.setItem("findex-exclude-origins", JSON.stringify(ids));
    } catch (_) {}
    renderSidebarOrigins();
    runSearch(true);
  }

  function renderSidebarOrigins() {
    const wrap = $("#filter-origins");
    if (!wrap) return;
    const all = (state.facets && state.facets.origins) || [];
    const excluded = state.search.exclude_origins;
    wrap.innerHTML = "";
    for (const o of all) {
      if (!o.count && !excluded.includes(o.id)) continue;
      const shown = !excluded.includes(o.id);
      const row = document.createElement("div");
      row.className = "origin-row";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `camera-item${shown ? " active" : ""}`;
      btn.setAttribute("aria-pressed", shown ? "true" : "false");
      btn.title = `${shown ? "Skrýt" : "Zobrazit"}: ${o.label}`;
      btn.innerHTML = `<span class="camera-check" aria-hidden="true">${icon("check")}</span><span class="camera-name">${escHtml(o.label)}</span><span class="chip-count">${Number(o.count).toLocaleString("cs-CZ")}</span>`;
      btn.onclick = () => setExcludedOrigins(shown ? [...excluded, o.id] : excluded.filter((x) => x !== o.id));
      const only = document.createElement("button");
      only.type = "button";
      only.className = "btn-link origin-only";
      only.textContent = "jen";
      only.title = `Zobrazit jen: ${o.label}`;
      only.onclick = () => setExcludedOrigins(all.filter((x) => x.id !== o.id).map((x) => x.id));
      row.append(btn, only);
      wrap.appendChild(row);
    }
    if (!wrap.childElementCount) wrap.innerHTML = '<div class="muted-xs">Zatím žádné soubory</div>';
  }

  function renderSidebarSources() {
    const list = sourcesList();
    const facetCounts = new Map(((state.facets && state.facets.sources) || []).map((f) => [f.id, f.count]));
    $("#filter-sources-group").classList.toggle("hidden", list.length < 2);
    const wrap = $("#filter-sources");
    wrap.innerHTML = "";
    for (const src of list) {
      const btn = document.createElement("button");
      btn.type = "button";
      const on = state.search.source_ids.includes(src.id);
      btn.className = `src-chip${on ? " active" : ""}${src.connected ? "" : " offline"}`;
      btn.title = src.connected ? src.resolved_path || "" : "Odpojeno — hledá se v uloženém indexu";
      btn.innerHTML = `<span class="src-chip-dot"></span>${escHtml(src.alias)}<span class="chip-count">${(facetCounts.get(src.id) || 0).toLocaleString("cs-CZ")}</span>`;
      btn.onclick = () => {
        const ids = state.search.source_ids;
        state.search.source_ids = on ? ids.filter((x) => x !== src.id) : [...ids, src.id];
        renderSidebarSources();
        runSearch(true);
      };
      wrap.appendChild(btn);
    }
  }

  function filterByPath(sourceId, folder) {
    closeLightbox();
    state.search.source_ids = sourceId ? [sourceId] : [];
    state.search.folder = folder || "";
    $("#filter-folder").value = folder || "";
    if (folder && $("#filter-folder").value !== folder) {
      // Složka mimo seznam (nad limitem) — přidat dočasně
      const opt = document.createElement("option");
      opt.value = folder;
      opt.textContent = folder;
      $("#filter-folder").appendChild(opt);
      $("#filter-folder").value = folder;
    }
    switchTab("gallery");
    renderSidebarSources();
    runSearch(true);
  }

  function renderLightboxCrumbs(d) {
    const nav = $("#lb-crumbs");
    nav.innerHTML = "";
    const add = (label, title, onClick) => {
      const el = document.createElement(onClick ? "button" : "span");
      el.className = onClick ? "crumb" : "crumb crumb-file";
      el.textContent = label;
      if (title) el.title = title;
      if (onClick) {
        el.type = "button";
        el.onclick = onClick;
      }
      nav.appendChild(el);
    };
    const sep = () => {
      const el = document.createElement("span");
      el.className = "crumb-sep";
      el.textContent = "/";
      nav.appendChild(el);
    };
    const alias = d.source_alias || sourceAlias(d.source_id);
    if (alias) {
      add(alias, "Jen tento zdroj", () => filterByPath(d.source_id, ""));
      sep();
    }
    const parts = (d.folder || "").split("/").filter(Boolean);
    parts.forEach((part, i) => {
      const path = parts.slice(0, i + 1).join("/");
      add(part, `Zobrazit vše ve složce ${path}`, () => filterByPath(d.source_id, path));
      sep();
    });
    add(d.filename, d.rel_path, null);
  }

  // --- Indexace z webového UI ---

  const indexUi = { timer: null, wasRunning: false, procStart: null, procDone0: 0 };

  function fmtDuration(sec) {
    sec = Math.max(0, Math.round(sec || 0));
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = sec % 60;
    return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}` : `${m}:${String(s).padStart(2, "0")}`;
  }

  /** Celkový průběh 0..1 — preferuje serverový vážený výpočet podle délky/objemu videí. */
  function indexFraction(st) {
    if (st.progress !== undefined && st.progress !== null) return Math.min(1, Math.max(0, Number(st.progress)));
    const VIDEO_W = 20;
    const units = st.photos_total + st.videos_total * VIDEO_W;
    if (!units) return null;
    let videoPart = 0;
    if (st.video_duration > 0 && st.videos_done < st.videos_total) {
      videoPart = Math.min(1, st.video_sec / st.video_duration);
    }
    const done = st.photos_done + (st.videos_done + videoPart) * VIDEO_W;
    return Math.min(1, done / units);
  }

  function aiProgressFraction(st) {
    if (!st) return null;
    const wt = Number(st.work_total || 0);
    if (wt > 0) return Math.min(1, Math.max(0, Number(st.work_done || 0) / wt));
    const total = Number(st.total || 0);
    if (total > 0) return Math.min(1, Math.max(0, Number(st.done || 0) / total));
    return null;
  }

  let lastIndexStatus = null;
  let lastCustomJobStatus = null;

  function syncTopbarJobIndicator() {
    const idxSt = lastIndexStatus;
    const idxRunning = Boolean(idxSt && idxSt.running);
    const custSt = lastCustomJobStatus;
    const custRunning = Boolean(custSt && custSt.running);
    const aiSt = typeof aiUi !== "undefined" ? aiUi.st : null;
    const aiRunning = Boolean(aiSt && aiSt.running);
    const anSt = typeof analysisUi !== "undefined" ? analysisUi.st : null;
    const anRunning = Boolean(anSt && anSt.running);

    const btn = $("#btn-open-index");
    const bar = $("#topbar-progress");
    const fill = $("#topbar-progress-fill");
    const txt = $("#index-btn-text");

    if (idxRunning) {
      const indeterminate = ["starting", "scanning"].includes(idxSt.stage);
      let frac = indexFraction(idxSt);
      if (idxSt.stage === "faces" || idxSt.stage === "duplicates" || idxSt.stage === "done") frac = 1;
      const pct = frac === null ? null : Math.floor(frac * 100);
      btn.classList.add("running");
      txt.textContent = pct === null || indeterminate ? "Indexuji…" : `Indexuji ${pct} %`;
      btn.title = idxSt.eta_sec != null ? `Indexace · zbývá ≈ ${fmtDuration(idxSt.eta_sec)}` : "";
      bar.classList.remove("hidden");
      bar.classList.toggle("indeterminate", indeterminate);
      fill.style.width = `${pct || 0}%`;
      return;
    }

    if (custRunning) {
      const total = Number(custSt.total || 0);
      const done = Number(custSt.done || 0);
      const pct = total > 0 ? Math.min(99, Math.floor((100 * done) / total)) : null;
      btn.classList.add("running");
      txt.textContent = pct === null ? "Hledám předměty…" : `Předměty ${pct} %`;
      btn.title = custSt.stage_label || "Na pozadí běží hledání vlastních předmětů (GPU)";
      bar.classList.remove("hidden");
      bar.classList.toggle("indeterminate", pct === null);
      fill.style.width = `${pct || 0}%`;
      return;
    }

    if (aiRunning) {
      const frac = aiProgressFraction(aiSt);
      const pct = frac === null ? null : Math.min(99, Math.floor(frac * 100));
      btn.classList.add("running");
      txt.textContent = pct === null ? "Popisuji…" : `Popisuji ${pct} %`;
      btn.title = aiSt.eta_sec != null ? `AI popisy a přepisy · zbývá ≈ ${fmtDuration(aiSt.eta_sec)}` : "AI popisy a přepisy běží na pozadí";
      bar.classList.remove("hidden");
      bar.classList.toggle("indeterminate", pct === null);
      fill.style.width = `${pct || 0}%`;
      return;
    }

    if (anRunning) {
      const frac = aiProgressFraction(anSt);
      const pct = frac === null ? null : Math.min(99, Math.floor(frac * 100));
      btn.classList.add("running");
      txt.textContent = pct === null ? "Analyzuji…" : `Analyzuji ${pct} %`;
      btn.title = anSt.eta_sec != null ? `Analýza záběrů a zvuků · zbývá ≈ ${fmtDuration(anSt.eta_sec)}` : "Na pozadí běží analýza záběrů a zvuků";
      bar.classList.remove("hidden");
      bar.classList.toggle("indeterminate", pct === null);
      fill.style.width = `${pct || 0}%`;
      return;
    }

    btn.classList.remove("running");
    btn.title = "";
    txt.textContent = "Indexovat";
    bar.classList.add("hidden");
    bar.classList.remove("indeterminate");
    fill.style.width = "0%";
  }

  function renderIndexStatus(st) {
    if (!st) return;
    lastIndexStatus = st;
    if (hardwareInfo && st.running && st.accel) renderAccel(st);
    const running = Boolean(st.running);
    const finished = !running && ["done", "stopped", "error"].includes(st.stage);
    const indeterminate = running && ["starting", "scanning"].includes(st.stage);
    const custSt = lastCustomJobStatus;
    const aiSt = typeof aiUi !== "undefined" ? aiUi.st : null;
    const anSt = typeof analysisUi !== "undefined" ? analysisUi.st : null;

    // Pokud neběží základní indexace, ale běží jakákoli navazující práce na pozadí,
    // zobrazíme dole její živý průběh a statistiky místo zavádějícího „Hotovo 100 %“.
    let activeBg = null;
    if (!running) {
      if (custSt && custSt.running) activeBg = { kind: "custom", st: custSt, fallbackLabel: "Hledám vlastní předměty…" };
      else if (aiSt && aiSt.running) activeBg = { kind: "ai", st: aiSt, fallbackLabel: "Popisuji fotky a přepisuji řeč ve videích" };
      else if (anSt && anSt.running) activeBg = { kind: "analysis", st: anSt, fallbackLabel: "Hodnotím záběry (ostrost, roztřesení, pohyb, zvuky)" };
    }

    // Lišta nahoře (zohledňuje všechny běžící úlohy na pozadí)
    syncTopbarJobIndicator();

    const n = (x) => Number(x || 0).toLocaleString("cs-CZ");
    const showProgress = running || finished || Boolean(activeBg);
    $("#index-idle").classList.toggle("hidden", showProgress);
    $("#index-progress").classList.toggle("hidden", !showProgress);
    $("#index-start").classList.toggle("hidden", running);
    $("#index-start").lastChild.textContent = finished ? "Spustit znovu" : "Spustit indexaci";
    $("#index-stop").classList.toggle("hidden", !running);
    $("#index-stop").disabled = st.stage === "stopping";
    $("#index-change-archive").disabled = running;
    $("#index-bg-note").classList.toggle("hidden", !(running || Boolean(activeBg)));

    const track = $("#index-track");
    const resBox = $("#index-result");
    resBox.classList.remove("ok", "err");

    if (activeBg) {
      const bg = activeBg.st;
      const bgFrac = activeBg.kind === "custom"
        ? (Number(bg.total || 0) > 0 ? Math.min(1, Number(bg.done || 0) / Number(bg.total)) : null)
        : aiProgressFraction(bg);
      const bgPct = bgFrac === null ? null : Math.min(99, Math.floor(bgFrac * 100));
      const bgIndet = bgFrac === null;

      $("#index-stage").textContent = bg.stage_label || activeBg.fallbackLabel;
      $("#index-percent").textContent = bgIndet ? "" : `${bgPct} %`;
      track.classList.toggle("indeterminate", bgIndet);
      track.classList.remove("done");
      $("#index-fill").style.width = `${bgPct || 0}%`;
      $("#index-current").textContent = bg.current || "\u00a0";

      if (activeBg.kind === "custom") {
        $("#index-stat-photos").textContent = `${n(bg.done)} / ${n(bg.total)}`;
        $("#index-stat-videos").textContent = "–";
        $("#index-stat-skipped").textContent = "0";
        $("#index-stat-errors").textContent = "0";
      } else {
        const hasSplit = Number(bg.photos_total || 0) > 0 || Number(bg.videos_total || 0) > 0;
        $("#index-stat-photos").textContent = hasSplit
          ? `${n(bg.photos_done)} / ${n(bg.photos_total)}`
          : `${n(bg.done)} / ${n(bg.total)}`;
        $("#index-stat-videos").textContent = hasSplit
          ? `${n(bg.videos_done)} / ${n(bg.videos_total)}`
          : "–";
        $("#index-stat-skipped").textContent = n(bg.skipped);
        $("#index-stat-errors").textContent = n(bg.errors);
      }
      $("#index-stat-elapsed").textContent = fmtDuration(bg.elapsed_sec);
      $("#index-stat-eta").textContent = bg.eta_sec != null ? "≈ " + fmtDuration(bg.eta_sec) : "počítám…";

      const runningNotes = [];
      if (custSt && custSt.running) runningNotes.push("hledání vlastních předmětů");
      if (aiSt && aiSt.running) runningNotes.push("AI popisy a přepis řeči");
      if (anSt && anSt.running) runningNotes.push("analýza záběrů a zvuků");
      const baseNote = st.stage === "done"
        ? "Základní indexace je hotová (hledat už můžete) · "
        : "";
      resBox.textContent = `${baseNote}Na pozadí probíhá: ${runningNotes.join(" + ")}. Práci můžete pozastavit výše.`;
      return;
    }

    let frac = indexFraction(st);
    if (st.stage === "faces" || st.stage === "duplicates" || st.stage === "done") frac = 1;

    // Odhad zbývajícího času ve Fázi 1 (zvlášť fotky a objem/délka videí)
    let eta = "–";
    if (running && !indeterminate) {
      if (st.eta_sec !== undefined && st.eta_sec !== null) {
        eta = "≈ " + fmtDuration(st.eta_sec);
      } else if (frac !== null && frac < 1) {
        if (indexUi.procStart === null) {
          indexUi.procStart = st.elapsed_sec;
          indexUi.procDone0 = frac;
        }
        const spent = st.elapsed_sec - indexUi.procStart;
        const gained = frac - indexUi.procDone0;
        if (spent > 3 && gained > 0.0005) {
          eta = "≈ " + fmtDuration((spent / gained) * (1 - frac));
        } else {
          eta = "počítám…";
        }
      }
    }

    const pct = frac === null ? null : Math.floor(frac * 100);

    let stageText = st.stage_label || "–";
    if (st.stage === "scanning" && st.scanned) stageText += ` (${st.scanned.toLocaleString("cs-CZ")} souborů)`;
    $("#index-stage").textContent = stageText;
    $("#index-percent").textContent = indeterminate || pct === null ? "" : `${pct} %`;
    track.classList.toggle("indeterminate", indeterminate);
    track.classList.toggle("done", st.stage === "done");
    $("#index-fill").style.width = `${pct || 0}%`;
    $("#index-current").textContent = st.current || "\u00a0";

    $("#index-stat-photos").textContent = `${n(st.photos_done)} / ${n(st.photos_total)}`;
    $("#index-stat-videos").textContent = `${n(st.videos_done)} / ${n(st.videos_total)}`;
    $("#index-stat-skipped").textContent = n(st.skipped);
    const totalErrors = (finished && st.result)
      ? Number(st.result.photos_errors || 0) + Number(st.result.videos_errors || 0)
      : Number(st.errors || 0);
    $("#index-stat-errors").textContent = n(totalErrors);
    $("#index-stat-elapsed").textContent = fmtDuration(st.elapsed_sec);
    $("#index-stat-eta").textContent = eta;

    if (st.stage === "error") {
      resBox.classList.add("err");
      resBox.textContent = st.error || "Neznámá chyba";
    } else if (finished && st.result) {
      const r = st.result;
      const parts = [
        `${n(r.photos_indexed)} fotek a ${n(r.videos_indexed)} videí zpracováno`,
        `${n(r.skipped_unchanged)} beze změny přeskočeno`,
      ];
      if (r.photos_errors || r.videos_errors) parts.push(`${n((r.photos_errors || 0) + (r.videos_errors || 0))} souborů nešlo přečíst`);
      if (r.total_persons !== undefined) parts.push(`osob: ${n(r.total_persons)}`);
      if (r.duplicate_groups !== undefined) parts.push(`skupin duplicit: ${n(r.duplicate_groups)}`);
      resBox.classList.toggle("ok", st.stage === "done");
      const prefix = st.stage === "stopped" ? "Zastaveno. " : "Hotovo. ";
      resBox.textContent = prefix + parts.join(" · ");
    } else {
      resBox.textContent = "";
    }
  }

  async function pollIndexStatus() {
    let st;
    try {
      st = await apiJson("/api/index/status");
    } catch (_) {
      return;
    }
    renderIndexStatus(st);
    if (st.running) {
      indexUi.wasRunning = true;
      clearTimeout(indexUi.timer);
      const modalOpen = !$("#index-modal").classList.contains("hidden");
      indexUi.timer = setTimeout(pollIndexStatus, modalOpen ? 1000 : 1800);
    } else if (indexUi.wasRunning) {
      indexUi.wasRunning = false;
      indexUi.procStart = null;
      if (st.stage === "error") showToast(`Indexace selhala: ${st.error}`, "err");
      else showToast(st.stage === "stopped" ? "Indexace zastavena — příště naváže" : "Základní indexace dokončena");
      await Promise.all([loadStatus(), loadFacets()]);
      await runSearch(true);
      if (state.tab === "people") loadPeople();
      if (state.tab === "duplicates") loadDuplicates();
      loadCustomObjects(); // server po indexaci sám prohledá nové soubory na vlastní předměty
      pollAiStatus(); // na pozadí mohly navázat AI popisy a přepisy řeči
      mapUi.key = null; // nová místa na mapě
      if (state.tab === "map") loadMapPoints(true);
    }
  }

  // --- GPU akcelerace: na čem indexace poběží ---
  const ACCEL_MODELS = [
    ["siglip", "Popis scény"],
    ["yolo", "Předměty"],
    ["faces", "Obličeje"],
    ["ocr", "Text (OCR)"],
  ];
  let hardwareInfo = null;

  async function loadHardware(refresh = false) {
    const panel = $("#accel-panel");
    panel.classList.remove("hidden");
    if (!hardwareInfo || refresh) {
      $("#accel-title").textContent = "Kontroluji grafickou kartu…";
      try {
        hardwareInfo = await apiJson(`/api/hardware${refresh ? "?refresh=1" : ""}`);
      } catch (e) {
        hardwareInfo = null;
        panel.classList.add("hidden");
        return;
      }
    }
    renderAccel(lastIndexStatus);
  }

  function renderAccel(st) {
    if (gpuRepairing) return;
    const hw = hardwareInfo;
    const panel = $("#accel-panel");
    if (!hw || hw.mock) {
      panel.classList.add("hidden");
      return;
    }
    // Za běhu skutečný stav modelů z indexace, jinak odhad z kontroly prostředí
    const live = st && st.running && st.accel;
    const torchDev = hw.torch_cuda ? "cuda" : "cpu";
    const ortDev = hw.ort_cuda ? "cuda" : "cpu";
    const accel = live || { siglip: torchDev, yolo: torchDev, faces: ortDev, ocr: ortDev };
    const devices = Object.values(accel).filter((d) => d === "cuda" || d === "cpu");
    const anyCpu = devices.includes("cpu") || (!live && (hw.problems || []).length > 0);
    panel.classList.toggle("ok", !anyCpu);
    panel.classList.toggle("warn", anyCpu);

    const gpu = hw.gpu_name ? `${hw.gpu_name}${hw.vram_total_gb ? ` · ${hw.vram_total_gb} GB` : ""}` : "";
    $("#accel-title").textContent = !anyCpu
      ? `Indexace běží na grafické kartě${gpu ? " — " + gpu : ""}`
      : (gpu ? `${gpu} — část AI běží jen na procesoru` : "Grafická karta se nevyužívá — AI běží na procesoru");

    const models = $("#accel-models");
    models.replaceChildren();
    if (accel) {
      for (const [key, label] of ACCEL_MODELS) {
        const dev = accel[key];
        if (dev !== "cuda" && dev !== "cpu") continue;
        const li = document.createElement("li");
        li.className = dev === "cuda" ? "gpu" : "cpu";
        li.append(`${label} `);
        const b = document.createElement("b");
        b.textContent = dev === "cuda" ? "GPU" : "CPU";
        li.append(b);
        models.append(li);
      }
    }

    const probs = $("#accel-problems");
    probs.replaceChildren();
    if (anyCpu) {
      for (const p of hw.problems || []) {
        const li = document.createElement("li");
        li.textContent = p;
        probs.append(li);
      }
    }
    const fix = $("#accel-fix");
    fix.textContent = anyCpu && hw.fix_hint ? hw.fix_hint : "";
    fix.classList.toggle("hidden", !(anyCpu && hw.fix_hint));
    $("#accel-actions").classList.toggle("hidden", !(anyCpu && hw.fixable && !live));
  }

  let gpuRepairing = false;

  async function repairGpu(btn) {
    if (gpuRepairing) return;
    const ok = window.confirm(
      "Findex se teď na pár minut zavře, stáhne správné knihovny pro grafickou kartu a sám se znovu spustí.\n\n" +
      "Průběh uvidíte v novém černém okně. Pokračovat?"
    );
    if (!ok) return;
    await withBusy(btn, async () => {
      try {
        await apiJson("/api/hardware/repair", { method: "POST" });
      } catch (e) {
        showToast(e.message, "err");
        return;
      }
      gpuRepairing = true;
      const panel = $("#accel-panel");
      panel.classList.add("repairing");
      $("#accel-title").textContent = "Opravuji GPU akceleraci…";
      $("#accel-models").replaceChildren();
      $("#accel-problems").replaceChildren();
      $("#accel-actions").classList.add("hidden");
      $("#accel-refresh").classList.add("hidden");
      $("#index-start").disabled = true;
      const fix = $("#accel-fix");
      fix.classList.remove("hidden");
      fix.textContent =
        "Findex se zavřel a v novém okně stahuje knihovny (může to trvat několik minut). " +
        "Až bude hotovo, otevře se znovu sám — tuto stránku pak můžete zavřít.";
      waitForRestart();
    });
  }

  async function waitForRestart() {
    // nejdřív počkat, až server zmizí, pak až znovu naběhne
    let wentDown = false;
    const started = Date.now();
    for (;;) {
      await new Promise((r) => setTimeout(r, 3000));
      let up = false;
      try {
        const res = await fetch("/api/status", { cache: "no-store" });
        up = res.ok;
      } catch (_) {
        up = false;
      }
      if (!up) wentDown = true;
      if (up && (wentDown || Date.now() - started > 60000)) {
        location.reload();
        return;
      }
    }
  }

  function renderIndexSources(preselect) {
    const ul = $("#index-src-list");
    const list = sourcesList();
    ul.innerHTML = "";
    if (!list.length) {
      ul.innerHTML = '<li class="src-empty">Zatím žádná složka — klikněte na „Spravovat složky a disky…“.</li>';
      return;
    }
    for (const src of list) {
      const li = document.createElement("li");
      const checked = src.connected && (!preselect || preselect.includes(src.id));
      li.className = `index-src${src.connected ? "" : " offline"}`;
      li.innerHTML = `
        <label class="checkbox-label">
          <input type="checkbox" value="${src.id}" ${checked ? "checked" : ""} ${src.connected ? "" : "disabled"} />
          <span><strong>${escHtml(src.alias)}</strong>
            <span class="muted-xs">${src.connected ? escHtml(src.resolved_path || "") : "odpojeno — připojte disk"}</span></span>
        </label>
        <span class="muted-xs index-src-count">${src.files ? `${src.files.toLocaleString("cs-CZ")} v indexu` : "nové"}</span>`;
      ul.appendChild(li);
    }
  }

  function openIndexModal(preselect = null, autostart = false) {
    renderIndexSources(Array.isArray(preselect) ? preselect : null);
    $("#index-start").disabled = false;
    $("#index-modal").classList.remove("hidden");
    pollIndexStatus();
    loadHardware();
    pollAiStatus();
    pollAnalysisStatus();
    pollGeoStatus();
    pollImprove();
    checkMissing(false);
    if (autostart === true) startIndexing($("#index-start"));
  }

  // --- Mapa: kde vznikly fotky a videa (100 % bez API klíčů) ---
  const OSM_TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png";
  const OSM_TILE_OPTS = {
    maxZoom: 19,
    referrerPolicy: "strict-origin-when-cross-origin",
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  };
  const ESRI_STREET_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}";
  const ESRI_STREET_OPTS = { maxZoom: 19, attribution: "Mapa &copy; Esri, OpenStreetMap" };
  const BASEMAPS = {
    dark: {
      url: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
      opts: { maxZoom: 19, maxNativeZoom: 15, attribution: "Mapa &copy; Esri, HERE, Garmin, &copy; OpenStreetMap contributors" },
      labelsUrl: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
      labelsOpts: { maxZoom: 19, maxNativeZoom: 15, pane: "labelsPane", opacity: 0.92 },
      slateBoost: true,
      darkFilter: false,
      fallbackUrl: OSM_TILE_URL,
      fallbackOpts: OSM_TILE_OPTS,
      fallbackDarkFilter: true,
    },
    "dark-osm": {
      url: OSM_TILE_URL,
      opts: OSM_TILE_OPTS,
      fallbackUrl: ESRI_STREET_URL,
      fallbackOpts: ESRI_STREET_OPTS,
      darkFilter: true,
    },
    streets: {
      url: OSM_TILE_URL,
      opts: OSM_TILE_OPTS,
      fallbackUrl: ESRI_STREET_URL,
      fallbackOpts: ESRI_STREET_OPTS,
      darkFilter: false,
    },
    sat: {
      url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      opts: { maxZoom: 19, attribution: "Snímky &copy; Esri, Maxar, Earthstar Geographics" },
      darkFilter: false,
    },
  };
  const MAP_PAGE = 90;
  const MAP_CLUSTER_CELL_PX = 54;
  const MAP_DEG2RAD = Math.PI / 180;
  const savedMapLayer = localStorage.getItem("findex-map-layer");
  const mapUi = {
    map: null, loading: null, base: null, baseLabels: null,
    layer: savedMapLayer === "heat" || savedMapLayer === "both" || savedMapLayer === "dots" ? savedMapLayer : "heat",
    markersLayer: null, heat: null, heatDirty: true, pinIcons: null,
    points: [], lats: null, lons: null, normX: null, normY: null, approxFlag: null,
    visible: [], clusterPoints: null, shown: 0, key: null, total: 0, withoutGps: 0, approx: 0,
    tilesOk: 0, tilesBad: 0, focus: null, hover: null, pendingFocus: null, moveTimer: null,
    loadSeq: 0, panelScrollBound: false,
    allPoints: [], year: "", route: false, routeLayer: null, places: null,
    showForeign: localStorage.getItem("findex-map-foreign") === "1",
  };

  /** Body, které se smějí ukázat: screenshoty a přijaté soubory jen po zapnutí. */
  function mapBasePoints() {
    // „jen screenshoty“ v galerii = uživatel je chce vidět, i na mapě
    if (mapUi.showForeign || state.search.exclude_origins.includes("camera")) return mapUi.allPoints;
    return mapUi.allPoints.filter((p) => !p[7]);
  }

  // --- Rok, trasa a skok na místo ---

  /** Body po výběru roku; přepnutí roku nic nestahuje. */
  function applyMapYear(refit) {
    const y = mapUi.year;
    mapUi.clusterPoints = null;
    $("#map-cluster-clear")?.classList.add("hidden");
    const base = mapBasePoints();
    indexMapPoints(y ? base.filter((p) => (y === "?" ? !p[4] : p[4] && p[4].startsWith(y))) : base);
    if (refit && mapUi.points.length) fitMapToPoints();
    applyMapLayer();
  }

  function fillMapYears() {
    const counts = new Map();
    for (const p of mapBasePoints()) {
      const y = p[4] ? p[4].slice(0, 4) : "?";
      counts.set(y, (counts.get(y) || 0) + 1);
    }
    const years = [...counts.keys()].sort((a, b) => (a === "?" ? 1 : b === "?" ? -1 : b.localeCompare(a)));
    if (mapUi.year && !counts.has(mapUi.year)) mapUi.year = "";
    const sel = $("#map-year");
    sel.innerHTML = `<option value="">Všechny roky</option>` + years.map((y) =>
      `<option value="${escHtml(y)}">${y === "?" ? "Bez data" : escHtml(y)} (${counts.get(y).toLocaleString("cs-CZ")})</option>`).join("");
    sel.value = mapUi.year;
  }

  const MAP_ROUTE_MAX = 20000;
  /** Spojnice míst podle času. Mezera delší než dva dny ji přeruší, aby nespojovala různé cesty. */
  function renderMapRoute() {
    if (!mapUi.map) return;
    if (mapUi.routeLayer) {
      mapUi.map.removeLayer(mapUi.routeLayer);
      mapUi.routeLayer = null;
    }
    const btn = $("#map-route");
    btn.setAttribute("aria-pressed", String(mapUi.route));
    btn.classList.toggle("active", mapUi.route);
    if (!mapUi.route) return;
    const pts = mapUi.points;
    if (pts.length > MAP_ROUTE_MAX) {
      mapUi.route = false;
      renderMapRoute();
      return showToast("Trasa se kreslí nejvýš z 20 000 fotek. Vyberte rok nebo použijte filtry v galerii.", "err");
    }
    const lines = [];
    let line = [];
    let lastDay = null;
    for (let i = pts.length - 1; i >= 0; i--) {
      const p = pts[i];
      if (!p[4] || p[6] > 5000) continue; // bez data nebo s hodně nepřesným odhadem polohy by čára lhala
      const day = Date.parse(p[4]) / 86400000;
      if (lastDay !== null && day - lastDay > 2) {
        if (line.length > 1) lines.push(line);
        line = [];
      }
      lastDay = day;
      const prev = line[line.length - 1];
      if (!prev || Math.abs(prev[0] - p[1]) > 0.0002 || Math.abs(prev[1] - p[2]) > 0.0003) line.push([p[1], p[2]]);
    }
    if (line.length > 1) lines.push(line);
    mapUi.routeLayer = L.polyline(lines, { color: "#8fd3ff", weight: 2.5, opacity: 0.8, interactive: false, smoothFactor: 1.5 }).addTo(mapUi.map);
    if (!lines.length) showToast("Není co spojit: mezi fotkami jsou víc než dva dny, jsou z jednoho místa, nebo nemají datum.");
  }

  const foldText = (t) => String(t || "").normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().trim();

  async function loadMapPlaces() {
    if (mapUi.places) return;
    mapUi.places = [];
    try {
      mapUi.places = (await apiJson("/api/map/places")).places;
      $("#map-places").innerHTML = mapUi.places.slice(0, 400).map((x) => `<option value="${escHtml(x.name)}">${countFiles(x.count)}</option>`).join("");
    } catch (_) {
      mapUi.places = null;
    }
  }

  function goToMapPlace(text, exactOnly) {
    const q = foldText(text);
    if (!q || !mapUi.map || !mapUi.places) return;
    const hit = mapUi.places.find((x) => foldText(x.name) === q)
      || (!exactOnly && (mapUi.places.find((x) => foldText(x.name).startsWith(q)) || mapUi.places.find((x) => foldText(x.name).includes(q))));
    if (!hit) {
      if (!exactOnly) showToast(`Místo „${text.trim()}“ mezi vašimi fotkami není.`, "err");
      return;
    }
    const [s, w, n, e] = hit.bounds;
    mapUi.map.fitBounds([[s, w], [n, e]], { padding: [60, 60], maxZoom: 14 });
  }

  function clearMapHover() {
    if (mapUi.hover && mapUi.map) {
      try { mapUi.map.removeLayer(mapUi.hover); } catch (_) {}
    }
    mapUi.hover = null;
  }

  function countFiles(n) {
    const w = n === 1 ? "soubor" : n >= 2 && n <= 4 ? "soubory" : "souborů";
    return `${n.toLocaleString("cs-CZ")} ${w}`;
  }

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const el = document.createElement("script");
      el.src = src;
      el.onload = resolve;
      el.onerror = () => reject(new Error(`Nejde načíst ${src}`));
      document.head.appendChild(el);
    });
  }

  function ensureLeaflet() {
    if (!mapUi.loading) {
      const l = document.createElement("link");
      l.rel = "stylesheet";
      l.href = "/static/vendor/leaflet/leaflet.css";
      document.head.appendChild(l);
      mapUi.loading = loadScript("/static/vendor/leaflet/leaflet.js");
    }
    return mapUi.loading;
  }

  function setBasemap(name, useFallback = false) {
    if (!BASEMAPS[name]) name = "dark";
    localStorage.setItem("findex-map-base", name);
    $("#map-base").value = name;
    if (mapUi.base) {
      mapUi.map.removeLayer(mapUi.base);
      mapUi.base = null;
    }
    if (mapUi.baseLabels) {
      mapUi.map.removeLayer(mapUi.baseLabels);
      mapUi.baseLabels = null;
    }
    mapUi.tilesOk = 0;
    mapUi.tilesBad = 0;
    $("#map-offline").classList.add("hidden");
    const cfg = BASEMAPS[name];
    const canvas = $("#map-canvas");
    if (canvas) {
      const useDarkFilter = Boolean(useFallback ? (cfg.fallbackDarkFilter ?? cfg.darkFilter) : cfg.darkFilter);
      canvas.classList.toggle("map-base-dark", useDarkFilter);
      canvas.classList.toggle("map-base-slate", Boolean(!useFallback && cfg.slateBoost));
    }
    const url = useFallback && cfg.fallbackUrl ? cfg.fallbackUrl : cfg.url;
    const opts = useFallback && cfg.fallbackOpts ? cfg.fallbackOpts : cfg.opts;
    const layer = L.tileLayer(url, opts);
    mapUi.base = layer;
    layer.on("tileload", () => {
      if (mapUi.base !== layer) return;
      mapUi.tilesOk++;
      $("#map-offline").classList.add("hidden");
    });
    layer.on("tileerror", () => {
      if (mapUi.base !== layer) return;
      mapUi.tilesBad++;
      if (mapUi.tilesBad >= 4 && mapUi.tilesOk === 0) {
        if (!useFallback && cfg.fallbackUrl) {
          setBasemap(name, true);
        } else {
          $("#map-offline").classList.remove("hidden");
        }
      }
    });
    layer.addTo(mapUi.map);
    if (!useFallback && cfg.labelsUrl) {
      mapUi.baseLabels = L.tileLayer(cfg.labelsUrl, cfg.labelsOpts).addTo(mapUi.map);
    }
  }

  function initMap() {
    const map = L.map("map-canvas", { worldCopyJump: true, preferCanvas: true, zoomSnap: 1 }).setView([49.8, 15.5], 7);
    const labelsPane = map.createPane("labelsPane");
    labelsPane.classList.add("leaflet-labels-pane");
    labelsPane.style.zIndex = "450";
    labelsPane.style.pointerEvents = "none";
    mapUi.map = map;
    mapUi.markersLayer = L.layerGroup().addTo(map);
    setBasemap(localStorage.getItem("findex-map-base") || "dark");
    map.on("movestart zoomstart", clearMapHover);
    map.on("moveend zoomend", () => {
      clearTimeout(mapUi.moveTimer);
      mapUi.moveTimer = setTimeout(() => {
        renderMapViewport();
      }, 45);
    });
    map.on("click", handleHeatMapClick);
    map.on("mousemove", handleHeatMapHover);
    map.on("mouseout", () => $("#map-canvas")?.classList.remove("map-heat-pointer"));
    map.on("popupopen", (e) => {
      const el = e.popup.getElement();
      if (!el) return;
      el.querySelectorAll("[data-open]").forEach((node) => {
        node.onclick = (ev) => {
          ev.preventDefault();
          ev.stopPropagation();
          if (window.L && L.DomEvent) L.DomEvent.stopPropagation(ev);
          clearMapHover();
          openLightboxByMediaId(Number(node.dataset.open));
        };
      });
    });
    if (!mapUi.panelScrollBound) {
      mapUi.panelScrollBound = true;
      const side = document.querySelector(".map-side");
      const grid = $("#map-grid");
      const onPanelScroll = (el) => {
        if (!el || mapUi.shown >= mapUi.visible.length) return;
        if (el.scrollTop + el.clientHeight >= el.scrollHeight - 280) {
          renderMapGrid();
        }
      };
      if (side) side.addEventListener("scroll", () => onPanelScroll(side), { passive: true });
      if (grid) grid.addEventListener("scroll", () => onPanelScroll(grid), { passive: true });
    }
  }

  function getPinIcon(type, approxM = 0) {
    if (!mapUi.pinIcons) {
      mapUi.pinIcons = {
        p0: L.divIcon({ className: "fx-pin", iconSize: [14, 14] }),
        p1: L.divIcon({ className: "fx-pin approx", iconSize: [14, 14] }),
        v0: L.divIcon({ className: "fx-pin video", iconSize: [14, 14] }),
        v1: L.divIcon({ className: "fx-pin video approx", iconSize: [14, 14] }),
      };
    }
    return mapUi.pinIcons[(type === "v" ? "v" : "p") + (approxM ? "1" : "0")];
  }

  function makeClusterIcon(n) {
    const size = n < 10 ? 34 : n < 100 ? 40 : n < 1000 ? 48 : 56;
    const label = n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k` : String(n);
    return L.divIcon({
      html: `<span>${label}</span>`,
      className: `fx-cluster${n >= 100 ? " big" : ""}`,
      iconSize: [size, size],
    });
  }

  function fmtAccuracy(m) {
    const v = Number(m || 0);
    if (!v) return "";
    return v >= 1000 ? `±${(v / 1000).toLocaleString("cs-CZ", { maximumFractionDigits: 1 })} km` : `±${Math.round(v / 10) * 10} m`;
  }

  function indexMapPoints(points) {
    const n = points.length;
    const lats = new Float64Array(n);
    const lons = new Float64Array(n);
    const normX = new Float64Array(n);
    const normY = new Float64Array(n);
    const approxFlag = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const p = points[i];
      const lat = Number(p[1]);
      const lon = Number(p[2]);
      lats[i] = lat;
      lons[i] = lon;
      normX[i] = (lon + 180) / 360;
      const cl = lat < -85.05112878 ? -85.05112878 : lat > 85.05112878 ? 85.05112878 : lat;
      const s = Math.sin(cl * MAP_DEG2RAD);
      normY[i] = 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI);
      approxFlag[i] = p[6] ? 1 : 0;
    }
    mapUi.points = points;
    mapUi.lats = lats;
    mapUi.lons = lons;
    mapUi.normX = normX;
    mapUi.normY = normY;
    mapUi.approxFlag = approxFlag;
    mapUi.heatDirty = true;
  }

  function showClusterInPanel(points) {
    mapUi.clusterPoints = points;
    mapUi.visible = points;
    mapUi.shown = 0;
    $("#map-grid").innerHTML = "";
    const n = points.length;
    $("#map-count").textContent = `Shluk: ${countFiles(n)}`;
    $("#map-filters-note").textContent = "Vybrán shluk na stejném místě — prohlížejte fotky přímo tady.";
    $("#map-cluster-clear")?.classList.remove("hidden");
    $("#map-to-gallery").disabled = n === 0;
    renderMapGrid();
  }

  function clearClusterSelection() {
    mapUi.clusterPoints = null;
    $("#map-cluster-clear")?.classList.add("hidden");
    renderMapViewport();
  }

  function openPinPopup(p, latLng) {
    const html = `${p[5] ? `<img src="${thumbUrl(p[5])}" alt="" data-open="${p[0]}" title="Otevřít" data-hide-on-error="1" />` : ""}
      <div class="fx-popup-meta">${p[3] === "v" ? "Video" : "Fotka"}${p[4] ? ` · ${escHtml(p[4])}` : ""}${p[6] ? ` · odhad ${fmtAccuracy(p[6])}` : ""} · <button type="button" class="btn-link" data-open="${p[0]}">Otevřít</button></div>`;
    L.popup({ className: "fx-popup", closeButton: false, minWidth: 180 })
      .setLatLng(latLng)
      .setContent(html)
      .openOn(mapUi.map);
  }

  function handleClusterClick(cell) {
    const spanLat = cell.maxLat - cell.minLat;
    const spanLon = cell.maxLon - cell.minLon;
    const maxZ = mapUi.map.getMaxZoom() || 18;
    if ((spanLat > 0.00008 || spanLon > 0.00012) && mapUi.map.getZoom() < maxZ) {
      mapUi.clusterPoints = null;
      $("#map-cluster-clear")?.classList.add("hidden");
      mapUi.map.fitBounds(
        [[cell.minLat, cell.minLon], [cell.maxLat, cell.maxLon]],
        { padding: [50, 50], maxZoom: maxZ }
      );
      return;
    }
    // Fotky na stejném místě (nebo maximální zoom) — okamžitě otevřít v pravém panelu bez zasekávání prohlížeče
    const pts = cell.indices.map((idx) => mapUi.points[idx]);
    showClusterInPanel(pts);
    const first = pts[0];
    if (first) {
      const html = `${first[5] ? `<img src="${thumbUrl(first[5])}" alt="" data-open="${first[0]}" title="Otevřít první fotku" data-hide-on-error="1" />` : ""}
        <div class="fx-popup-meta">${countFiles(pts.length)} na tomto místě · zobrazeno v panelu vpravo · <button type="button" class="btn-link" data-open="${first[0]}">Otevřít první</button></div>`;
      L.popup({ className: "fx-popup", closeButton: true, minWidth: 200 })
        .setLatLng([cell.sumLat / cell.count, cell.sumLon / cell.count])
        .setContent(html)
        .openOn(mapUi.map);
    }
  }

  function renderMapViewport() {
    if (!mapUi.map || !mapUi.markersLayer) return;
    const pts = mapUi.points;
    const n = pts.length;
    const wantDots = mapUi.layer !== "heat";
    const layer = mapUi.markersLayer;

    if (!n) {
      layer.clearLayers();
      if (!mapUi.clusterPoints) updateMapPanelFromVisible([], 0);
      return;
    }

    const b = mapUi.map.getBounds();
    const padVis = b.pad(0.02);
    const padDraw = b.pad(0.12);
    const visS = padVis.getSouth(), visN = padVis.getNorth();
    const visW = padVis.getWest(), visE = padVis.getEast();
    const drwS = padDraw.getSouth(), drwN = padDraw.getNorth();
    const drwW = padDraw.getWest(), drwE = padDraw.getEast();
    const checkWrap = drwW < -180 || drwE > 180;

    const zoom = mapUi.map.getZoom();
    const cellPx = mapUi.layer === "both" ? 72 : MAP_CLUSTER_CELL_PX;
    const invCell = (256 * Math.pow(2, zoom)) / cellPx;
    const lats = mapUi.lats;
    const lons = mapUi.lons;
    const normX = mapUi.normX;
    const normY = mapUi.normY;
    const approxFlag = mapUi.approxFlag;

    const updatePanel = !mapUi.clusterPoints;
    const visible = updatePanel ? [] : null;
    let nApprox = 0;
    const cells = wantDots ? new Map() : null;

    for (let i = 0; i < n; i++) {
      const lat = lats[i];
      if (lat < drwS || lat > drwN) continue;
      let lon = lons[i];
      let wrapShift = 0;
      if (lon < drwW || lon > drwE) {
        if (!checkWrap) continue;
        if (lon + 360 >= drwW && lon + 360 <= drwE) {
          lon += 360;
          wrapShift = 1;
        } else if (lon - 360 >= drwW && lon - 360 <= drwE) {
          lon -= 360;
          wrapShift = -1;
        } else {
          continue;
        }
      }

      if (updatePanel && lat >= visS && lat <= visN && lon >= visW && lon <= visE) {
        visible.push(pts[i]);
        if (approxFlag[i]) nApprox++;
      }

      if (cells) {
        const gx = Math.floor((normX[i] + wrapShift) * invCell);
        const gy = Math.floor(normY[i] * invCell);
        const key = (gx + 8388608) * 16777216 + gy;
        let cell = cells.get(key);
        if (cell === undefined) {
          cells.set(key, {
            count: 1,
            firstIdx: i,
            indices: [i],
            sumLat: lat,
            sumLon: lon,
            minLat: lat,
            maxLat: lat,
            minLon: lon,
            maxLon: lon,
          });
        } else {
          cell.count++;
          cell.indices.push(i);
          cell.sumLat += lat;
          cell.sumLon += lon;
          if (lat < cell.minLat) cell.minLat = lat;
          if (lat > cell.maxLat) cell.maxLat = lat;
          if (lon < cell.minLon) cell.minLon = lon;
          if (lon > cell.maxLon) cell.maxLon = lon;
        }
      }
    }

    layer.clearLayers();
    if (cells) {
      for (const cell of cells.values()) {
        if (cell.count === 1) {
          const p = pts[cell.firstIdx];
          const ll = [cell.sumLat, cell.sumLon];
          const m = L.marker(ll, { icon: getPinIcon(p[3], p[6]), keyboard: false });
          m.on("click", () => openPinPopup(p, ll));
          layer.addLayer(m);
        } else {
          const ll = [cell.sumLat / cell.count, cell.sumLon / cell.count];
          const m = L.marker(ll, { icon: makeClusterIcon(cell.count), keyboard: false });
          m.on("click", () => handleClusterClick(cell));
          layer.addLayer(m);
        }
      }
    }

    if (updatePanel) {
      updateMapPanelFromVisible(visible, nApprox);
    }
  }

  let densityLutCache = null;
  function getDensityLut() {
    if (densityLutCache) return densityLutCache;
    const stops = [
      [0.00, 24, 12, 68, 0],
      [0.05, 66, 26, 138, 132],
      [0.18, 118, 42, 184, 198],
      [0.36, 178, 38, 138, 224],
      [0.55, 224, 62, 62, 238],
      [0.72, 246, 128, 26, 246],
      [0.86, 255, 206, 46, 252],
      [0.95, 255, 244, 168, 255],
      [1.00, 255, 253, 232, 255],
    ];
    const lut = new Uint8ClampedArray(256 * 4);
    let si = 0;
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      while (si < stops.length - 2 && t > stops[si + 1][0]) si++;
      const a = stops[si];
      const b = stops[si + 1];
      const span = b[0] - a[0];
      const u = span > 0 ? Math.max(0, Math.min(1, (t - a[0]) / span)) : 0;
      const o = i * 4;
      lut[o] = Math.round(a[1] + (b[1] - a[1]) * u);
      lut[o + 1] = Math.round(a[2] + (b[2] - a[2]) * u);
      lut[o + 2] = Math.round(a[3] + (b[3] - a[3]) * u);
      lut[o + 3] = Math.round(a[4] + (b[4] - a[4]) * u);
    }
    densityLutCache = lut;
    return lut;
  }

  function binomial3x3(src, dst, tmp, w, h) {
    for (let y = 0; y < h; y++) {
      const row = y * w;
      if (w === 1) {
        tmp[row] = src[row];
        continue;
      }
      tmp[row] = (3 * src[row] + src[row + 1]) * 0.25;
      for (let x = 1; x < w - 1; x++) {
        tmp[row + x] = (src[row + x - 1] + 2 * src[row + x] + src[row + x + 1]) * 0.25;
      }
      tmp[row + w - 1] = (src[row + w - 2] + 3 * src[row + w - 1]) * 0.25;
    }
    for (let x = 0; x < w; x++) {
      if (h === 1) {
        dst[x] = tmp[x];
        continue;
      }
      dst[x] = (3 * tmp[x] + tmp[w + x]) * 0.25;
      for (let y = 1; y < h - 1; y++) {
        const idx = y * w + x;
        dst[idx] = (tmp[idx - w] + 2 * tmp[idx] + tmp[idx + w]) * 0.25;
      }
      const last = (h - 1) * w + x;
      dst[last] = (tmp[last - w] + 3 * tmp[last]) * 0.25;
    }
  }

  function boxBlurPass(src, dst, tmp, w, h, r) {
    const inv = 1 / (2 * r + 1);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let acc = 0;
      for (let k = -r; k <= r; k++) {
        const idx = k < 0 ? 0 : k >= w ? w - 1 : k;
        acc += src[row + idx];
      }
      for (let x = 0; x < w; x++) {
        tmp[row + x] = acc * inv;
        if (x + 1 < w) {
          const addIdx = x + r + 1 < w ? x + r + 1 : w - 1;
          const subIdx = x - r >= 0 ? x - r : 0;
          acc += src[row + addIdx] - src[row + subIdx];
        }
      }
    }
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -r; k <= r; k++) {
        const yy = k < 0 ? 0 : k >= h ? h - 1 : k;
        acc += tmp[yy * w + x];
      }
      for (let y = 0; y < h; y++) {
        dst[y * w + x] = acc * inv;
        if (y + 1 < h) {
          const addY = y + r + 1 < h ? y + r + 1 : h - 1;
          const subY = y - r >= 0 ? y - r : 0;
          acc += tmp[addY * w + x] - tmp[subY * w + x];
        }
      }
    }
  }

  function createDensityLayer(onStats) {
    const CELL_PX = 2;
    const MIN_SCORE = 0.06;
    const HIST_BINS = 64;
    const HIST_MAX = 16;
    const DensityLayer = L.Layer.extend({
      initialize(statsCb) {
        this._onStats = statsCb;
        this._normX = null;
        this._normY = null;
        this._count = 0;
        this._bufCap = 0;
        this._raw = null;
        this._work = null;
        this._fine = null;
        this._fineScore = null;
        this._glow = null;
        this._tmp = null;
        this._scoreCap = 0;
        this._scores = null;
        this._gw = 0;
        this._gh = 0;
        this._hasData = false;
        this._hist = new Uint32Array(HIST_BINS);
      },
      setData(normX, normY, count) {
        this._normX = normX;
        this._normY = normY;
        this._count = count || 0;
        this.redraw();
      },
      onAdd(map) {
        this._map = map;
        if (!this._canvas) {
          const canvas = (this._canvas = L.DomUtil.create("canvas", "leaflet-density-layer leaflet-layer"));
          const originProp = L.DomUtil.testProp(["transformOrigin", "WebkitTransformOrigin", "msTransformOrigin"]);
          if (originProp) canvas.style[originProp] = "50% 50%";
          const animated = map.options.zoomAnimation && L.Browser.any3d;
          L.DomUtil.addClass(canvas, "leaflet-zoom-" + (animated ? "animated" : "hide"));
          this._ctx = canvas.getContext("2d");
          this._offCanvas = document.createElement("canvas");
          this._offCtx = this._offCanvas.getContext("2d");
        }
        map.getPanes().overlayPane.appendChild(this._canvas);
        map.on("moveend zoomend viewreset resize", this._reset, this);
        if (map.options.zoomAnimation && L.Browser.any3d) {
          map.on("zoomanim", this._animateZoom, this);
        }
        this._reset();
      },
      onRemove(map) {
        if (this._frame) {
          L.Util.cancelAnimFrame(this._frame);
          this._frame = null;
        }
        if (this._canvas && this._canvas.parentNode) {
          this._canvas.parentNode.removeChild(this._canvas);
        }
        map.off("moveend zoomend viewreset resize", this._reset, this);
        if (map.options.zoomAnimation && L.Browser.any3d) {
          map.off("zoomanim", this._animateZoom, this);
        }
        this._map = null;
      },
      redraw() {
        if (this._map && !this._frame && !this._map._animatingZoom) {
          this._frame = L.Util.requestAnimFrame(this._redraw, this);
        }
        return this;
      },
      _ensureBuffers(bufLen, scoreLen) {
        if (bufLen > this._bufCap) {
          this._bufCap = bufLen;
          this._raw = new Float32Array(bufLen);
          this._work = new Float32Array(bufLen);
          this._fine = new Float32Array(bufLen);
          this._fineScore = new Float32Array(bufLen);
          this._glow = new Float32Array(bufLen);
          this._tmp = new Float32Array(bufLen);
        }
        if (scoreLen > this._scoreCap) {
          this._scoreCap = scoreLen;
          this._scores = new Float32Array(scoreLen);
        }
      },
      _reset() {
        if (!this._map || !this._canvas) return;
        const topLeft = this._map.containerPointToLayerPoint([0, 0]);
        L.DomUtil.setPosition(this._canvas, topLeft);
        const sz = this._map.getSize();
        if (this._canvas.width !== sz.x || this._canvas.height !== sz.y) {
          this._canvas.width = sz.x;
          this._canvas.height = sz.y;
          this._canvas.style.width = `${sz.x}px`;
          this._canvas.style.height = `${sz.y}px`;
        }
        this.redraw();
      },
      _animateZoom(e) {
        if (!this._map || !this._canvas) return;
        const scale = this._map.getZoomScale(e.zoom);
        const offset = this._map._getCenterOffset(e.center)._multiplyBy(-scale).subtract(this._map._getMapPanePos());
        if (L.DomUtil.setTransform) {
          L.DomUtil.setTransform(this._canvas, offset, scale);
        } else {
          this._canvas.style[L.DomUtil.TRANSFORM] = `${L.DomUtil.getTranslateString(offset)} scale(${scale})`;
        }
      },
      hasDensityAt(cx, cy) {
        if (!this._hasData || !this._scores || !this._gw || !this._gh) return false;
        const gx = Math.floor(cx / CELL_PX);
        const gy = Math.floor(cy / CELL_PX);
        if (gx < 0 || gx >= this._gw || gy < 0 || gy >= this._gh) return false;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = gy + dy;
          if (yy < 0 || yy >= this._gh) continue;
          const row = yy * this._gw;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = gx + dx;
            if (xx >= 0 && xx < this._gw && this._scores[row + xx] >= 0.1) return true;
          }
        }
        return false;
      },
      _redraw() {
        this._frame = null;
        if (!this._map || !this._canvas || !this._ctx) return;
        const map = this._map;
        const sz = map.getSize();
        const width = sz.x;
        const height = sz.y;
        if (width <= 0 || height <= 0 || !this._count || !this._normX || !this._normY) {
          this._ctx.clearRect(0, 0, this._canvas.width, this._canvas.height);
          this._hasData = false;
          if (this._onStats) this._onStats(0, 0);
          return;
        }

        const zoom = map.getZoom();
        const gw = Math.ceil(width / CELL_PX);
        const gh = Math.ceil(height / CELL_PX);
        const rFine = zoom <= 7 ? 1 : zoom <= 10 ? 2 : zoom <= 13 ? 3 : zoom <= 15 ? 4 : 5;
        const rF = rFine === 1 ? 1 : Math.max(1, Math.round(rFine * 0.65));
        const rG = zoom <= 6 ? 3 : zoom <= 9 ? 4 : zoom <= 12 ? 5 : zoom <= 15 ? 7 : 9;
        const pad = Math.max(rF, rG) * 3 + 2;
        const bw = gw + 2 * pad;
        const bh = gh + 2 * pad;
        const bufLen = bw * bh;
        const nPix = gw * gh;
        this._ensureBuffers(bufLen, nPix);
        this._gw = gw;
        this._gh = gh;

        const raw = this._raw;
        raw.fill(0, 0, bufLen);

        const origin = map.getPixelBounds().min;
        const worldPx = 256 * Math.pow(2, zoom);
        const padPx = pad * CELL_PX;
        const minWrap = Math.floor((origin.x - padPx) / worldPx);
        const maxWrap = Math.floor((origin.x + width + padPx) / worldPx);
        const normX = this._normX;
        const normY = this._normY;
        const n = this._count;
        let visibleCount = 0;

        for (let i = 0; i < n; i++) {
          const cy = normY[i] * worldPx - origin.y;
          if (cy < -padPx || cy >= height + padPx) continue;
          const baseX = normX[i] * worldPx - origin.x;
          for (let w = minWrap; w <= maxWrap; w++) {
            const cx = baseX + w * worldPx;
            if (cx < -padPx || cx >= width + padPx) continue;
            const fx = cx / CELL_PX - 0.5 + pad;
            const fy = cy / CELL_PX - 0.5 + pad;
            const ix = Math.floor(fx);
            const iy = Math.floor(fy);
            if (ix < 0 || ix >= bw - 1 || iy < 0 || iy >= bh - 1) continue;
            const dx = fx - ix;
            const dy = fy - iy;
            const idx = iy * bw + ix;
            raw[idx] += (1 - dx) * (1 - dy);
            raw[idx + 1] += dx * (1 - dy);
            raw[idx + bw] += (1 - dx) * dy;
            raw[idx + bw + 1] += dx * dy;
            if (cx >= 0 && cx < width && cy >= 0 && cy < height) visibleCount++;
          }
        }

        if (visibleCount === 0) {
          this._ctx.clearRect(0, 0, width, height);
          this._hasData = false;
          if (this._onStats) this._onStats(0, 0);
          return;
        }

        const work = this._work;
        const fine = this._fine;
        const fineScore = this._fineScore;
        const glow = this._glow;
        const tmp = this._tmp;

        if (rFine === 1) {
          binomial3x3(raw, fine, tmp, bw, bh);
        } else {
          boxBlurPass(raw, fine, tmp, bw, bh, rF);
          boxBlurPass(fine, work, tmp, bw, bh, rF);
          boxBlurPass(work, fine, tmp, bw, bh, rF);
        }
        const fineScale = rFine === 1 ? 4.0 : 2 * Math.PI * rF * (rF + 1);
        for (let i = 0; i < bufLen; i++) {
          const v = fine[i];
          fineScore[i] = v > 1e-6 ? Math.log1p(v * fineScale) : 0;
        }
        boxBlurPass(fineScore, glow, tmp, bw, bh, rG);
        boxBlurPass(glow, work, tmp, bw, bh, rG);
        boxBlurPass(work, glow, tmp, bw, bh, rG);

        const scores = this._scores;
        const hist = this._hist;
        hist.fill(0);

        let maxScore = 0;
        let activePixels = 0;
        let max3x3Raw = 0;

        for (let y = 0; y < gh; y++) {
          const bRow = (y + pad) * bw + pad;
          const sRow = y * gw;
          for (let x = 0; x < gw; x++) {
            const off = bRow + x;
            const s = 0.75 * fineScore[off] + 0.55 * glow[off];
            scores[sRow + x] = s;
            if (s > maxScore) maxScore = s;
            if (s >= 0.08) {
              activePixels++;
              const bin = Math.min(HIST_BINS - 1, Math.floor((s / HIST_MAX) * HIST_BINS));
              hist[bin]++;
            }
            if (raw[off] > 0.08) {
              const sum3 =
                raw[off - bw - 1] + raw[off - bw] + raw[off - bw + 1] +
                raw[off - 1] + raw[off] + raw[off + 1] +
                raw[off + bw - 1] + raw[off + bw] + raw[off + bw + 1];
              if (sum3 > max3x3Raw) max3x3Raw = sum3;
            }
          }
        }

        let p995 = maxScore;
        if (activePixels > 0) {
          const target = Math.ceil(activePixels * 0.995);
          let cum = 0;
          for (let b = 0; b < HIST_BINS; b++) {
            cum += hist[b];
            if (cum >= target) {
              p995 = ((b + 1) / HIST_BINS) * HIST_MAX;
              break;
            }
          }
        }
        const refMax = Math.max(2.6, Math.min(maxScore, p995 * 1.15));
        const invRef = 1 / refMax;

        if (this._offCanvas.width !== gw || this._offCanvas.height !== gh) {
          this._offCanvas.width = gw;
          this._offCanvas.height = gh;
          this._imgData = this._offCtx.createImageData(gw, gh);
        } else if (!this._imgData) {
          this._imgData = this._offCtx.createImageData(gw, gh);
        }

        const data = this._imgData.data;
        const lut = getDensityLut();
        for (let p = 0, q = 0; p < nPix; p++, q += 4) {
          const s = scores[p];
          if (s < MIN_SCORE) {
            data[q + 3] = 0;
            continue;
          }
          const t = Math.pow(Math.min(1, s * invRef), 0.9);
          const lutIdx = Math.min(255, Math.max(1, Math.round(t * 255))) * 4;
          data[q] = lut[lutIdx];
          data[q + 1] = lut[lutIdx + 1];
          data[q + 2] = lut[lutIdx + 2];
          data[q + 3] = lut[lutIdx + 3];
        }

        this._offCtx.putImageData(this._imgData, 0, 0);
        this._ctx.clearRect(0, 0, width, height);
        this._ctx.imageSmoothingEnabled = true;
        this._ctx.drawImage(this._offCanvas, 0, 0, gw, gh, 0, 0, gw * CELL_PX, gh * CELL_PX);
        this._hasData = true;
        if (this._onStats) this._onStats(visibleCount, Math.max(1, Math.round(max3x3Raw)));
      },
    });
    return new DensityLayer(onStats);
  }

  function updateMapLegend(visibleCount, peakCount) {
    const maxEl = $("#map-legend-max");
    if (!maxEl) return;
    maxEl.textContent = !visibleCount || peakCount <= 1 ? "nejvyšší" : `${peakCount.toLocaleString("cs-CZ")}+`;
  }

  function handleHeatMapHover(e) {
    const canvas = $("#map-canvas");
    if (!canvas) return;
    if (mapUi.layer !== "heat" || !mapUi.heat || !e || !e.containerPoint) {
      canvas.classList.remove("map-heat-pointer");
      return;
    }
    canvas.classList.toggle("map-heat-pointer", mapUi.heat.hasDensityAt(e.containerPoint.x, e.containerPoint.y));
  }

  function handleHeatMapClick(e) {
    if (mapUi.layer !== "heat" || !mapUi.points.length || !e || !e.containerPoint) return;
    if (e.originalEvent && e.originalEvent.target && e.originalEvent.target.closest(".leaflet-popup, .leaflet-control")) return;
    const map = mapUi.map;
    const clickPt = e.containerPoint;
    const zoom = map.getZoom();
    const worldPx = 256 * Math.pow(2, zoom);
    const origin = map.getPixelBounds().min;
    const sz = map.getSize();
    const rPx = 24;
    const r2 = rPx * rPx;
    const minWrap = Math.floor((origin.x - rPx) / worldPx);
    const maxWrap = Math.floor((origin.x + sz.x + rPx) / worldPx);
    const pts = mapUi.points;
    const lats = mapUi.lats;
    const lons = mapUi.lons;
    const normX = mapUi.normX;
    const normY = mapUi.normY;
    const indices = [];
    let sumLat = 0, sumLon = 0;
    let minLat = 90, maxLat = -90, minLon = 180, maxLon = -180;

    for (let i = 0; i < pts.length; i++) {
      const cy = normY[i] * worldPx - origin.y;
      const dy = cy - clickPt.y;
      if (dy < -rPx || dy > rPx) continue;
      const baseX = normX[i] * worldPx - origin.x;
      for (let w = minWrap; w <= maxWrap; w++) {
        const cx = baseX + w * worldPx;
        const dx = cx - clickPt.x;
        if (dx * dx + dy * dy <= r2) {
          const lat = lats[i];
          const lon = lons[i] + w * 360;
          indices.push(i);
          sumLat += lat;
          sumLon += lon;
          if (lat < minLat) minLat = lat;
          if (lat > maxLat) maxLat = lat;
          if (lon < minLon) minLon = lon;
          if (lon > maxLon) maxLon = lon;
          break;
        }
      }
    }

    if (indices.length === 0) {
      if (mapUi.clusterPoints) clearClusterSelection();
      return;
    }
    if (indices.length === 1) {
      const idx = indices[0];
      openPinPopup(pts[idx], [lats[idx], lons[idx]]);
      return;
    }
    handleClusterClick({
      count: indices.length,
      firstIdx: indices[0],
      indices,
      sumLat,
      sumLon,
      minLat,
      maxLat,
      minLon,
      maxLon,
    });
  }

  function syncHeatLayer() {
    if (!mapUi.map) return;
    const wantHeat = mapUi.layer !== "dots";
    const legend = $("#map-legend");
    if (!wantHeat || !mapUi.points.length) {
      if (mapUi.heat && mapUi.map.hasLayer(mapUi.heat)) mapUi.map.removeLayer(mapUi.heat);
      if (legend) legend.classList.add("hidden");
      return;
    }
    const sz = mapUi.map.getSize();
    if (!sz || sz.x <= 0 || sz.y <= 0) {
      if (mapUi.heat && mapUi.map.hasLayer(mapUi.heat)) mapUi.map.removeLayer(mapUi.heat);
      return;
    }
    if (legend) legend.classList.remove("hidden");
    if (!mapUi.heat) {
      mapUi.heat = createDensityLayer(updateMapLegend);
    }
    if (mapUi.heatDirty) {
      mapUi.heat.setData(mapUi.normX, mapUi.normY, mapUi.points.length);
      mapUi.heatDirty = false;
    }
    if (!mapUi.map.hasLayer(mapUi.heat)) {
      try { mapUi.heat.addTo(mapUi.map); } catch (_) {}
    } else {
      mapUi.heat._reset();
    }
  }

  function applyMapLayer() {
    if (!mapUi.map) return;
    const wantDots = mapUi.layer !== "heat";
    const canvas = $("#map-canvas");
    if (canvas) {
      canvas.classList.toggle("map-layer-both", mapUi.layer === "both");
      if (mapUi.layer !== "heat") canvas.classList.remove("map-heat-pointer");
    }
    if (wantDots) {
      if (mapUi.markersLayer && !mapUi.map.hasLayer(mapUi.markersLayer)) mapUi.markersLayer.addTo(mapUi.map);
    } else if (mapUi.markersLayer && mapUi.map.hasLayer(mapUi.markersLayer)) {
      mapUi.markersLayer.clearLayers();
      mapUi.map.removeLayer(mapUi.markersLayer);
    }
    $$("#map-layer-seg .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.layer === mapUi.layer));
    renderMapViewport();
    syncHeatLayer();
    renderMapRoute();
  }

  function fitMapToPoints() {
    const n = mapUi.points.length;
    if (!n || !mapUi.lats) return;
    let minLat = 90, maxLat = -90, minLon = 180, maxLon = -180;
    const lats = mapUi.lats;
    const lons = mapUi.lons;
    for (let i = 0; i < n; i++) {
      const la = lats[i], lo = lons[i];
      if (la < minLat) minLat = la;
      if (la > maxLat) maxLat = la;
      if (lo < minLon) minLon = lo;
      if (lo > maxLon) maxLon = lo;
    }
    mapUi.map.fitBounds([[minLat, minLon], [maxLat, maxLon]], { padding: [50, 50], maxZoom: 13 });
  }

  function hasGalleryFilters() {
    const q = state.search;
    return Boolean(
      q.q || q.media_type !== "all" || q.date_from || q.date_to || q.time_from || q.time_to || q.location ||
        q.cameras.length || q.folder || q.objects.length || q.person_ids.length || q.custom_object_ids.length || q.source_ids.length ||
        q.similar || q.exclude_origins.length || q.sound || q.shot_type || q.event_id || q.collection_id || q.usable_only || q.best_of_series ||
        Object.values(q.vf).some(Boolean)
    );
  }

  async function loadMapPoints(force = false) {
    const params = filterParams();
    const key = params.toString();
    if (!force && key === mapUi.key) {
      applyMapLayer();
      return;
    }
    const seq = ++mapUi.loadSeq;
    $("#map-count").textContent = "Načítám…";
    let data;
    try {
      data = await apiJson(`/api/map/points?${key}`);
    } catch (e) {
      if (seq === mapUi.loadSeq) showToast(`Mapa: ${e.message}`, "err");
      return;
    }
    if (seq !== mapUi.loadSeq) return;
    mapUi.key = key;
    mapUi.total = data.total;
    mapUi.withoutGps = data.without_gps;
    mapUi.approx = data.approx || 0;
    mapUi.clusterPoints = null;
    $("#map-cluster-clear")?.classList.add("hidden");
    mapUi.allPoints = data.points || [];
    fillMapYears();
    applyMapYear(false);
    if (!hasGalleryFilters()) setNavCount("#nav-map-count", mapBasePoints().length);
    const empty = !mapUi.points.length;
    $("#map-empty").classList.toggle("hidden", !empty);
    $("#map-empty-text").textContent = mapUi.allPoints.length && !mapBasePoints().length
      ? "Polohu mají jen screenshoty a přijaté soubory. Zapnete je tlačítkem „I přijaté a screenshoty“."
      : hasGalleryFilters()
      ? "Žádná fotka odpovídající filtrům z galerie nemá uloženou polohu."
      : "Fotky z mobilu mají polohu v EXIF obvykle uloženou — po indexaci se tu objeví.";
    if (mapUi.pendingFocus) {
      focusOnMap(mapUi.pendingFocus);
    } else if (!empty) {
      fitMapToPoints();
    }
    applyMapLayer();
  }

  function updateMapPanelFromVisible(visible, nApprox) {
    mapUi.visible = visible;
    mapUi.shown = 0;
    $("#map-grid").innerHTML = "";
    const n = visible.length;
    $("#map-count").textContent = countFiles(n);
    const notes = [];
    if (hasGalleryFilters()) notes.push("Platí filtry z galerie.");
    if (mapUi.year) notes.push(mapUi.year === "?" ? "Jen soubory bez data." : `Jen rok ${mapUi.year}.`);
    if (nApprox) notes.push(`${countFiles(nApprox)} má polohu jen odhadnutou (duté tečky).`);
    const hiddenForeign = mapUi.allPoints.length - mapBasePoints().length;
    if (hiddenForeign) notes.push(`Screenshoty a přijaté soubory s polohou (${hiddenForeign.toLocaleString("cs-CZ")}) jsou skryté.`);
    if (mapUi.withoutGps) notes.push(`${countFiles(mapUi.withoutGps)} nemá polohu, na mapě nejsou.`);
    $("#map-filters-note").textContent = notes.join(" ");
    $("#map-to-gallery").disabled = n === 0;
    renderMapGrid();
  }

  function renderMapGrid() {
    const grid = $("#map-grid");
    const end = Math.min(mapUi.visible.length, mapUi.shown + MAP_PAGE);
    const frag = document.createDocumentFragment();
    for (let i = mapUi.shown; i < end; i++) {
      const p = mapUi.visible[i];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "map-thumb";
      btn.title = p[4] || "";
      btn.setAttribute("aria-label", `${p[3] === "v" ? "Video" : "Fotka"}${p[4] ? ` z ${p[4]}` : ""}`);
      btn.innerHTML = `${p[5] ? `<img src="${thumbUrl(p[5])}" alt="" loading="lazy" />` : ""}${p[3] === "v" ? '<span class="map-thumb-badge">video</span>' : ""}`;
      btn.addEventListener("click", () => {
        clearMapHover();
        openLightboxByMediaId(p[0]);
      });
      btn.addEventListener("mouseenter", () => {
        clearMapHover();
        if (!mapUi.map) return;
        try {
          mapUi.hover = L.circleMarker([p[1], p[2]], { radius: 11, color: "#fff", weight: 2, fillColor: "#f5a51c", fillOpacity: 0.9 }).addTo(mapUi.map);
        } catch (_) {}
      });
      btn.addEventListener("mouseleave", clearMapHover);
      frag.appendChild(btn);
    }
    grid.appendChild(frag);
    mapUi.shown = end;
    $("#map-more").classList.toggle("hidden", mapUi.shown >= mapUi.visible.length);
  }

  function focusOnMap(f) {
    mapUi.pendingFocus = null;
    if (mapUi.focus) mapUi.map.removeLayer(mapUi.focus);
    mapUi.map.setView([f.lat, f.lon], 16);
    mapUi.focus = L.circleMarker([f.lat, f.lon], { radius: 14, color: "#fff", weight: 3, fillOpacity: 0 }).addTo(mapUi.map);
  }

  async function openMapView() {
    try {
      await ensureLeaflet();
    } catch (e) {
      showToast("Knihovnu mapy se nepodařilo načíst.", "err");
      return;
    }
    if (!mapUi.map) initMap();
    loadMapPlaces();
    // Kontejner byl skrytý — Leaflet musí přepočítat velikost ještě před heatLayer / fitBounds
    mapUi.map.invalidateSize(false);
    setTimeout(() => {
      if (!mapUi.map) return;
      mapUi.map.invalidateSize(false);
      if (mapUi.layer !== "dots") syncHeatLayer();
    }, 50);
    await loadMapPoints();
    if (mapUi.pendingFocus) focusOnMap(mapUi.pendingFocus);
  }

  function showOnMap(lat, lon) {
    mapUi.pendingFocus = { lat: Number(lat), lon: Number(lon) };
    closeLightbox();
    switchTab("map");
  }

  function mapAreaToGallery() {
    // Vybraný shluk → jen jeho místo; jinak celý výřez mapy
    const sel = mapUi.clusterPoints;
    const b = sel && sel.length ? L.latLngBounds(sel.map((p) => [p[1], p[2]])).pad(0.05) : mapUi.map.getBounds();
    const m = sel && sel.length ? 0.00002 : 0;
    const r = (v) => Math.round(v * 1e5) / 1e5;
    state.search.bbox = [r(b.getSouth() - m), r(b.getWest() - m), r(b.getNorth() + m), r(b.getEast() + m)];
    if (mapUi.year && mapUi.year !== "?" && !state.search.date_from && !state.search.date_to) {
      state.search.date_from = `${mapUi.year}-01-01`;
      state.search.date_to = `${mapUi.year}-12-31`;
      if ($("#filter-date-from")) $("#filter-date-from").value = state.search.date_from;
      if ($("#filter-date-to")) $("#filter-date-to").value = state.search.date_to;
    }
    // Galerie má ukázat přesně to, co bylo na mapě (jen pro tuto chvíli, do nastavení se neukládá)
    if (mapBasePoints().length < mapUi.allPoints.length) {
      const foreign = ((state.facets && state.facets.origins) || []).map((o) => o.id).filter((id) => id !== "camera");
      state.search.exclude_origins = [...new Set([...state.search.exclude_origins, ...foreign])];
      renderSidebarOrigins();
    }
    switchTab("gallery");
    runSearch(true);
  }

  // --- AI popisy a přepisy řeči (úloha na pozadí) ---
  const aiUi = { timer: null, st: null };

  // Shrnutí posledního doběhnutého běhu úlohy na pozadí (přeskočené soubory bez originálu, chyby)
  function bgLastRunNote(st) {
    const r = st && st.result;
    if (!r || st.running) return null;
    const skipped = Number(r.skipped || 0);
    const failed = Number(r.failed || 0);
    if (!skipped && !failed) return null;
    const pending = Number((st.totals && st.totals.pending) || 0);
    const fmt = (n) => n.toLocaleString("cs-CZ");
    const parts = [];
    if (skipped) parts.push(`${fmt(skipped)} přeskočeno — originál není na disku (podrobnosti v panelu „originály nejsou na disku“)`);
    if (failed) parts.push(`${fmt(failed)} s chybou${r.last_error ? ` (${r.last_error})` : ""}`);
    return {
      blocked: pending > 0 && skipped + failed >= pending,
      pending,
      text: `Poslední běh: ${parts.join(" · ")}`,
    };
  }

  function renderAiStatus(st) {
    const prevEnabled = aiUi.st && aiUi.st.enabled;
    aiUi.st = st;
    const panel = $("#ai-panel");
    const enabled = (st && st.enabled) || prevEnabled || { captions: true, transcripts: true };
    if (!st || (!enabled.captions && !enabled.transcripts)) {
      panel.classList.add("hidden");
      return;
    }
    if (!st.enabled) st.enabled = enabled;
    panel.classList.remove("hidden");
    const t = st.totals || {};
    const parts = [];
    if (enabled.captions) parts.push(`popsáno ${t.captioned || 0} z ${t.media || 0}`);
    if (enabled.transcripts && t.videos) parts.push(`přepsáno ${t.transcribed || 0} z ${t.videos} videí (${t.with_speech || 0} s řečí)`);
    $("#ai-line").textContent = parts.join(" · ") || "–";
    const running = !!st.running;
    const done = !t.pending;
    const aiNote = bgLastRunNote(st);
    let title = "Popisy fotek a přepis řeči";
    let cls = "";
    if (running) {
      title = st.stage_label || "Popisuji…";
      cls = "ok";
    } else if (st.stage === "error" && st.error) {
      title = "AI popisy se zastavily";
      cls = "warn";
    } else if (done) {
      title = "Popisy a přepisy jsou hotové";
      cls = "ok";
    } else if (aiNote && aiNote.blocked) {
      title = `${aiNote.pending} souborů nejde zpracovat`;
      cls = "warn";
    } else if (st.paused_by_user) {
      title = `Pozastaveno — čeká ${t.pending} souborů`;
    } else {
      title = `Čeká ${t.pending} souborů — navážou po indexaci`;
    }
    panel.classList.toggle("ok", cls === "ok");
    panel.classList.toggle("warn", cls === "warn");
    $("#ai-title").textContent = title;
    const btn = $("#ai-toggle");
    btn.classList.toggle("hidden", done && !running);
    btn.textContent = running ? "Pozastavit" : "Spustit";
    $("#ai-track").classList.toggle("hidden", !running);
    const aiFrac = aiProgressFraction(st);
    if (running && aiFrac !== null) $("#ai-fill").style.width = `${Math.min(100, aiFrac * 100).toFixed(1)}%`;
    let curText = "";
    if (st.stage === "error" && st.error) {
      curText = st.error;
    } else if (running) {
      const info = [];
      if (st.current) info.push(st.current);
      if (aiFrac !== null) info.push(`${Math.min(99, Math.floor(aiFrac * 100))} %`);
      if (st.eta_sec != null) info.push(`zbývá ≈ ${fmtDuration(st.eta_sec)}`);
      else if (st.total > 0) info.push("zbývá: počítám…");
      curText = info.join(" · ");
    } else if (aiNote) {
      curText = aiNote.text;
    }
    $("#ai-current").textContent = curText;
    renderIndexStatus(lastIndexStatus || { running: false, stage: "idle" });
  }

  async function pollAiStatus() {
    clearTimeout(aiUi.timer);
    const modalOpen = !$("#index-modal").classList.contains("hidden");
    try {
      renderAiStatus(await apiJson("/api/ai-text/status"));
    } catch (_) {
      $("#ai-panel").classList.add("hidden");
    }
    const aiRunning = Boolean(aiUi.st && aiUi.st.running);
    if (modalOpen) {
      aiUi.timer = setTimeout(pollAiStatus, aiRunning ? 2000 : 5000);
    } else if (aiRunning) {
      aiUi.timer = setTimeout(pollAiStatus, 3000);
    }
  }

  async function toggleAiJob(btn) {
    const running = aiUi.st && aiUi.st.running;
    btn.disabled = true;
    try {
      renderAiStatus(await apiJson(`/api/ai-text/${running ? "stop" : "start"}`, { method: "POST" }));
    } catch (e) {
      showToast(e.message, "err");
    } finally {
      btn.disabled = false;
      setTimeout(pollAiStatus, 800);
    }
  }

  // --- Analýza záběrů a zvuků na pozadí (ostrost, stabilita, pohyb, CLAP zvuky) ---
  const analysisUi = { timer: null, st: null };

  function renderAnalysisStatus(st) {
    const prevEnabled = analysisUi.st && analysisUi.st.enabled;
    analysisUi.st = st;
    const panel = $("#analysis-panel");
    if (!panel) return;
    const enabled = (st && st.enabled) || prevEnabled || { analysis: true, audio: true };
    if (!st || !enabled.analysis) {
      panel.classList.add("hidden");
      renderIndexStatus(lastIndexStatus || { running: false, stage: "idle" });
      return;
    }
    if (!st.enabled) st.enabled = enabled;
    panel.classList.remove("hidden");
    const t = st.totals || {};
    const parts = [`analyzováno ${(t.analyzed || 0).toLocaleString("cs-CZ")} z ${(t.media || 0).toLocaleString("cs-CZ")}`];
    if (enabled.audio && t.with_audio) parts.push(`zvuků: ${t.with_audio.toLocaleString("cs-CZ")}`);
    $("#analysis-line").textContent = parts.join(" · ");
    const running = !!st.running;
    const done = !t.pending;
    const anNote = bgLastRunNote(st);
    let title = "Analýza záběrů a zvuků";
    let cls = "";
    if (running) {
      title = st.stage_label || "Hodnotím záběry…";
      cls = "ok";
    } else if (st.stage === "error" && st.error) {
      title = "Analýza záběrů se zastavila";
      cls = "warn";
    } else if (done) {
      title = "Analýza záběrů je hotová";
      cls = "ok";
    } else if (anNote && anNote.blocked) {
      title = `${anNote.pending} souborů nejde zpracovat`;
      cls = "warn";
    } else if (st.paused_by_user) {
      title = `Pozastaveno — čeká ${t.pending} souborů`;
    } else {
      title = `Čeká ${t.pending} souborů — naváže na pozadí`;
    }
    panel.classList.toggle("ok", cls === "ok");
    panel.classList.toggle("warn", cls === "warn");
    $("#analysis-title").textContent = title;
    const btn = $("#analysis-toggle");
    btn.classList.toggle("hidden", done && !running);
    btn.textContent = running ? "Pozastavit" : "Spustit";
    $("#analysis-track").classList.toggle("hidden", !running);
    const frac = aiProgressFraction(st);
    if (running && frac !== null) $("#analysis-fill").style.width = `${Math.min(100, frac * 100).toFixed(1)}%`;
    let curText = "";
    if (st.stage === "error" && st.error) {
      curText = st.error;
    } else if (running) {
      const info = [];
      if (st.current) info.push(st.current);
      if (frac !== null) info.push(`${Math.min(99, Math.floor(frac * 100))} %`);
      if (st.eta_sec != null) info.push(`zbývá ≈ ${fmtDuration(st.eta_sec)}`);
      else if (st.total > 0) info.push("zbývá: počítám…");
      curText = info.join(" · ");
    } else if (anNote) {
      curText = anNote.text;
    }
    $("#analysis-current").textContent = curText;
    renderIndexStatus(lastIndexStatus || { running: false, stage: "idle" });
  }

  async function pollAnalysisStatus() {
    clearTimeout(analysisUi.timer);
    const modalOpen = !$("#index-modal").classList.contains("hidden");
    try {
      renderAnalysisStatus(await apiJson("/api/analysis/status"));
    } catch (_) {
      const p = $("#analysis-panel");
      if (p) p.classList.add("hidden");
    }
    const running = Boolean(analysisUi.st && analysisUi.st.running);
    if (modalOpen) {
      analysisUi.timer = setTimeout(pollAnalysisStatus, running ? 2000 : 5000);
    } else if (running) {
      analysisUi.timer = setTimeout(pollAnalysisStatus, 3000);
    }
  }

  async function toggleAnalysisJob(btn) {
    const running = analysisUi.st && analysisUi.st.running;
    btn.disabled = true;
    try {
      renderAnalysisStatus(await apiJson(`/api/analysis/${running ? "stop" : "start"}`, { method: "POST" }));
    } catch (e) {
      showToast(e.message, "err");
    } finally {
      btn.disabled = false;
      setTimeout(pollAnalysisStatus, 800);
    }
  }

  // Lehké periodické hlídání úloh na pozadí (zachycuje i úlohy spuštěné 25 s po startu serveru nebo z jiného okna)
  let bgWatchTimer = null;
  async function pollBgJobsWatch() {
    clearTimeout(bgWatchTimer);
    const indexingNow = Boolean(lastIndexStatus && lastIndexStatus.running);
    if (document.visibilityState === "visible" && !indexingNow) {
      try {
        const [idxSt, custSt, aiSt, anSt] = await Promise.all([
          apiJson("/api/index/status").catch(() => null),
          apiJson("/api/custom-objects/status").catch(() => null),
          apiJson("/api/ai-text/status").catch(() => null),
          apiJson("/api/analysis/status").catch(() => null),
        ]);
        if (custSt) lastCustomJobStatus = custSt;
        if (idxSt) {
          lastIndexStatus = idxSt;
          if (idxSt.running && !indexUi.timer) pollIndexStatus();
        }
        if (aiSt) renderAiStatus(aiSt);
        if (anSt) renderAnalysisStatus(anSt);
        renderIndexStatus(lastIndexStatus || { running: false, stage: "idle" });
      } catch (_) {}
    } else if (indexingNow && !indexUi.timer) {
      pollIndexStatus();
    }
    const otherRunning = Boolean(
      (lastCustomJobStatus && lastCustomJobStatus.running)
      || (aiUi.st && aiUi.st.running)
      || (analysisUi.st && analysisUi.st.running)
    );
    bgWatchTimer = setTimeout(pollBgJobsWatch, otherRunning ? 3000 : 10000);
  }

  async function startIndexing(btn) {
    const ids = [...document.querySelectorAll("#index-src-list input:checked")].map((x) => Number(x.value));
    if (!ids.length) {
      const anyOnline = sourcesList().some((x) => x.connected);
      showToast(anyOnline ? "Zaškrtněte, co se má indexovat." : "Žádná složka ani disk není připojený — přidejte nebo připojte nějaký.", "err");
      if (!anyOnline) {
        $("#index-modal").classList.add("hidden");
        openSettingsModal();
      }
      return;
    }
    await withBusy(btn, async () => {
      try {
        indexUi.procStart = null;
        const st = await apiJson("/api/index/start", {
          method: "POST",
          body: JSON.stringify({
            with_post: $("#index-opt-post").checked,
            reindex_errors: $("#index-opt-retry").checked,
            source_ids: ids,
          }),
        });
        renderIndexStatus(st);
        indexUi.wasRunning = true;
        clearTimeout(indexUi.timer);
        indexUi.timer = setTimeout(pollIndexStatus, 600);
      } catch (e) {
        showToast(e.message, "err");
      }
    });
  }

  function updateGalleryOnboarding() {
    const st = state.status;
    const notIndexed = Boolean(st && !st.stats.total_files);
    $("#gallery-not-indexed").classList.toggle("hidden", !notIndexed);
    if (notIndexed) $("#gallery-empty").classList.add("hidden");
  }

  // --- Inicializace a události ---

  // ============================================================
  // --- Střih: záběry, podobné záběry, projekty a export ---
  // ============================================================

  const lbClip = { detail: null, isVideo: false, in: null, out: null, preset: null };
  const edit = {
    projects: [],
    activeId: Number(localStorage.getItem("findex.editProject")) || null,
    project: null,
    playAll: false,
    playIdx: -1,
    stillTimer: null,
    cutDir: "",
    cutTimer: null,
    pendingKeys: new Set(),
    recentlyAdded: new Map(),
    ensurePromise: null,
  };
  const editLive = {
    t: 0,
    playing: false,
    loopSelected: false,
    previewRes: [360, 480, 720].includes(Number(localStorage.getItem("findex.editPreviewRes")))
      ? Number(localStorage.getItem("findex.editPreviewRes"))
      : 480,
    rafId: null,
    lastPerf: 0,
    redrawQueued: false,
    bufA: null,
    bufB: null,
    imgCache: new Map(),
    videoPool: new Map(),
    musicAudio: null,
    voAudios: new Map(),
    subtitles: [],
    subSig: "",
    scrubbing: false,
  };

  /** 65.25 → „1:05.2“ (pro přesné body střihu); celé hodiny „1:02:03.0“. */
  function fmtTc(sec, withTenths = false) {
    sec = Math.max(0, Number(sec) || 0);
    if (withTenths) sec = Math.round(sec * 10) / 10 + 1e-6; // 0,999 → 0:01.0 (ne 0:00.9)
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = Math.floor(sec % 60);
    const tenths = Math.floor((sec * 10) % 10);
    const core = h > 0 ? `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}` : `${m}:${String(s).padStart(2, "0")}`;
    return withTenths ? `${core}.${tenths}` : core;
  }

  /** „1:05.2“, „65,2“, „1:02:03“ → sekundy (null, když to nejde přečíst). */
  function parseTc(text) {
    const t = String(text || "").trim().replace(",", ".");
    if (!t) return null;
    const parts = t.split(":");
    if (parts.length > 3 || parts.some((p) => p === "" || isNaN(Number(p)))) return null;
    return parts.reduce((acc, p) => acc * 60 + Number(p), 0);
  }

  function fmtLen(sec) {
    sec = Math.max(0, Number(sec) || 0);
    return sec < 60 ? `${sec.toFixed(1).replace(".", ",")} s` : fmtTc(sec);
  }

  function sourceConnected(sourceId) {
    const src = sourcesList().find((x) => x.id === (sourceId || 1));
    return src ? Boolean(src.connected) : Boolean(state.status && state.status.archive && state.status.archive.connected);
  }

  /** Položka výsledků → záběr pro střih (u videa jen nalezený úsek s okraji, u fotky celá fotka). */
  function clipFromItem(item) {
    if (item.media_type !== "video") return { media_id: item.id };
    const dur = Number(item.duration_sec) || null;
    if (item.shot) {
      if (item.shot.whole) return { media_id: item.id, in_sec: 0, out_sec: dur };
      return { media_id: item.id, in_sec: item.shot.in_sec, out_sec: item.shot.out_sec };
    }
    const seg = item.matched_segment;
    if (seg) {
      const tIn = Math.max(0, seg.start_sec - 1);
      let tOut = seg.end_sec + 1.5;
      if (dur) tOut = Math.min(dur, tOut);
      return { media_id: item.id, in_sec: tIn, out_sec: Math.max(tOut, tIn + 0.5) };
    }
    return { media_id: item.id, in_sec: 0, out_sec: dur };
  }

  /** Zda karta v Galerii představuje konkrétní časový výřez videa (ne celou fotku ani celé video). */
  function isSpecificShotItem(item) {
    return Boolean(item && item.media_type === "video" && ((item.shot && !item.shot.whole) || item.matched_segment));
  }

  /** Payload pro přidání karty z Galerie do střihu (celé video/fotka bez in/out, konkrétní záběr s in/out). */
  function editClipPayloadFromItem(item) {
    if (!isSpecificShotItem(item)) return { media_id: item.id };
    const c = clipFromItem(item);
    return { media_id: item.id, in_sec: c.in_sec, out_sec: c.out_sec };
  }

  /** Index médií a jejich časových úseků v aktuálním projektu střihu (včetně split-screen panelů). */
  function buildEditClipIndex(project) {
    const map = new Map();
    if (!project || !Array.isArray(project.items)) return map;
    const pushRef = (mid, inSec, outSec) => {
      const id = Number(mid);
      if (!id) return;
      let arr = map.get(id);
      if (!arr) {
        arr = [];
        map.set(id, arr);
      }
      arr.push({
        in_sec: Number(inSec || 0),
        out_sec: outSec != null ? Number(outSec) : null,
      });
    };
    for (const it of project.items) {
      pushRef(it.media_id, it.in_sec, it.out_sec);
      const panels = it.effects && Array.isArray(it.effects.panels) ? it.effects.panels : [];
      for (const pan of panels) {
        if (pan && pan.media_id != null) pushRef(pan.media_id, pan.in_sec, pan.out_sec);
      }
    }
    return map;
  }

  /** Kolikrát už daný záběr / fotka / video existuje v aktivním projektu střihu. */
  function editMatchCountForClip(clip, mediaType, idx = null) {
    const map = idx || buildEditClipIndex(edit.project);
    const list = map.get(Number(clip && clip.media_id));
    if (!list || !list.length) return 0;
    const isWhole = mediaType !== "video" || (clip.in_sec == null && clip.out_sec == null);
    if (isWhole) return list.length;
    const tol = 0.35;
    const tIn = Number(clip.in_sec || 0);
    const tOut = clip.out_sec != null ? Number(clip.out_sec) : null;
    let count = 0;
    for (const ref of list) {
      if (tOut == null || ref.out_sec == null) {
        if (Math.abs(ref.in_sec - tIn) <= tol) count++;
      } else if (Math.abs(ref.in_sec - tIn) <= tol && Math.abs(ref.out_sec - tOut) <= tol) {
        count++;
      }
    }
    return count;
  }

  function clipPendingKey(clip, mediaType) {
    const mid = Number(clip && clip.media_id);
    if (mediaType !== "video" || (clip.in_sec == null && clip.out_sec == null)) return `m:${mid}`;
    const a = Math.round(Number(clip.in_sec || 0) * 10);
    const b = clip.out_sec != null ? Math.round(Number(clip.out_sec) * 10) : -1;
    return `r:${mid}:${a}:${b}`;
  }

  function syncEditCard(card, item, idx = null) {
    if (!card || !item) return;
    const clip = editClipPayloadFromItem(item);
    const count = editMatchCountForClip(clip, item.media_type, idx);
    const inEdit = count > 0;
    card.classList.toggle("in-edit", inEdit);
    const btn = card.querySelector(".card-add");
    if (!btn) return;
    const projName = edit.project ? edit.project.name : "";
    const isShot = isSpecificShotItem(item);
    let title;
    if (inEdit) {
      const cnt = count > 1 ? ` (${count}×)` : "";
      title = isShot
        ? `Tento záběr už je ve střihu${projName ? ` „${projName}“` : ""}${cnt} — duplikovat lze na záložce Střih`
        : `Ve střihu${projName ? ` „${projName}“` : ""}${cnt} — duplikovat lze na záložce Střih`;
    } else {
      title = `Přidat do střihu${isShot ? " (jen tenhle záběr)" : ""}${projName ? ` „${projName}“` : ""}`;
    }
    btn.title = title;
    btn.setAttribute("aria-label", title);
    btn.setAttribute("aria-pressed", inEdit ? "true" : "false");
    const badge = count > 1 ? `<span class="card-add-count" aria-hidden="true">${count}</span>` : "";
    btn.innerHTML = `${icon(inEdit ? "check" : "plus")}${badge}`;
  }

  function syncLightboxEditState(idx = null) {
    const map = idx || buildEditClipIndex(edit.project);
    const projName = edit.project ? edit.project.name : "";
    const btn = $("#lb-add-clip-btn");
    const d = lbClip.detail;
    if (btn && d) {
      let count = 0;
      let label = "Do střihu";
      let title = d.media_type === "video" ? "Přidat záběr do střihu (P)" : "Přidat fotku do střihu (P)";
      if (d.media_type !== "video") {
        count = editMatchCountForClip({ media_id: d.id }, "photo", map);
        if (count > 0) {
          label = count > 1 ? `Ve střihu (${count}×)` : "Ve střihu";
          title = `Ve střihu${projName ? ` „${projName}“` : ""}${count > 1 ? ` (${count}×)` : ""} — duplikovat lze na záložce Střih`;
        }
      } else if (lbClip.in != null || lbClip.out != null) {
        const dur = Number(d.duration_sec) || null;
        let tIn = lbClip.in != null ? lbClip.in : Math.max(0, lbClip.out - 5);
        let tOut = lbClip.out != null ? lbClip.out : tIn + 5;
        if (dur) tOut = Math.min(dur, tOut);
        if (tOut <= tIn) tOut = tIn + 1;
        count = editMatchCountForClip({ media_id: d.id, in_sec: tIn, out_sec: tOut }, "video", map);
        if (count > 0) {
          label = count > 1 ? `Ve střihu (${count}×)` : "Ve střihu";
          title = `Tento úsek už je ve střihu${projName ? ` „${projName}“` : ""} — duplikovat lze na záložce Střih`;
        }
      } else {
        const anyCount = editMatchCountForClip({ media_id: d.id }, "video", map);
        if (anyCount > 0) {
          title = `Přidat jiný úsek do střihu (video už je ve střihu ${anyCount}×, klávesa P)`;
        }
      }
      const inEdit = count > 0;
      btn.classList.toggle("in-edit", inEdit);
      btn.title = title;
      btn.setAttribute("aria-pressed", inEdit ? "true" : "false");
      btn.innerHTML = `${icon(inEdit ? "check" : "plus")}<span>${escHtml(label)}</span>`;
    }
    const hlList = $("#lb-highlights");
    if (hlList) {
      for (const hb of hlList.querySelectorAll("button[data-hl-mid]")) {
        const mid = Number(hb.dataset.hlMid);
        const hIn = Number(hb.dataset.hlIn);
        const hOut = Number(hb.dataset.hlOut);
        const inEdit = editMatchCountForClip({ media_id: mid, in_sec: hIn, out_sec: hOut }, "video", map) > 0;
        hb.classList.toggle("in-edit", inEdit);
        hb.innerHTML = icon(inEdit ? "check" : "plus");
        hb.title = inEdit
          ? `Tento moment už je ve střihu${projName ? ` „${projName}“` : ""} — duplikovat lze na záložce Střih`
          : "Přidat tento moment do střihu";
      }
    }
  }

  function syncEditCards() {
    const idx = buildEditClipIndex(edit.project);
    const grid = $("#media-grid");
    if (grid) {
      for (const card of grid.children) {
        const i = Number(card.dataset.idx);
        const item = Number.isInteger(i) ? state.search.items[i] : null;
        if (item) syncEditCard(card, item, idx);
      }
    }
    syncLightboxEditState(idx);
  }

  // --- Náhled záběru po najetí myší (přehrává jen nalezený úsek dokola) ---

  function attachHoverPreview(card, item) {
    let timer = null;
    let vid = null;
    const clip = clipFromItem(item);
    const stop = () => {
      clearTimeout(timer);
      if (vid) {
        vid.pause();
        vid.removeAttribute("src");
        vid.load();
        vid.remove();
        vid = null;
      }
      card.classList.remove("previewing");
    };
    card.addEventListener("mouseenter", () => {
      if (!sourceConnected(item.source_id)) return;
      timer = setTimeout(() => {
        const wrap = card.querySelector(".card-thumb-wrap");
        vid = document.createElement("video");
        vid.className = "card-preview";
        vid.muted = true;
        vid.playsInline = true;
        vid.preload = "auto";
        const tIn = clip.in_sec || 0;
        const tOut = clip.out_sec || tIn + 6;
        vid.src = `/api/media/${item.id}/original#t=${tIn.toFixed(2)}`;
        vid.addEventListener("loadedmetadata", () => {
          if (vid) vid.currentTime = tIn;
        }, { once: true });
        vid.addEventListener("timeupdate", () => {
          if (vid && vid.currentTime >= tOut) vid.currentTime = tIn;
        });
        vid.addEventListener("playing", () => card.classList.add("previewing"), { once: true });
        wrap.appendChild(vid);
        vid.play().catch(() => {});
      }, 450);
    });
    card.addEventListener("mouseleave", stop);
  }

  // --- Lightbox: začátek / konec / přidat / podobné ---

  function setupLightboxClip(d) {
    lbClip.detail = d;
    lbClip.isVideo = d.media_type === "video" && Boolean(d.hdd_connected);
    const pre = lbClip.preset && lbClip.preset.media_id === d.id ? lbClip.preset : null;
    lbClip.in = pre ? pre.in_sec : null;
    lbClip.out = pre ? pre.out_sec : null;
    lbClip.preset = null;
    $("#lb-io").classList.toggle("hidden", !lbClip.isVideo);
    $("#lb-similar-btn").title = d.media_type === "video"
      ? "Najít vizuálně podobné záběry k aktuálnímu místu ve videu (S)"
      : "Najít vizuálně podobné fotky a záběry (S)";
    updateLbRange();
  }

  function updateLbRange() {
    const el = $("#lb-io-range");
    if (el) {
      const a = lbClip.in != null ? fmtTc(lbClip.in, true) : "…";
      const b = lbClip.out != null ? fmtTc(lbClip.out, true) : "…";
      el.textContent = lbClip.in == null && lbClip.out == null ? "celé video" : `${a} – ${b}`;
      el.classList.toggle("set", lbClip.in != null || lbClip.out != null);
    }
    syncLightboxEditState();
  }

  function markLbPoint(which) {
    const v = $("#lb-video-player");
    if (!v) return;
    const t = Math.round(v.currentTime * 100) / 100;
    if (which === "in") {
      lbClip.in = t;
      if (lbClip.out != null && lbClip.out <= t) lbClip.out = null;
    } else {
      lbClip.out = t;
      if (lbClip.in != null && lbClip.in >= t) lbClip.in = null;
    }
    updateLbRange();
  }

  function addLbClip(btn) {
    const d = lbClip.detail;
    if (!d) return;
    if (d.media_type !== "video") {
      addToEdit([{ media_id: d.id }], btn, { skipExisting: true, mediaTypes: ["photo"], label: d.filename });
      return;
    }
    const v = $("#lb-video-player");
    const dur = Number(d.duration_sec) || (v && v.duration) || null;
    const cur = v ? v.currentTime : 0;
    let tIn = lbClip.in;
    let tOut = lbClip.out;
    if (tIn == null && tOut == null) {
      tIn = cur;
      tOut = cur + 5;
    } else if (tOut == null) {
      tOut = tIn + 5;
    } else if (tIn == null) {
      tIn = Math.max(0, tOut - 5);
    }
    if (dur) tOut = Math.min(dur, tOut);
    if (tOut <= tIn) tOut = tIn + 1;
    addToEdit([{ media_id: d.id, in_sec: tIn, out_sec: tOut }], btn, { skipExisting: true, mediaTypes: ["video"], label: d.filename });
    lbClip.in = null;
    lbClip.out = null;
    updateLbRange();
  }

  function findSimilarFromLightbox() {
    const d = lbClip.detail;
    if (!d) return;
    const v = $("#lb-video-player");
    const t = d.media_type === "video" ? (v ? v.currentTime : 0) : null;
    state.search.similar = {
      media_id: d.id,
      t,
      label: t != null ? `${d.filename} v ${fmtTc(t)}` : d.filename,
    };
    closeLightbox();
    switchTab("gallery");
    runSearch(true);
  }

  // --- Projekty střihu ---

  function setActiveProject(id) {
    edit.activeId = id;
    if (id) localStorage.setItem("findex.editProject", String(id));
    else localStorage.removeItem("findex.editProject");
  }

  function updateEditBadge() {
    const p = edit.projects.find((x) => x.id === edit.activeId);
    const count = edit.project && edit.project.id === edit.activeId
      ? (edit.project.items || []).length
      : (p ? p.item_count : 0);
    setNavCount("#nav-edit-count", count);
  }

  async function loadEditProjects() {
    const data = await apiJson("/api/projects");
    edit.projects = data.projects;
    if (!edit.projects.some((p) => p.id === edit.activeId)) {
      setActiveProject(edit.projects.length ? edit.projects[0].id : null);
    }
    updateEditBadge();
  }

  async function loadActiveEditProject() {
    await loadEditProjects();
    if (!edit.activeId) {
      edit.project = null;
      syncEditCards();
      return null;
    }
    try {
      const data = await apiJson(`/api/projects/${edit.activeId}`);
      if (data.project && data.project.id === edit.activeId) {
        edit.project = data.project;
      }
    } catch {
      edit.project = null;
    }
    updateEditBadge();
    syncEditCards();
    return edit.project;
  }

  async function ensureEditProject() {
    if (edit.activeId) return edit.activeId;
    if (edit.ensurePromise) return edit.ensurePromise;
    edit.ensurePromise = (async () => {
      if (!edit.projects.length) await loadEditProjects();
      if (edit.activeId) return edit.activeId;
      const res = await apiJson("/api/projects", { method: "POST", body: JSON.stringify({ name: "Můj střih" }) });
      edit.projects = res.projects;
      edit.project = res.project;
      setActiveProject(res.project.id);
      updateEditBadge();
      return res.project.id;
    })();
    try {
      return await edit.ensurePromise;
    } finally {
      edit.ensurePromise = null;
    }
  }

  async function addToEdit(clips, btn, opts = {}) {
    if (!Array.isArray(clips) || !clips.length) return;
    const skipExisting = opts.skipExisting !== false;
    const mediaTypes = Array.isArray(opts.mediaTypes) ? opts.mediaTypes : [];
    const projLoaded = Boolean(edit.project && edit.project.id === edit.activeId);
    const idx = projLoaded ? buildEditClipIndex(edit.project) : null;

    const toSend = [];
    const lockedKeys = [];
    const alreadyKeys = [];
    let inflightCount = 0;

    clips.forEach((c, i) => {
      const mt = mediaTypes[i] || (c.in_sec != null || c.out_sec != null ? "video" : "photo");
      const key = clipPendingKey(c, mt);
      if (skipExisting && edit.pendingKeys.has(key)) {
        inflightCount++;
        return;
      }
      if (skipExisting && idx && editMatchCountForClip(c, mt, idx) > 0) {
        alreadyKeys.push(key);
        return;
      }
      if (skipExisting && lockedKeys.includes(key)) {
        alreadyKeys.push(key);
        return;
      }
      toSend.push(c);
      lockedKeys.push(key);
    });

    if (!toSend.length) {
      if (inflightCount > 0) return;
      const now = Date.now();
      const justAdded = alreadyKeys.length > 0 && alreadyKeys.every((k) => now - (edit.recentlyAdded.get(k) || 0) < 650);
      if (!justAdded) {
        const name = edit.project ? `„${edit.project.name}“` : "střihu";
        const msg = clips.length === 1
          ? `Už je ve střihu ${name} — duplikovat lze na záložce Střih`
          : `Všechny položky už jsou ve střihu ${name} — duplikovat lze na záložce Střih`;
        showToast(msg);
      }
      return;
    }

    for (const k of lockedKeys) edit.pendingKeys.add(k);
    const run = async () => {
      try {
        const pid = await ensureEditProject();
        const res = await apiJson(`/api/projects/${pid}/items`, {
          method: "POST",
          body: JSON.stringify({ items: toSend, skip_existing: skipExisting }),
        });
        const p = res.project;
        if (!edit.project || edit.project.id !== p.id || (p.items || []).length >= (edit.project.items || []).length) {
          edit.project = p;
        }
        const now = Date.now();
        if (edit.recentlyAdded.size > 64) {
          for (const [k, ts] of edit.recentlyAdded) if (now - ts > 5000) edit.recentlyAdded.delete(k);
        }
        for (const k of lockedKeys) edit.recentlyAdded.set(k, now);

        const addedIds = Array.isArray(res.added) ? res.added : [];
        const skippedCount = Number(res.skipped || 0) + alreadyKeys.length;
        if (!addedIds.length) {
          showToast(`Už je ve střihu „${p.name}“ — duplikovat lze na záložce Střih`);
        } else if (addedIds.length === 1) {
          const addedItem = p.items.find((x) => x.id === addedIds[0]) || p.items[p.items.length - 1];
          const what = addedItem && addedItem.media_type === "video"
            ? `záběr ${fmtTc(addedItem.in_sec)} – ${fmtTc(addedItem.out_sec)}`
            : "fotka";
          const extra = skippedCount > 0 ? ` (${skippedCount} už ve střihu)` : "";
          showToast(`Přidáno do „${p.name}“: ${what}${extra} · celkem ${p.items.length} (${fmtLen(p.total_sec)})`);
        } else {
          const extra = skippedCount > 0 ? ` (${skippedCount} už tam bylo)` : "";
          showToast(`Přidáno ${addedIds.length} do „${p.name}“${extra} · celkem ${p.items.length} (${fmtLen(p.total_sec)})`);
        }

        updateEditBadge();
        syncEditCards();
        await loadEditProjects();
        if (state.tab === "edit") renderEdit();
      } catch (e) {
        showToast(e.message, "err");
      }
    };
    try {
      if (btn instanceof HTMLElement) await withBusy(btn, run);
      else await run();
    } finally {
      for (const k of lockedKeys) edit.pendingKeys.delete(k);
    }
  }

  async function loadEdit() {
    try {
      await loadEditProjects();
      edit.project = edit.activeId ? (await apiJson(`/api/projects/${edit.activeId}`)).project : null;
    } catch (e) {
      showToast(e.message, "err");
    }
    renderEdit();
    pollCutStatus();
  }

  /**
   * Živá aktualizace: když projekt mezitím upraví AI agent (MCP server) nebo jiné okno,
   * záložka Střih se sama obnoví. Neruší přehrávání ani rozepsané pole.
   */
  let editWatchTimer = null;
  const projectsSig = (list) => list.map((p) => `${p.id}:${p.updated_at}:${p.item_count}`).join("|");

  async function checkEditChanges() {
    if (state.tab !== "edit" || document.hidden || editLive.playing) return;
    const focus = document.activeElement;
    if (focus && focus.closest && focus.closest("#view-edit") && focus.matches("input, textarea, select")) return;
    let data;
    try {
      data = await apiJson("/api/projects");
    } catch {
      return;
    }
    if (projectsSig(data.projects) === projectsSig(edit.projects)) return;
    const known = new Set(edit.projects.map((p) => p.id));
    const fresh = data.projects.find((p) => !known.has(p.id));
    if (fresh && edit.projects.length) {
      setActiveProject(fresh.id);
      showToast(`Přibyl projekt „${fresh.name}“ — zobrazuji ho.`);
    }
    await loadEdit();
  }

  function startEditWatch() {
    if (!editWatchTimer) editWatchTimer = setInterval(checkEditChanges, 4000);
  }

  const KB_LABELS = {
    zoom_in: "Přiblížení",
    zoom_out: "Oddálení",
    pan_left: "Posun ←",
    pan_right: "Posun →",
  };

  function renderEdit() {
    const sel = $("#edit-project-select");
    sel.innerHTML = edit.projects.length
      ? edit.projects.map((p) => `<option value="${p.id}">${escHtml(p.name)} (${p.item_count})</option>`).join("")
      : '<option value="">Zatím žádný projekt</option>';
    sel.value = edit.activeId ? String(edit.activeId) : "";
    const p = edit.project;
    const items = p ? p.items : [];
    $("#edit-rename").disabled = !p;
    $("#edit-delete").disabled = !p;
    $("#edit-duplicate").disabled = !p;
    $("#edit-summary").textContent = p
      ? `${items.length} ${items.length === 1 ? "záběr" : items.length >= 2 && items.length <= 4 ? "záběry" : "záběrů"} · celková délka ${fmtLen(p.total_sec)}`
      : "Projekt se vytvoří sám, jakmile přidáte první záběr.";
    const hasItems = items.length > 0;
    for (const id of ["#edit-export-xml", "#edit-export-csv", "#edit-export-srt"]) {
      $(id).classList.toggle("disabled", !hasItems);
      $(id).setAttribute("aria-disabled", hasItems ? "false" : "true");
    }
    if (p) {
      $("#edit-export-xml").href = `/api/projects/${p.id}/export.xml`;
      $("#edit-export-csv").href = `/api/projects/${p.id}/export.csv`;
      $("#edit-export-srt").href = `/api/projects/${p.id}/subtitles.srt?download=true`;
    }
    renderEditExtras(p);
    $("#edit-cut-start").disabled = !hasItems;
    $("#edit-play-all").disabled = !hasItems;
    if ($("#edit-loop-clip")) $("#edit-loop-clip").disabled = !hasItems;
    $("#edit-empty").classList.toggle("hidden", hasItems);
    $(".edit-player-wrap").classList.toggle("hidden", !hasItems);

    const ul = $("#edit-list");
    ul.innerHTML = "";
    if (!edit.selectedSplitIds) edit.selectedSplitIds = new Set();
    const validIds = new Set(items.map((x) => x.id));
    for (const sid of [...edit.selectedSplitIds]) if (!validIds.has(sid)) edit.selectedSplitIds.delete(sid);
    if (edit.selectedItemId && !validIds.has(edit.selectedItemId)) edit.selectedItemId = null;

    items.forEach((it, idx) => {
      const li = document.createElement("li");
      const eff = it.effects || {};
      const panels = eff.panels || [];
      li.className = `edit-item${idx === edit.playIdx ? " playing" : ""}${it.id === edit.selectedItemId ? " selected" : ""}`;
      li.draggable = true;
      li.dataset.id = String(it.id);
      const isVideo = it.media_type === "video";
      const online = sourceConnected(it.source_id);
      const chips = [];
      if (panels.length) chips.push(`<span class="edit-chip split">${panels.length + 1}× vedle sebe</span>`);
      if (eff.transition && eff.transition !== "none") chips.push(`<span class="edit-chip tr">↔ ${escHtml(eff.transition)} ${Number(eff.transition_sec || 0.45).toFixed(2)}s</span>`);
      if (eff.speed && Math.abs(Number(eff.speed) - 1) > 0.01) chips.push(`<span class="edit-chip">${Number(eff.speed)}×</span>`);
      if (eff.ken_burns && eff.ken_burns !== "none") chips.push(`<span class="edit-chip">${escHtml(KB_LABELS[eff.ken_burns] || "Ken Burns")}</span>`);
      if (eff.color_preset && eff.color_preset !== "none") chips.push(`<span class="edit-chip">${escHtml(eff.color_preset)}</span>`);
      if (eff.muted) chips.push(`<span class="edit-chip">ztlumeno</span>`);
      const splitSub = panels.length
        ? `<div class="muted-xs">+ ${panels.map((x) => escHtml(x.filename || `#${x.media_id}`)).join(" + ")}</div>`
        : "";
      li.innerHTML = `
        <input type="checkbox" class="edit-check" title="Vybrat pro spojení 2–3 záběrů vedle sebe" ${edit.selectedSplitIds.has(it.id) ? "checked" : ""} />
        <span class="edit-num">${idx + 1}</span>
        <button type="button" class="edit-thumb" title="Přehrát tento záběr">
          ${it.thumb_rel_path ? `<img src="${thumbUrl(it.thumb_rel_path)}" alt="" loading="lazy" />` : icon(isVideo ? "film" : "gallery")}
          <span class="edit-thumb-play">${icon("play")}</span>
        </button>
        <div class="edit-info">
          <div class="edit-name" title="${escHtml((it.source_alias ? it.source_alias + " / " : "") + it.rel_path)}">${escHtml(it.filename)}${online ? "" : ' <span class="edit-offline">disk odpojen</span>'}</div>
          ${splitSub}
          <div class="edit-times">
            ${isVideo ? `<label>Od <input class="input-xs tc-in" value="${fmtTc(it.in_sec, true)}" aria-label="Začátek" /></label>
            <label>Do <input class="input-xs tc-out" value="${fmtTc(it.out_sec, true)}" aria-label="Konec" /></label>` :
              `<label>Fotka na <input class="input-xs tc-out" value="${String(it.out_sec).replace(".", ",")}" aria-label="Délka fotky v sekundách" /> s</label>`}
            <span class="edit-len">${fmtLen(it.length_sec)}</span>
            ${editBeatMark(idx)}
          </div>
          ${chips.length ? `<div class="edit-badges">${chips.join("")}</div>` : ""}
          <input class="input-xs edit-note" value="${escHtml(it.note || "")}" placeholder="Poznámka (např. úvod, detail motoru…)" maxlength="200" aria-label="Poznámka" />
        </div>
        <div class="edit-actions">
          <button type="button" class="icon-btn btn-xs" data-act="fx" title="Efekty, přechod, rychlost a split-screen">${icon("sliders")}</button>
          <button type="button" class="icon-btn btn-xs" data-act="dup" title="Duplikovat záběr" aria-label="Duplikovat záběr">${icon("copy")}</button>
          <button type="button" class="icon-btn btn-xs" data-act="up" title="Posunout výš" ${idx === 0 ? "disabled" : ""}>${icon("up")}</button>
          <button type="button" class="icon-btn btn-xs" data-act="down" title="Posunout níž" ${idx === items.length - 1 ? "disabled" : ""}>${icon("down")}</button>
          <button type="button" class="icon-btn btn-xs" data-act="open" title="Otevřít v přehrávači a doladit začátek/konec">${icon("in")}</button>
          <button type="button" class="icon-btn btn-xs danger" data-act="remove" title="Odebrat ze střihu">${icon("x")}</button>
        </div>`;
      li.querySelector(".edit-check").addEventListener("change", (e) => {
        if (e.target.checked) edit.selectedSplitIds.add(it.id);
        else edit.selectedSplitIds.delete(it.id);
        updateSplitCombineBtn();
      });
      li.querySelector(".edit-thumb").onclick = () => {
        edit.selectedItemId = it.id;
        playEditItem(idx, false);
        renderPhase3Edit(edit.project);
      };
      li.querySelector('[data-act="fx"]').onclick = () => {
        const opening = edit.selectedItemId !== it.id;
        edit.selectedItemId = opening ? it.id : null;
        if (opening) {
          const cStart = Number(it.start_sec || 0);
          const cEnd = Number(it.end_sec != null ? it.end_sec : cStart + Number(it.length_sec || 0));
          if (editLive.t < cStart || editLive.t >= cEnd) {
            seekEditTime(cStart + Math.min(0.25, Number(it.length_sec || 0) * 0.2));
          }
        }
        renderEdit();
        if (edit.selectedItemId) $("#edit-inspector")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      };
      li.querySelector('[data-act="dup"]').onclick = () => duplicateClipItem(it.id);
      const save = async (changes) => {
        try {
          await apiJson(`/api/clip-items/${it.id}`, { method: "PATCH", body: JSON.stringify(changes) });
          await reloadEditProject();
        } catch (e) {
          showToast(e.message, "err");
          renderEdit();
        }
      };
      const inEl = li.querySelector(".tc-in");
      const outEl = li.querySelector(".tc-out");
      if (inEl) {
        inEl.addEventListener("change", () => {
          const v = parseTc(inEl.value);
          if (v == null) return renderEdit(), showToast("Zadejte čas jako 1:05.2 nebo 65,2", "err");
          save({ in_sec: v });
        });
      }
      outEl.addEventListener("change", () => {
        const v = parseTc(outEl.value);
        if (v == null) return renderEdit(), showToast("Zadejte čas jako 1:05.2 nebo 65,2", "err");
        save(isVideo ? { out_sec: v } : { in_sec: 0, out_sec: v });
      });
      li.querySelector(".edit-note").addEventListener("change", (e) => save({ note: e.target.value }));
      li.querySelector('[data-act="up"]').onclick = () => moveEditItem(idx, -1);
      li.querySelector('[data-act="down"]').onclick = () => moveEditItem(idx, 1);
      li.querySelector('[data-act="remove"]').onclick = async () => {
        try {
          await apiJson(`/api/clip-items/${it.id}`, { method: "DELETE" });
          await reloadEditProject();
        } catch (e) {
          showToast(e.message, "err");
        }
      };
      li.querySelector('[data-act="open"]').onclick = () => {
        lbClip.preset = isVideo ? { media_id: it.media_id, in_sec: it.in_sec, out_sec: it.out_sec } : null;
        openLightboxByMediaId(it.media_id, isVideo ? it.in_sec : 0, [], false);
      };
      // Přetahování myší
      li.addEventListener("dragstart", (e) => {
        e.dataTransfer.setData("text/plain", String(it.id));
        li.classList.add("dragging");
      });
      li.addEventListener("dragend", () => li.classList.remove("dragging"));
      li.addEventListener("dragover", (e) => {
        e.preventDefault();
        li.classList.add("drop-target");
      });
      li.addEventListener("dragleave", () => li.classList.remove("drop-target"));
      li.addEventListener("drop", (e) => {
        e.preventDefault();
        li.classList.remove("drop-target");
        const fromId = Number(e.dataTransfer.getData("text/plain"));
        const ids = items.map((x) => x.id).filter((x) => x !== fromId);
        ids.splice(ids.indexOf(it.id) + (fromId && items.findIndex((x) => x.id === fromId) < idx ? 1 : 0), 0, fromId);
        reorderEdit(ids);
      });
      ul.appendChild(li);
    });
    renderPhase3Edit(p);
    updateEditBadge();
    syncEditCards();
    syncLiveAfterProjectUpdate(p);
  }

  async function reloadEditProject() {
    if (!edit.activeId) return;
    edit.project = (await apiJson(`/api/projects/${edit.activeId}`)).project;
    await loadEditProjects();
    renderEdit();
  }

  async function reorderEdit(ids) {
    try {
      const res = await apiJson(`/api/projects/${edit.activeId}/reorder`, { method: "POST", body: JSON.stringify({ item_ids: ids }) });
      edit.project = res.project;
      renderEdit();
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  function moveEditItem(idx, delta) {
    const ids = edit.project.items.map((x) => x.id);
    const j = idx + delta;
    if (j < 0 || j >= ids.length) return;
    [ids[idx], ids[j]] = [ids[j], ids[idx]];
    reorderEdit(ids);
  }

  // --- Živý Canvas kompozitor v reálném čase (Ken Burns pro fotky i videa, zoom, výřezy, přechody, split-screen, texty, titulky, zvuk) ---

  const clampNum = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
  const round3 = (v) => Math.round(v * 1000) / 1000;
  const easeInOut = (u) => (u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2);

  function cssFilterForEffects(eff) {
    if (!eff) return "";
    const parts = [];
    const preset = eff.color_preset || "none";
    let br = 1 + Number(eff.brightness || 0);
    let ct = Number(eff.contrast != null ? eff.contrast : 1);
    let sat = Number(eff.saturation != null ? eff.saturation : 1);
    if (preset === "vivid") { ct *= 1.1; sat *= 1.25; br += 0.02; }
    else if (preset === "cinematic") { ct *= 1.14; sat *= 0.88; br -= 0.02; }
    else if (preset === "bw") { sat = 0; ct *= 1.15; }
    else if (preset === "warm") { parts.push("sepia(0.18)"); }
    else if (preset === "cool") { parts.push("hue-rotate(12deg)"); }
    br = clampNum(br, 0.3, 1.8);
    ct = clampNum(ct, 0.4, 2.2);
    sat = clampNum(sat, 0, 2.8);
    if (Math.abs(br - 1) > 0.01) parts.push(`brightness(${br.toFixed(2)})`);
    if (Math.abs(ct - 1) > 0.01) parts.push(`contrast(${ct.toFixed(2)})`);
    if (Math.abs(sat - 1) > 0.01) parts.push(`saturate(${sat.toFixed(2)})`);
    return parts.join(" ");
  }

  function resolveProjectAspectSize(p) {
    const st = (p && p.settings) || {};
    const ar = st.aspect_ratio || "auto";
    if (ar === "9:16") return { baseW: 1080, baseH: 1920, arClass: "ar-9-16" };
    if (ar === "16:9") return { baseW: 1920, baseH: 1080, arClass: "ar-16-9" };
    if (ar === "1:1") return { baseW: 1080, baseH: 1080, arClass: "ar-1-1" };
    if (ar === "4:5") return { baseW: 1080, baseH: 1350, arClass: "ar-4-5" };
    const items = (p && p.items) || [];
    const counts = new Map();
    let bestCount = 0;
    let bestW = 1920;
    let bestH = 1080;
    for (const it of items) {
      if (it.media_type === "video" && it.width && it.height) {
        const w = Number(it.width);
        const h = Number(it.height);
        const key = `${w}x${h}`;
        const n = (counts.get(key) || 0) + 1;
        counts.set(key, n);
        if (n > bestCount) { bestCount = n; bestW = w; bestH = h; }
      }
    }
    if (!bestCount) {
      for (const it of items) {
        if (it.width && it.height) { bestW = Number(it.width); bestH = Number(it.height); break; }
      }
    }
    if (bestH > bestW) return { baseW: 1080, baseH: 1920, arClass: "ar-9-16" };
    if (bestW === bestH) return { baseW: 1080, baseH: 1080, arClass: "ar-1-1" };
    return { baseW: 1920, baseH: 1080, arClass: "ar-16-9" };
  }

  function recomputeEditTimings(p) {
    if (!p || !Array.isArray(p.items)) return 0;
    let cursor = 0;
    p.items.forEach((it, idx) => {
      const eff = it.effects || {};
      const speed = clampNum(Number(eff.speed != null ? eff.speed : 1), 0.25, 4);
      const rawLen = Math.max(0.05, Number(it.out_sec || 0) - Number(it.in_sec || 0));
      const len = round3(rawLen / speed);
      it.length_sec = len;
      const tr = String(eff.transition || "none");
      let overlap = 0;
      if (idx > 0 && tr !== "none") {
        const prevLen = Math.max(0, Number(p.items[idx - 1].length_sec || 0));
        const wanted = Number(eff.transition_sec != null ? eff.transition_sec : 0.45);
        const maxOv = Math.max(0, Math.min(prevLen, len) * 0.45);
        overlap = maxOv >= 0.08 ? round3(Math.min(wanted, maxOv)) : 0;
      }
      const start = Math.max(0, cursor - overlap);
      const end = start + len;
      it.start_sec = round3(start);
      it.end_sec = round3(end);
      it.overlap_sec = overlap;
      cursor = end;
    });
    p.total_sec = round3(cursor);
    return p.total_sec;
  }

  function syncLiveCanvasSize(p) {
    const canvas = $("#edit-live-canvas");
    if (!canvas) return { w: 854, h: 480 };
    const { baseW, baseH } = resolveProjectAspectSize(p);
    const res = [360, 480, 720].includes(Number(editLive.previewRes)) ? Number(editLive.previewRes) : 480;
    let outW;
    let outH;
    if (baseH > baseW) {
      outW = res;
      outH = Math.round((outW * baseH) / baseW);
    } else {
      outH = res;
      outW = Math.round((outH * baseW) / baseH);
    }
    outW = Math.max(64, Math.floor(outW / 2) * 2);
    outH = Math.max(64, Math.floor(outH / 2) * 2);
    if (canvas.width !== outW || canvas.height !== outH) {
      canvas.width = outW;
      canvas.height = outH;
    }
    return { w: outW, h: outH };
  }

  function getLiveBuffer(key, w, h) {
    if (!editLive[key]) editLive[key] = document.createElement("canvas");
    const c = editLive[key];
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    return c;
  }

  function scheduleLiveDraw() {
    if (editLive.playing || editLive.redrawQueued) return;
    editLive.redrawQueued = true;
    requestAnimationFrame(() => {
      editLive.redrawQueued = false;
      if (!editLive.playing && state.tab === "edit") renderLiveFrame();
    });
  }

  function loadCachedImage(primaryUrl, fallbackUrl) {
    if (!primaryUrl && !fallbackUrl) return null;
    const url = primaryUrl || fallbackUrl;
    let rec = editLive.imgCache.get(url);
    if (!rec) {
      const img = new Image();
      rec = { img, loaded: false, failed: false, triedFallback: false };
      img.onload = () => {
        rec.loaded = true;
        scheduleLiveDraw();
      };
      img.onerror = () => {
        if (!rec.triedFallback && fallbackUrl) {
          let nextHref = fallbackUrl;
          try { nextHref = new URL(fallbackUrl, location.href).href; } catch (_) {}
          if (img.src !== nextHref) {
            rec.triedFallback = true;
            img.src = fallbackUrl;
            return;
          }
        }
        rec.failed = true;
        scheduleLiveDraw();
      };
      editLive.imgCache.set(url, rec);
      img.src = url;
    }
    return rec.loaded && rec.img.naturalWidth > 0 ? rec.img : null;
  }

  function getPhotoMedia(spec) {
    const photoW = editLive.previewRes <= 480 ? 960 : 1440;
    const online = sourceConnected(spec.source_id);
    const fallback = spec.thumb_rel_path ? thumbUrl(spec.thumb_rel_path) : null;
    const primary = online
      ? `/api/media/${spec.media_id}/frame.jpg?t=0&w=${photoW}&precise=true&cache=1`
      : (fallback || `/api/media/${spec.media_id}/frame.jpg?t=0&w=${photoW}&precise=false&cache=1`);
    return loadCachedImage(primary, fallback);
  }

  function getFallbackVideoFrame(spec) {
    const photoW = editLive.previewRes <= 480 ? 960 : 1440;
    const tVal = Math.max(0, Number(spec.in_sec || 0)).toFixed(2);
    const online = sourceConnected(spec.source_id);
    const fallback = spec.thumb_rel_path ? thumbUrl(spec.thumb_rel_path) : null;
    const primary = online
      ? `/api/media/${spec.media_id}/frame.jpg?t=${tVal}&w=${photoW}&precise=false&cache=1`
      : (fallback || `/api/media/${spec.media_id}/frame.jpg?t=${tVal}&w=${photoW}&precise=false&cache=1`);
    return loadCachedImage(primary, fallback);
  }

  function getVideoEntry(slotKey, spec) {
    if (!sourceConnected(spec.source_id)) {
      return { el: null, fallbackImg: getFallbackVideoFrame(spec) };
    }
    const pool = $("#edit-media-pool");
    let entry = editLive.videoPool.get(slotKey);
    const srcUrl = `/api/media/${spec.media_id}/original`;
    if (!entry || entry.mediaId !== spec.media_id) {
      if (entry && entry.el) {
        entry.el.pause();
        entry.el.removeAttribute("src");
        entry.el.load();
        entry.el.remove();
      }
      const el = document.createElement("video");
      el.playsInline = true;
      el.preload = "auto";
      el.muted = true;
      el.src = srcUrl;
      if (pool) pool.appendChild(el);
      entry = { el, mediaId: spec.media_id, src: srcUrl, failed: false, desiredTime: null };
      const syncSeek = () => {
        if (entry.desiredTime != null && !editLive.playing && !el.seeking && Math.abs(el.currentTime - entry.desiredTime) > 0.045) {
          try { el.currentTime = entry.desiredTime; } catch (_) {}
        }
        scheduleLiveDraw();
      };
      el.addEventListener("loadedmetadata", syncSeek);
      el.addEventListener("loadeddata", scheduleLiveDraw);
      el.addEventListener("canplay", scheduleLiveDraw);
      el.addEventListener("seeked", syncSeek);
      el.addEventListener("error", () => {
        entry.failed = true;
        scheduleLiveDraw();
      });
      editLive.videoPool.set(slotKey, entry);
    }
    if (entry.failed) return { el: null, fallbackImg: getFallbackVideoFrame(spec) };
    return entry;
  }

  function getPanelMediaSource(slotKey, spec) {
    if (spec.media_type !== "video") return getPhotoMedia(spec);
    const entry = getVideoEntry(slotKey, spec);
    if (entry.el && entry.el.readyState >= 2) return entry.el;
    return entry.fallbackImg || getFallbackVideoFrame(spec);
  }

  function ensureVoAudio(vo, projectId) {
    let a = editLive.voAudios.get(vo.id);
    const src = `/api/projects/${projectId}/voiceovers/${encodeURIComponent(vo.id)}/file?v=${encodeURIComponent(vo.path || "")}`;
    if (!a || a.dataset.src !== src) {
      if (a) { a.pause(); a.remove(); }
      a = document.createElement("audio");
      a.preload = "auto";
      a.dataset.src = src;
      a.src = src;
      $("#edit-media-pool")?.appendChild(a);
      editLive.voAudios.set(vo.id, a);
    }
    return a;
  }

  function pruneMediaPool(p) {
    const validVideos = new Set();
    const validVos = new Set();
    if (p && Array.isArray(p.items)) {
      p.items.forEach((it) => {
        const eff = it.effects || {};
        const panels = eff.panels || [];
        if (panels.length) {
          [it, ...panels.slice(0, 2)].forEach((sp, k) => {
            if (sp.media_type === "video") validVideos.add(`${it.id}_p${k}_${sp.media_id}`);
          });
        } else if (it.media_type === "video") {
          validVideos.add(`${it.id}_p0_${it.media_id}`);
        }
      });
    }
    for (const [key, entry] of editLive.videoPool.entries()) {
      if (!validVideos.has(key)) {
        if (entry.el) {
          entry.el.pause();
          entry.el.removeAttribute("src");
          entry.el.load();
          entry.el.remove();
        }
        editLive.videoPool.delete(key);
      }
    }
    if (p && Array.isArray(p.voiceovers)) {
      p.voiceovers.forEach((vo) => validVos.add(vo.id));
    }
    for (const [vid, a] of editLive.voAudios.entries()) {
      if (!validVos.has(vid)) {
        a.pause();
        a.remove();
        editLive.voAudios.delete(vid);
      }
    }
    const mus = p && p.music;
    if (!mus) {
      if (editLive.musicAudio) {
        editLive.musicAudio.pause();
        editLive.musicAudio.remove();
        editLive.musicAudio = null;
      }
    } else {
      const mSrc = `/api/projects/${p.id}/music/file?v=${encodeURIComponent(mus.path || "")}`;
      if (!editLive.musicAudio) {
        editLive.musicAudio = document.createElement("audio");
        editLive.musicAudio.preload = "auto";
        $("#edit-media-pool")?.appendChild(editLive.musicAudio);
      }
      if (editLive.musicAudio.dataset.src !== mSrc) {
        editLive.musicAudio.dataset.src = mSrc;
        editLive.musicAudio.src = mSrc;
      }
    }
  }

  function findActivePlaybackState(p, t) {
    const items = (p && p.items) || [];
    if (!items.length) return { idx: -1, curr: null, prev: null, u: 0 };
    const total = Number(p.total_sec || 0);
    const tc = clampNum(t, 0, Math.max(0, total));
    for (let i = items.length - 1; i >= 0; i--) {
      const it = items[i];
      const s = Number(it.start_sec || 0);
      const e = Number(it.end_sec != null ? it.end_sec : s + Number(it.length_sec || 0));
      const ov = Number(it.overlap_sec || 0);
      if (i > 0 && ov > 0.01 && tc >= s && tc < Number(items[i - 1].end_sec || s + ov)) {
        const u = clampNum((tc - s) / ov, 0, 1);
        return { idx: i, curr: it, prev: items[i - 1], u };
      }
      if (tc >= s && (tc < e || i === items.length - 1)) {
        return { idx: i, curr: it, prev: null, u: 0 };
      }
    }
    return { idx: 0, curr: items[0], prev: null, u: 0 };
  }

  function setCtxFilter(ctx, flt) {
    try { ctx.filter = flt || "none"; } catch (_) {}
  }

  // Poloha obličeje v záběru → posun ořezu (stejný výpočet jako ve finálním renderu)
  function focusToCrop(focus, size, win, anchor) {
    if (size - win < 1) return 0.5;
    return clampNum((focus * size - anchor * win) / (size - win), 0, 1);
  }

  function drawPanelToCtx(ctx, mediaSource, spec, eff, boxX, boxY, boxW, boxH, localT, clipLen, settings, isSplitCell) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(boxX, boxY, boxW, boxH);
    ctx.clip();
    ctx.fillStyle = settings.split_bg || "#0b0d14";
    ctx.fillRect(boxX, boxY, boxW, boxH);

    if (!mediaSource) {
      ctx.fillStyle = "#64748b";
      ctx.font = `600 ${Math.max(12, Math.round(boxH * 0.04))}px system-ui, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("Načítám…", boxX + boxW / 2, boxY + boxH / 2);
      ctx.restore();
      return;
    }

    const rawW = mediaSource.videoWidth || mediaSource.naturalWidth;
    const rawH = mediaSource.videoHeight || mediaSource.naturalHeight;
    if (!rawW || !rawH) {
      ctx.restore();
      return;
    }
    const rot = isSplitCell ? 0 : Number(eff.rotate || 0);
    const flip = !isSplitCell && Boolean(eff.flip_h);
    const side = rot === 90 || rot === 270;
    const sw = side ? rawH : rawW;
    const sh = side ? rawW : rawH;
    const drawSource = (dx, dy, dw, dh) => {
      if (!rot && !flip) return ctx.drawImage(mediaSource, dx, dy, dw, dh);
      ctx.save();
      ctx.translate(dx + dw / 2, dy + dh / 2);
      if (flip) ctx.scale(-1, 1);
      if (rot) ctx.rotate((rot * Math.PI) / 180);
      const [w0, h0] = side ? [dh, dw] : [dw, dh];
      ctx.drawImage(mediaSource, -w0 / 2, -h0 / 2, w0, h0);
      ctx.restore();
    };

    const p = clampNum(localT / Math.max(0.001, clipLen), 0, 1);
    const fit = isSplitCell ? "cover" : ((eff.fit_mode && eff.fit_mode !== "auto") ? eff.fit_mode : (settings.fit_mode || "cover"));
    const baseZoom = clampNum(Number(eff.zoom != null ? eff.zoom : 1), 1, 2.5);
    let cx = 0.5;
    let cy = clampNum(Number(eff.crop_y != null ? eff.crop_y : 0.5), 0, 1);
    if (eff.crop_x != null) cx = clampNum(Number(eff.crop_x), 0, 1);
    else if (eff.auto_face_crop !== false && spec.face_crop_x != null) {
      let ffx = Number(spec.face_crop_x);
      let ffy = Number(spec.face_crop_y != null ? spec.face_crop_y : 0.5);
      if (rot === 90) [ffx, ffy] = [1 - ffy, ffx];
      else if (rot === 180) [ffx, ffy] = [1 - ffx, 1 - ffy];
      else if (rot === 270) [ffx, ffy] = [ffy, 1 - ffx];
      if (flip) ffx = 1 - ffx;
      const k = Math.max(boxW / sw, boxH / sh) * baseZoom;
      cx = focusToCrop(ffx, sw * k, boxW, 0.5);
      if (spec.face_crop_y != null) cy = focusToCrop(ffy, sh * k, boxH, 0.42);
    }
    const kb = eff.ken_burns || "none";

    let z = baseZoom;
    let fx = cx;
    let fy = cy;
    let coverFx = cx;
    if (kb === "zoom_in") {
      const z1 = Math.min(3.0, baseZoom * 1.20);
      z = baseZoom + (z1 - baseZoom) * p;
    } else if (kb === "zoom_out") {
      const z0 = Math.min(3.0, baseZoom * 1.20);
      z = z0 - (z0 - baseZoom) * p;
    } else if (kb === "pan_left") {
      z = Math.min(3.0, Math.max(1.18, baseZoom * 1.15));
      fx = 1 - p;
      coverFx = 0.5;
    } else if (kb === "pan_right") {
      z = Math.min(3.0, Math.max(1.18, baseZoom * 1.15));
      fx = p;
      coverFx = 0.5;
    }

    const flt = cssFilterForEffects(eff);
    ctx.translate(boxX, boxY);
    ctx.translate(-boxW * (z - 1) * fx, -boxH * (z - 1) * fy);
    ctx.scale(z, z);

    if (fit === "cover") {
      const s = Math.max(boxW / sw, boxH / sh);
      const dw = sw * s;
      const dh = sh * s;
      const dx = -(dw - boxW) * coverFx;
      const dy = -(dh - boxH) * cy;
      setCtxFilter(ctx, flt || "none");
      drawSource(dx, dy, dw, dh);
    } else if (fit === "blur_bg") {
      const sBg = Math.max(boxW / sw, boxH / sh);
      const dwBg = sw * sBg;
      const dhBg = sh * sBg;
      const bgExpand = 1.08;
      const blurPx = Math.max(6, Math.round(boxH * 0.032));
      setCtxFilter(ctx, (flt ? `${flt} ` : "") + `blur(${blurPx}px)`);
      drawSource(
        -(dwBg * bgExpand - boxW) / 2,
        -(dhBg * bgExpand - boxH) / 2,
        dwBg * bgExpand,
        dhBg * bgExpand
      );
      const sFg = Math.min(boxW / sw, boxH / sh);
      const dwFg = sw * sFg;
      const dhFg = sh * sFg;
      setCtxFilter(ctx, flt || "none");
      drawSource((boxW - dwFg) / 2, (boxH - dhFg) / 2, dwFg, dhFg);
    } else {
      const sFg = Math.min(boxW / sw, boxH / sh);
      const dwFg = sw * sFg;
      const dhFg = sh * sFg;
      setCtxFilter(ctx, flt || "none");
      drawSource((boxW - dwFg) / 2, (boxH - dhFg) / 2, dwFg, dhFg);
    }

    setCtxFilter(ctx, "none");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    const preset = eff.color_preset || "none";
    if (preset === "warm" || preset === "cool" || preset === "cinematic") {
      ctx.globalCompositeOperation = "soft-light";
      ctx.fillStyle =
        preset === "warm" ? "rgba(255, 145, 50, 0.14)" :
        preset === "cool" ? "rgba(50, 130, 255, 0.14)" : "rgba(20, 45, 95, 0.12)";
      ctx.fillRect(boxX, boxY, boxW, boxH);
      ctx.globalCompositeOperation = "source-over";
    }
    if (eff.vignette && !isSplitCell) {
      const mx = boxX + boxW / 2;
      const my = boxY + boxH / 2;
      const g = ctx.createRadialGradient(mx, my, Math.min(boxW, boxH) * 0.3, mx, my, Math.hypot(boxW, boxH) / 2);
      g.addColorStop(0, "rgba(0,0,0,0)");
      g.addColorStop(1, "rgba(0,0,0,0.6)");
      ctx.fillStyle = g;
      ctx.fillRect(boxX, boxY, boxW, boxH);
    }
    ctx.restore();
  }

  function renderClipSlotToCtx(ctx, item, localT, w, h, settings) {
    const eff = item.effects || {};
    const panels = eff.panels || [];
    const clipLen = Math.max(0.15, Number(item.length_sec || 0.15));
    if (panels.length) {
      ctx.fillStyle = settings.split_bg || "#0b0d14";
      ctx.fillRect(0, 0, w, h);
      const allSpecs = [item, ...panels.slice(0, 2)];
      const k = allSpecs.length;
      const gap = Math.max(0, Math.round((Number(settings.split_gap != null ? settings.split_gap : 8) * w) / 1920));
      const cellW = Math.max(16, Math.floor((w - gap * (k - 1)) / k));
      const totalPanelsW = cellW * k + gap * (k - 1);
      const xStart = Math.max(0, Math.floor((w - totalPanelsW) / 2));
      allSpecs.forEach((sp, j) => {
        const pEff = j === 0 ? eff : sp;
        const slotKey = `${item.id}_p${j}_${sp.media_id}`;
        const src = getPanelMediaSource(slotKey, sp);
        drawPanelToCtx(ctx, src, sp, pEff, xStart + j * (cellW + gap), 0, cellW, h, localT, clipLen, settings, true);
      });
      return;
    }
    const slotKey = `${item.id}_p0_${item.media_id}`;
    const src = getPanelMediaSource(slotKey, item);
    drawPanelToCtx(ctx, src, item, eff, 0, 0, w, h, localT, clipLen, settings, false);
  }

  function compositeTransition(ctx, bufA, bufB, tr, u, w, h) {
    ctx.save();
    if (tr === "fadeblack" || tr === "fadewhite") {
      ctx.fillStyle = tr === "fadewhite" ? "#ffffff" : "#000000";
      ctx.fillRect(0, 0, w, h);
      if (u < 0.5) {
        ctx.globalAlpha = clampNum(1 - 2 * u, 0, 1);
        ctx.drawImage(bufA, 0, 0);
      } else {
        ctx.globalAlpha = clampNum(2 * u - 1, 0, 1);
        ctx.drawImage(bufB, 0, 0);
      }
      ctx.restore();
      return;
    }
    if (tr === "slideleft" || tr === "smoothleft") {
      const e = tr === "smoothleft" ? easeInOut(u) : u;
      ctx.drawImage(bufA, -w * e, 0);
      ctx.drawImage(bufB, w * (1 - e), 0);
      ctx.restore();
      return;
    }
    if (tr === "slideright" || tr === "smoothright") {
      const e = tr === "smoothright" ? easeInOut(u) : u;
      ctx.drawImage(bufA, w * e, 0);
      ctx.drawImage(bufB, -w * (1 - e), 0);
      ctx.restore();
      return;
    }
    if (tr === "wipeleft") {
      ctx.drawImage(bufA, 0, 0);
      ctx.beginPath();
      ctx.rect(w * (1 - u), 0, w * u, h);
      ctx.clip();
      ctx.drawImage(bufB, 0, 0);
      ctx.restore();
      return;
    }
    if (tr === "wiperight") {
      ctx.drawImage(bufA, 0, 0);
      ctx.beginPath();
      ctx.rect(0, 0, w * u, h);
      ctx.clip();
      ctx.drawImage(bufB, 0, 0);
      ctx.restore();
      return;
    }
    if (tr === "wipeup") {
      ctx.drawImage(bufA, 0, 0);
      ctx.beginPath();
      ctx.rect(0, h * (1 - u), w, h * u);
      ctx.clip();
      ctx.drawImage(bufB, 0, 0);
      ctx.restore();
      return;
    }
    if (tr === "wipedown") {
      ctx.drawImage(bufA, 0, 0);
      ctx.beginPath();
      ctx.rect(0, 0, w, h * u);
      ctx.clip();
      ctx.drawImage(bufB, 0, 0);
      ctx.restore();
      return;
    }
    if (tr === "zoomin") {
      const s = 1 + 0.45 * u;
      ctx.save();
      ctx.translate(w / 2, h / 2);
      ctx.scale(s, s);
      ctx.drawImage(bufA, -w / 2, -h / 2);
      ctx.restore();
      ctx.globalAlpha = clampNum(u, 0, 1);
      ctx.drawImage(bufB, 0, 0);
      ctx.restore();
      return;
    }
    if (tr === "circleopen") {
      ctx.drawImage(bufA, 0, 0);
      const maxR = Math.hypot(w / 2, h / 2);
      ctx.beginPath();
      ctx.arc(w / 2, h / 2, Math.max(0.5, u * maxR), 0, Math.PI * 2);
      ctx.clip();
      ctx.drawImage(bufB, 0, 0);
      ctx.restore();
      return;
    }
    if (tr === "circleclose") {
      ctx.drawImage(bufB, 0, 0);
      ctx.beginPath();
      ctx.arc(w / 2, h / 2, Math.max(0.5, (1 - u) * Math.hypot(w / 2, h / 2)), 0, Math.PI * 2);
      ctx.clip();
      ctx.drawImage(bufA, 0, 0);
      ctx.restore();
      return;
    }
    if (tr === "slideup" || tr === "smoothup" || tr === "slidedown" || tr === "smoothdown") {
      const e = tr.startsWith("smooth") ? easeInOut(u) : u;
      const dir = tr.endsWith("up") ? -1 : 1;
      ctx.drawImage(bufA, 0, dir * h * e);
      ctx.drawImage(bufB, 0, -dir * h * (1 - e));
      ctx.restore();
      return;
    }
    if (tr === "radial") {
      ctx.drawImage(bufA, 0, 0);
      ctx.beginPath();
      ctx.moveTo(w / 2, h / 2);
      ctx.arc(w / 2, h / 2, Math.hypot(w, h), -Math.PI / 2, -Math.PI / 2 + u * Math.PI * 2);
      ctx.closePath();
      ctx.clip();
      ctx.drawImage(bufB, 0, 0);
      ctx.restore();
      return;
    }
    if (tr === "pixelize") {
      const cell = 1 + Math.round(Math.min(u, 1 - u) * 2 * w * 0.05);
      const small = getLiveBuffer("pix", Math.max(2, Math.round(w / cell)), Math.max(2, Math.round(h / cell)));
      const sctx = small.getContext("2d");
      const both = [[bufA, 1], [bufB, clampNum(u * 3 - 1, 0, 1)]];
      sctx.globalAlpha = 1;
      for (const [buf, alpha] of both) {
        sctx.globalAlpha = alpha;
        sctx.drawImage(buf, 0, 0, small.width, small.height);
      }
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(small, 0, 0, w, h);
      ctx.imageSmoothingEnabled = true;
      ctx.restore();
      return;
    }
    if (tr === "hblur" || tr === "fadegrays") {
      const k = Math.min(u, 1 - u) * 2;
      setCtxFilter(ctx, tr === "hblur" ? `blur(${(k * w * 0.03).toFixed(1)}px)` : `grayscale(${clampNum(k * 1.6, 0, 1).toFixed(2)})`);
    }
    // fade / dissolve
    ctx.drawImage(bufA, 0, 0);
    ctx.globalAlpha = clampNum(u, 0, 1);
    ctx.drawImage(bufB, 0, 0);
    ctx.restore();
  }

  function fillRoundedRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.lineTo(x + w - rr, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
    ctx.lineTo(x + w, y + h - rr);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
    ctx.lineTo(x + rr, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
    ctx.lineTo(x, y + rr);
    ctx.quadraticCurveTo(x, y, x + rr, y);
    ctx.closePath();
    ctx.fill();
  }

  function wrapCanvasLines(ctx, text, maxW) {
    const out = [];
    String(text || "").split(/\r?\n/).forEach((para) => {
      const words = para.trim().split(/\s+/).filter(Boolean);
      if (!words.length) return;
      let line = words[0];
      for (let i = 1; i < words.length; i++) {
        const test = `${line} ${words[i]}`;
        if (ctx.measureText(test).width <= maxW) line = test;
        else { out.push(line); line = words[i]; }
      }
      out.push(line);
    });
    return out.length ? out : [String(text || "")];
  }

  function drawLiveOverlays(ctx, p, tlSec, w, h) {
    const ovs = ((p && p.overlays) || []).filter((o) => tlSec >= Number(o.start_sec) && tlSec <= Number(o.end_sec));
    if (!ovs.length) return;
    ovs.forEach((ov) => {
      ctx.save();
      const fontSize = Math.max(13, Math.round((Number(ov.font_size || 64) * h) / 1080));
      ctx.font = `700 ${fontSize}px system-ui, -apple-system, sans-serif`;
      const lines = wrapCanvasLines(ctx, ov.text, w * 0.84);
      const lineH = Math.round(fontSize * 1.24);
      const blockH = lines.length * lineH;
      const maxLineW = Math.max(...lines.map((l) => ctx.measureText(l).width), 20);
      const pos = ov.position || "center";
      const style = ov.style || "title";
      const padX = Math.round(fontSize * 0.45);
      const padY = Math.round(fontSize * 0.25);

      let cx = w / 2;
      let startY = h / 2 - blockH / 2 + lineH / 2;
      ctx.textAlign = "center";
      if (pos === "top") startY = h * 0.1 + lineH / 2;
      else if (pos === "bottom") startY = h * 0.86 - blockH + lineH / 2;
      else if (pos === "lower_third") {
        startY = h * 0.86 - blockH + lineH / 2;
        cx = w * 0.07 + padX;
        ctx.textAlign = "left";
      }
      ctx.textBaseline = "middle";

      if (["pill", "lower_third", "caption"].includes(style)) {
        const bx = pos === "lower_third" ? w * 0.07 : w / 2 - maxLineW / 2 - padX;
        const by = startY - lineH / 2 - padY;
        ctx.fillStyle = ov.bg_color || "#000000";
        ctx.globalAlpha = ov.bg_opacity != null ? Number(ov.bg_opacity) : 0.6;
        fillRoundedRect(ctx, bx, by, maxLineW + padX * 2, blockH + padY * 2, Math.round(fontSize * 0.28));
        ctx.globalAlpha = 1;
      }

      const outline = Math.max(1, Math.round((Number(ov.outline != null ? ov.outline : 3) * h) / 1080));
      ctx.lineJoin = "round";
      ctx.strokeStyle = "rgba(0,0,0,0.85)";
      ctx.lineWidth = outline * 2;
      ctx.fillStyle = ov.color || "#FFFFFF";
      lines.forEach((line, li) => {
        const y = startY + li * lineH;
        if (outline > 0) ctx.strokeText(line, cx, y);
        ctx.fillText(line, cx, y);
      });
      ctx.restore();
    });
  }

  function drawLiveSubtitles(ctx, p, tlSec, w, h) {
    const st = (p && p.settings) || {};
    const subSrc = st.subtitle_source || "auto";
    if (subSrc === "none" || !editLive.subtitles.length) return;
    const hit = editLive.subtitles.find((c) => {
      if (tlSec < Number(c.start) || tlSec > Number(c.end)) return false;
      if (subSrc === "voiceover") return c.source === "voiceover";
      if (subSrc === "clips") return c.source === "clip";
      return true;
    });
    if (!hit) return;

    ctx.save();
    const style = st.subtitle_style || "reels_bold";
    const pos = st.subtitle_position || "bottom";
    const fontSize = Math.max(13, Math.round(((Number(st.subtitle_size || 56) * h) / 1080) * (style === "reels_bold" || style === "karaoke" ? 1.0 : 0.86)));
    ctx.font = `800 ${fontSize}px system-ui, -apple-system, sans-serif`;
    const lines = wrapCanvasLines(ctx, hit.text, w * 0.86).slice(0, 3);
    const lineH = Math.round(fontSize * 1.25);
    const blockH = lines.length * lineH;
    const baseY = pos === "top" ? h * 0.14 : pos === "center" ? h * 0.5 - blockH / 2 + lineH / 2 : h * 0.88 - blockH + lineH / 2;

    if (style === "minimal" || style === "classic") {
      const maxW = Math.max(...lines.map((l) => ctx.measureText(l).width), 20);
      const padX = Math.round(fontSize * 0.42);
      const padY = Math.round(fontSize * 0.22);
      ctx.fillStyle = "rgba(0, 0, 0, 0.62)";
      fillRoundedRect(ctx, w / 2 - maxW / 2 - padX, baseY - lineH / 2 - padY, maxW + padX * 2, blockH + padY * 2, Math.round(fontSize * 0.25));
    }

    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "rgba(0, 0, 0, 0.9)";
    ctx.lineWidth = Math.max(2, Math.round(fontSize * 0.18));
    const fgColor = st.subtitle_color || "#FFFFFF";
    const hiColor = st.subtitle_highlight || "#FFE135";

    if (style === "karaoke") {
      const words = String(hit.text || "").trim().split(/\s+/).filter(Boolean);
      const prog = clampNum((tlSec - Number(hit.start)) / Math.max(0.1, Number(hit.end) - Number(hit.start)), 0, 0.999);
      const activeIdx = Math.floor(prog * words.length);
      let wordOffset = 0;
      lines.forEach((line, li) => {
        const lWords = line.split(" ");
        const totalLineW = ctx.measureText(line).width;
        let xCur = w / 2 - totalLineW / 2;
        const y = baseY + li * lineH;
        ctx.textAlign = "left";
        lWords.forEach((wd, wi) => {
          const piece = wi < lWords.length - 1 ? `${wd} ` : wd;
          const isAct = (wordOffset + wi) <= activeIdx;
          ctx.fillStyle = isAct ? hiColor : fgColor;
          ctx.strokeText(piece, xCur, y);
          ctx.fillText(piece, xCur, y);
          xCur += ctx.measureText(piece).width;
        });
        wordOffset += lWords.length;
      });
    } else {
      ctx.textAlign = "center";
      ctx.fillStyle = fgColor;
      lines.forEach((line, li) => {
        const y = baseY + li * lineH;
        ctx.strokeText(line, w / 2, y);
        ctx.fillText(line, w / 2, y);
      });
    }
    ctx.restore();
  }

  function renderLiveFrame() {
    const canvas = $("#edit-live-canvas");
    const p = edit.project;
    if (!canvas || !p || !(p.items || []).length) {
      if (canvas) canvas.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }
    const { w, h } = syncLiveCanvasSize(p);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const st = p.settings || {};
    const act = findActivePlaybackState(p, editLive.t);
    ctx.fillStyle = st.split_bg || "#0b0d14";
    ctx.fillRect(0, 0, w, h);

    if (act.curr && act.prev && act.u > 0) {
      const bufA = getLiveBuffer("bufA", w, h);
      const bufB = getLiveBuffer("bufB", w, h);
      const ctxA = bufA.getContext("2d");
      const ctxB = bufB.getContext("2d");
      const localA = Math.max(0, editLive.t - Number(act.prev.start_sec || 0));
      const localB = Math.max(0, editLive.t - Number(act.curr.start_sec || 0));
      renderClipSlotToCtx(ctxA, act.prev, localA, w, h, st);
      renderClipSlotToCtx(ctxB, act.curr, localB, w, h, st);
      const tr = String((act.curr.effects && act.curr.effects.transition) || "fade");
      compositeTransition(ctx, bufA, bufB, tr, act.u, w, h);
    } else if (act.curr) {
      const localT = Math.max(0, editLive.t - Number(act.curr.start_sec || 0));
      renderClipSlotToCtx(ctx, act.curr, localT, w, h, st);
      if (act.idx === 0) {
        const eff0 = act.curr.effects || {};
        const tr0 = String(eff0.transition || "none");
        const trSec = Number(eff0.transition_sec || 0.45);
        if (["fade", "fadeblack", "fadewhite"].includes(tr0) && trSec > 0.05 && localT < trSec) {
          ctx.save();
          ctx.fillStyle = tr0 === "fadewhite" ? "#ffffff" : "#000000";
          ctx.globalAlpha = clampNum(1 - localT / trSec, 0, 1);
          ctx.fillRect(0, 0, w, h);
          ctx.restore();
        }
      }
    }

    drawLiveOverlays(ctx, p, editLive.t, w, h);
    drawLiveSubtitles(ctx, p, editLive.t, w, h);

    const badge = $("#edit-live-badge");
    if (badge) {
      if (act.curr) {
        const trLabel = act.prev ? ` · ${act.curr.effects.transition}` : "";
        badge.textContent = `${act.idx + 1}/${p.items.length} · ${w}×${h}${trLabel}`;
        badge.classList.remove("hidden");
      } else {
        badge.classList.add("hidden");
      }
    }
  }

  function pauseAllPoolMedia() {
    for (const entry of editLive.videoPool.values()) {
      if (entry.el && !entry.el.paused) entry.el.pause();
    }
    if (editLive.musicAudio && !editLive.musicAudio.paused) editLive.musicAudio.pause();
    for (const a of editLive.voAudios.values()) {
      if (!a.paused) a.pause();
    }
  }

  function syncMediaAtTime(t, isPlaying) {
    const p = edit.project;
    if (!p || !(p.items || []).length) {
      pauseAllPoolMedia();
      return;
    }
    const items = p.items;
    const act = findActivePlaybackState(p, t);
    const mus = p.music;
    const musicOnly = mus && (mus.audio_mode || "music") === "music";
    const activeEntries = new Map();

    const registerSlot = (item, weight) => {
      if (!item) return;
      const eff = item.effects || {};
      const panels = eff.panels || [];
      const specs = panels.length ? [item, ...panels.slice(0, 2)] : [item];
      const localT = Math.max(0, t - Number(item.start_sec || 0));
      specs.forEach((sp, k) => {
        if (sp.media_type !== "video") return;
        const pEff = k === 0 ? eff : sp;
        const slotKey = `${item.id}_p${k}_${sp.media_id}`;
        const entry = getVideoEntry(slotKey, sp);
        if (!entry.el || entry.failed) return;
        const speed = clampNum(Number(pEff.speed != null ? pEff.speed : 1), 0.25, 4);
        const reverse = k === 0 && !panels.length && Boolean(eff.reverse) && Number(item.length_sec || 0) <= 15;
        const rawNeed = reverse
          ? Number(sp.out_sec || 0) - 0.04 - localT * speed
          : Number(sp.in_sec || 0) + localT * speed;
        const maxDur = sp.duration_sec ? Number(sp.duration_sec) - 0.02 : 1e9;
        const expectedSrc = clampNum(rawNeed, 0, Math.max(0, maxDur));
        const muted = musicOnly || Boolean(pEff.muted) || (k > 0 && pEff.muted !== false);
        const len = Number(item.length_sec || 0);
        const fIn = Number((k === 0 && eff.audio_fade_in) || 0);
        const fOut = Number((k === 0 && eff.audio_fade_out) || 0);
        let env = fIn > 0 ? clampNum(localT / fIn, 0, 1) : 1;
        if (fOut > 0) env *= clampNum((len - localT) / fOut, 0, 1);
        const vol = muted || reverse ? 0 : clampNum(Number(pEff.volume != null ? pEff.volume : 1) * weight * env, 0, 1);
        activeEntries.set(slotKey, { entry, expectedSrc, speed, vol, reverse });
      });
    };

    if (act.prev && act.u > 0) {
      registerSlot(act.prev, 1 - act.u);
      registerSlot(act.curr, act.u);
    } else if (act.curr) {
      registerSlot(act.curr, 1);
    }

    // Přednačíst následující klip 1.5 s před střihem
    if (act.idx >= 0 && act.idx + 1 < items.length) {
      const nxt = items[act.idx + 1];
      if (Number(nxt.start_sec || 0) - t <= 1.5) {
        if (nxt.media_type === "video") getVideoEntry(`${nxt.id}_p0_${nxt.media_id}`, nxt);
        else getPhotoMedia(nxt);
      }
    }

    for (const [key, entry] of editLive.videoPool.entries()) {
      const el = entry.el;
      if (!el || entry.failed) continue;
      const specAct = activeEntries.get(key);
      if (!specAct) {
        if (!el.paused) el.pause();
        continue;
      }
      entry.desiredTime = specAct.expectedSrc;
      try { el.playbackRate = specAct.speed; } catch (_) {}
      el.muted = specAct.vol <= 0.001;
      el.volume = specAct.vol;
      if (specAct.reverse) {
        // Prohlížeč pozpátku nepřehrává: obraz se dohledává po snímcích (ve finálním MP4 je plynulý i se zvukem)
        if (!el.paused) el.pause();
        if (!el.seeking && el.readyState >= 1 && Math.abs(el.currentTime - specAct.expectedSrc) > 0.035) {
          try { el.currentTime = specAct.expectedSrc; } catch (_) {}
        }
      } else if (isPlaying) {
        if (!el.seeking && el.readyState >= 1 && Math.abs(el.currentTime - specAct.expectedSrc) > 0.25) {
          try { el.currentTime = specAct.expectedSrc; } catch (_) {}
        }
        if (el.paused && el.readyState >= 2) {
          el.play().catch(() => {});
        }
      } else {
        if (!el.paused) el.pause();
        if (!el.seeking && el.readyState >= 1 && Math.abs(el.currentTime - specAct.expectedSrc) > 0.035) {
          try { el.currentTime = specAct.expectedSrc; } catch (_) {}
        }
      }
    }

    if (!isPlaying) {
      if (editLive.musicAudio && !editLive.musicAudio.paused) editLive.musicAudio.pause();
      for (const a of editLive.voAudios.values()) if (!a.paused) a.pause();
      return;
    }

    // Dabing + auto-ducking hudby
    let anyVoActive = false;
    (p.voiceovers || []).forEach((vo) => {
      const voStart = Number(vo.start_sec || 0);
      const voIn = Number(vo.in_sec || 0);
      const voLen = vo.out_sec != null ? Math.max(0.1, Number(vo.out_sec) - voIn) : (Number(vo.duration_sec || 0) || 1e9);
      const active = t >= voStart && t < voStart + voLen;
      const a = ensureVoAudio(vo, p.id);
      if (active) {
        anyVoActive = true;
        const targetPos = voIn + (t - voStart);
        a.volume = clampNum(Number(vo.volume != null ? vo.volume : 1.15), 0, 1);
        if (a.readyState >= 1 && !a.seeking && Math.abs(a.currentTime - targetPos) > 0.25) {
          try { a.currentTime = targetPos; } catch (_) {}
        }
        if (a.paused && a.readyState >= 2) a.play().catch(() => {});
      } else if (!a.paused) {
        a.pause();
      }
    });

    if (mus && editLive.musicAudio && (mus.audio_mode || "music") !== "original") {
      const ma = editLive.musicAudio;
      const offset = Number(mus.offset_sec || 0);
      const dur = Number(mus.analysis && mus.analysis.duration) || ma.duration || 1e9;
      let targetPos = Math.max(0, offset + t);
      if (targetPos >= dur && (p.settings || {}).music_loop !== false) targetPos = (targetPos - dur) % dur;
      if (targetPos < dur) {
        const duckDb = Number((p.settings || {}).music_ducking_db != null ? p.settings.music_ducking_db : -12);
        const duck = anyVoActive ? Math.pow(10, duckDb / 20) : 1.0;
        const foSec = Number((p.settings || {}).fade_out_sec || 0);
        const tail = foSec > 0 ? clampNum((Number(p.total_sec || 0) - t) / foSec, 0, 1) : 1;
        ma.volume = clampNum(Number(mus.volume != null ? mus.volume : 1) * duck * tail, 0, 1);
        if (ma.readyState >= 1 && !ma.seeking && Math.abs(ma.currentTime - targetPos) > 0.25) {
          try { ma.currentTime = targetPos; } catch (_) {}
        }
        if (ma.paused && ma.readyState >= 2) ma.play().catch(() => {});
      } else if (!ma.paused) {
        ma.pause();
      }
    } else if (editLive.musicAudio && !editLive.musicAudio.paused) {
      editLive.musicAudio.pause();
    }
  }

  function updateLiveTransportUI() {
    const p = edit.project;
    const total = Number((p && p.total_sec) || 0);
    const items = (p && p.items) || [];
    const tcEl = $("#edit-live-tc");
    if (tcEl) tcEl.textContent = `${fmtTc(editLive.t, true)} / ${fmtTc(total, true)}`;
    const scrub = $("#edit-scrubber");
    if (scrub && !editLive.scrubbing) {
      scrub.disabled = !items.length;
      scrub.value = total > 0 ? String(Math.round(clampNum(editLive.t / total, 0, 1) * 1000)) : "0";
    }
    const ph = $("#tl-playhead");
    if (ph) {
      const pct = total > 0 ? clampNum((editLive.t / total) * 100, 0, 100) : 0;
      ph.style.left = `${pct}%`;
    }
    if ((edit.tlZoom || 1) > 1 && editLive.playing) scrollTimelineToPlayhead();
    const act = findActivePlaybackState(p, editLive.t);
    if (edit.playIdx !== act.idx) {
      edit.playIdx = act.idx;
      $$("#edit-list .edit-item").forEach((el, i) => el.classList.toggle("playing", i === act.idx));
      $$(".tl-block.clip").forEach((el, i) => el.classList.toggle("playing", i === act.idx));
    }
    const np = $("#edit-now-playing");
    if (np) {
      if (act.curr) {
        const it = act.curr;
        const panels = (it.effects && it.effects.panels) || [];
        np.textContent =
          `${act.idx + 1}/${items.length} · ${panels.length ? `[${panels.length + 1}× vedle sebe] ` : ""}${it.filename}` +
          `${it.media_type === "video" ? ` · ${fmtTc(it.in_sec, true)} – ${fmtTc(it.out_sec, true)}` : ""}`;
      } else {
        np.textContent = "Vyberte záběr, nebo přehrajte celý sestřih za sebou.";
      }
    }
  }

  function updateLoopBtnUI() {
    const btn = $("#edit-loop-clip");
    if (!btn) return;
    btn.classList.toggle("active", Boolean(editLive.loopSelected));
    btn.setAttribute("aria-pressed", editLive.loopSelected ? "true" : "false");
  }

  function stopEditPlayback() {
    edit.playAll = false;
    editLive.playing = false;
    if (editLive.rafId != null) {
      cancelAnimationFrame(editLive.rafId);
      editLive.rafId = null;
    }
    clearTimeout(edit.stillTimer);
    pauseAllPoolMedia();
    const playBtn = $("#edit-play-all");
    if (playBtn) playBtn.innerHTML = `${icon("play")}Přehrát`;
    updateLiveTransportUI();
  }

  function seekEditTime(sec, opts = {}) {
    const p = edit.project;
    const total = Number((p && p.total_sec) || 0);
    editLive.t = clampNum(Number(sec) || 0, 0, Math.max(0, total));
    syncMediaAtTime(editLive.t, editLive.playing);
    updateLiveTransportUI();
    if (opts.redraw !== false) renderLiveFrame();
  }

  function startEditPlayback(fromSec = null, opts = {}) {
    const p = edit.project;
    const items = (p && p.items) || [];
    if (!items.length) return;
    if (opts.loopSelected != null) {
      editLive.loopSelected = Boolean(opts.loopSelected);
      updateLoopBtnUI();
    }
    const musAudio = $("#edit-music-audio");
    if (musAudio && !musAudio.paused) musAudio.pause();
    const total = Math.max(0.05, Number(p.total_sec || 0));
    if (fromSec != null) {
      editLive.t = clampNum(Number(fromSec) || 0, 0, total);
    } else if (editLive.t >= total - 0.04) {
      editLive.t = 0;
    }
    if (editLive.loopSelected) {
      const sel = items.find((x) => x.id === edit.selectedItemId) || findActivePlaybackState(p, editLive.t).curr || items[0];
      if (sel) {
        edit.selectedItemId = sel.id;
        const cStart = Number(sel.start_sec || 0);
        const cEnd = Number(sel.end_sec != null ? sel.end_sec : cStart + Number(sel.length_sec || 0));
        if (editLive.t < cStart || editLive.t >= cEnd - 0.02) editLive.t = cStart;
      }
    }
    if (editLive.rafId != null) cancelAnimationFrame(editLive.rafId);
    editLive.playing = true;
    edit.playAll = !editLive.loopSelected;
    editLive.lastPerf = performance.now();
    const playBtn = $("#edit-play-all");
    if (playBtn) playBtn.innerHTML = `${icon("stop")}Zastavit`;

    syncMediaAtTime(editLive.t, true);
    renderLiveFrame();
    updateLiveTransportUI();

    const tick = (now) => {
      if (!editLive.playing) return;
      const dt = clampNum((now - editLive.lastPerf) / 1000, 0, 0.1);
      editLive.lastPerf = now;
      const proj = edit.project;
      const projItems = (proj && proj.items) || [];
      const projTotal = Number((proj && proj.total_sec) || 0);
      if (!projItems.length || projTotal <= 0) {
        stopEditPlayback();
        return;
      }
      editLive.t += dt;
      if (editLive.loopSelected) {
        const sel = projItems.find((x) => x.id === edit.selectedItemId) || projItems[0];
        const cStart = Number(sel.start_sec || 0);
        const cLen = Math.max(0.1, Number(sel.length_sec || 0.5));
        const cEnd = Number(sel.end_sec != null ? sel.end_sec : cStart + cLen);
        if (editLive.t >= cEnd) {
          editLive.t = cStart + ((editLive.t - cStart) % cLen);
        }
      } else if (editLive.t >= projTotal) {
        editLive.t = projTotal;
        syncMediaAtTime(editLive.t, false);
        renderLiveFrame();
        stopEditPlayback();
        return;
      }
      syncMediaAtTime(editLive.t, true);
      renderLiveFrame();
      updateLiveTransportUI();
      editLive.rafId = requestAnimationFrame(tick);
    };
    editLive.rafId = requestAnimationFrame(tick);
  }

  function playEditItem(idx, all) {
    const items = edit.project ? edit.project.items : [];
    if (idx < 0 || idx >= items.length) {
      stopEditPlayback();
      return;
    }
    const it = items[idx];
    edit.selectedItemId = it.id;
    startEditPlayback(Number(it.start_sec || 0), { loopSelected: !all });
  }

  function refreshLiveSubtitles(p) {
    if (!p || !p.id) {
      editLive.subtitles = [];
      editLive.subSig = "";
      return;
    }
    const st = p.settings || {};
    const srcMode = st.subtitle_source || "auto";
    if (srcMode === "none") {
      editLive.subtitles = [];
      editLive.subSig = `${p.id}:none`;
      return;
    }
    const sig = `${p.id}:${p.updated_at || ""}:${srcMode}`;
    if (editLive.subSig === sig) return;
    editLive.subSig = sig;
    apiJson(`/api/projects/${p.id}/subtitles`)
      .then((res) => {
        if (editLive.subSig !== sig) return;
        editLive.subtitles = Array.isArray(res && res.cues) ? res.cues : [];
        scheduleLiveDraw();
      })
      .catch(() => {});
  }

  function syncLiveAfterProjectUpdate(p) {
    const resSel = $("#edit-preview-res");
    if (resSel && document.activeElement !== resSel) resSel.value = String(editLive.previewRes);
    updateLoopBtnUI();
    if (!p || !(p.items || []).length) {
      if (editLive.playing) stopEditPlayback();
      editLive.t = 0;
      pruneMediaPool(p);
      renderLiveFrame();
      updateLiveTransportUI();
      return;
    }
    const total = Number(p.total_sec || 0);
    if (editLive.t > total) editLive.t = Math.max(0, total);
    pruneMediaPool(p);
    refreshLiveSubtitles(p);
    syncLiveCanvasSize(p);
    syncMediaAtTime(editLive.t, editLive.playing);
    updateLiveTransportUI();
    renderLiveFrame();
  }

  // --- Vyřezání záběrů do složky ---

  function renderCutStatus(st) {
    const box = $("#edit-cut-status");
    const show = st && (st.running || st.finished_at) && (!edit.project || st.project_id === edit.project.id);
    box.classList.toggle("hidden", !show);
    $("#edit-cut-start").disabled = !(edit.project && edit.project.items.length) || (st && st.running);
    if (!show) return;
    const pct = st.total ? Math.round((st.done / st.total) * 100) : 0;
    $("#edit-cut-fill").style.width = `${pct}%`;
    let txt = st.running
      ? `Vyřezávám ${st.done + 1}/${st.total}${st.current ? ` · ${st.current}` : ""}…`
      : `${st.stopped ? "Zastaveno" : "Hotovo"} — ${st.done - (st.errors || []).length} z ${st.total} záběrů v ${st.out_dir}`;
    if ((st.errors || []).length) txt += ` · chyby: ${st.errors.join("; ")}`;
    $("#edit-cut-text").textContent = txt;
    $("#edit-cut-stop").classList.toggle("hidden", !st.running);
    $("#edit-cut-open").classList.toggle("hidden", st.running);
  }

  async function pollCutStatus() {
    clearTimeout(edit.cutTimer);
    try {
      const st = await apiJson("/api/cut/status");
      renderCutStatus(st);
      if (!st.ffmpeg_available) {
        $("#edit-cut-start").disabled = true;
        $("#edit-cut-start").title = "Chybí ffmpeg";
      }
      if (st.running) edit.cutTimer = setTimeout(pollCutStatus, 700);
    } catch (_) {}
  }

  function bindEditEvents() {
    startEditWatch();
    $$("#view-seg .seg-btn").forEach((btn) =>
      btn.addEventListener("click", () => {
        state.search.view = btn.dataset.view;
        runSearch(true);
      })
    );
    const vfMap = { "#vf-duration": "duration", "#vf-orientation": "orientation", "#vf-resolution": "resolution", "#vf-fps": "fps" };
    for (const [sel, key] of Object.entries(vfMap)) {
      $(sel).addEventListener("change", (e) => {
        state.search.vf[key] = e.target.value;
        syncVideoFilterCount();
        runSearch(true);
      });
    }
    $("#lb-in-btn").addEventListener("click", () => markLbPoint("in"));
    $("#lb-out-btn").addEventListener("click", () => markLbPoint("out"));
    $("#lb-add-clip-btn").addEventListener("click", (e) => addLbClip(e.currentTarget));
    $("#lb-similar-btn").addEventListener("click", findSimilarFromLightbox);

    $("#edit-project-select").addEventListener("change", async (e) => {
      stopEditPlayback();
      editLive.t = 0;
      editLive.subtitles = [];
      editLive.subSig = "";
      setActiveProject(Number(e.target.value) || null);
      await loadEdit();
    });
    $("#edit-new").addEventListener("click", async () => {
      const name = prompt("Název nového střihu:", "Nový střih");
      if (name == null) return;
      try {
        const res = await apiJson("/api/projects", { method: "POST", body: JSON.stringify({ name: name.trim() || "Nový střih" }) });
        setActiveProject(res.project.id);
        await loadEdit();
      } catch (e) {
        showToast(e.message, "err");
      }
    });
    $("#edit-rename").addEventListener("click", async () => {
      if (!edit.project) return;
      const name = prompt("Nový název střihu:", edit.project.name);
      if (!name || !name.trim()) return;
      try {
        await apiJson(`/api/projects/${edit.project.id}`, { method: "PATCH", body: JSON.stringify({ name: name.trim() }) });
        await loadEdit();
      } catch (e) {
        showToast(e.message, "err");
      }
    });
    $("#edit-duplicate").addEventListener("click", (e) => withBusy(e.currentTarget, async () => {
      if (!edit.project) return;
      try {
        const res = await apiJson(`/api/projects/${edit.project.id}/duplicate`, { method: "POST" });
        setActiveProject(res.project.id);
        await loadEdit();
        showToast(`Vznikla kopie „${res.project.name}“. Teď upravujete ji, původní střih zůstal.`);
      } catch (err) {
        showToast(err.message, "err");
      }
    }));
    $("#tl-split").addEventListener("click", splitAtPlayhead);
    $("#tl-dup").addEventListener("click", duplicateSelectedClip);
    $("#tl-del").addEventListener("click", removeSelectedClip);
    $("#tl-zoom").addEventListener("input", (e) => {
      edit.tlZoom = Number(e.target.value) || 1;
      if (edit.project) renderTimeline(edit.project);
      applyTimelineZoom(true);
    });
    $("#edit-delete").addEventListener("click", async () => {
      if (!edit.project) return;
      if (!confirm(`Smazat střih „${edit.project.name}“? Originály na disku zůstanou beze změny.`)) return;
      try {
        stopEditPlayback();
        editLive.t = 0;
        editLive.subtitles = [];
        editLive.subSig = "";
        await apiJson(`/api/projects/${edit.project.id}`, { method: "DELETE" });
        setActiveProject(null);
        await loadEdit();
      } catch (e) {
        showToast(e.message, "err");
      }
    });
    for (const id of ["#edit-export-xml", "#edit-export-csv", "#edit-export-srt"]) {
      $(id).addEventListener("click", (e) => {
        if ($(id).classList.contains("disabled")) e.preventDefault();
      });
    }
    $("#edit-play-all").addEventListener("click", () => {
      if (editLive.playing) stopEditPlayback();
      else startEditPlayback();
    });
    $("#edit-loop-clip")?.addEventListener("click", () => {
      editLive.loopSelected = !editLive.loopSelected;
      updateLoopBtnUI();
      if (editLive.loopSelected && edit.project && edit.project.items.length) {
        const items = edit.project.items;
        const sel = items.find((x) => x.id === edit.selectedItemId) || findActivePlaybackState(edit.project, editLive.t).curr || items[0];
        if (sel) {
          edit.selectedItemId = sel.id;
          if (!editLive.playing) startEditPlayback(Number(sel.start_sec || 0), { loopSelected: true });
        }
      } else if (!editLive.loopSelected && editLive.playing) {
        edit.playAll = true;
      }
    });
    $("#edit-live-canvas")?.addEventListener("click", () => {
      if (!edit.project || !(edit.project.items || []).length) return;
      if (editLive.playing) stopEditPlayback();
      else startEditPlayback();
    });
    $("#edit-preview-res")?.addEventListener("change", (e) => {
      const v = Number(e.target.value);
      if ([360, 480, 720].includes(v)) {
        editLive.previewRes = v;
        localStorage.setItem("findex.editPreviewRes", String(v));
        renderLiveFrame();
      }
    });
    const scrubEl = $("#edit-scrubber");
    if (scrubEl) {
      const seekFromSlider = () => {
        const p = edit.project;
        const total = Number((p && p.total_sec) || 0);
        if (!total) return;
        seekEditTime((Number(scrubEl.value) / 1000) * total);
      };
      scrubEl.addEventListener("pointerdown", () => { editLive.scrubbing = true; });
      scrubEl.addEventListener("input", () => { editLive.scrubbing = true; seekFromSlider(); });
      scrubEl.addEventListener("change", () => { editLive.scrubbing = false; seekFromSlider(); });
      window.addEventListener("pointerup", () => { editLive.scrubbing = false; });
    }
    document.addEventListener("keydown", (e) => {
      if (state.tab !== "edit" || e.ctrlKey || e.metaKey || e.altKey) return;
      if (!$("#lightbox-modal").classList.contains("hidden")) return;
      if (document.querySelector(".modal-backdrop:not(.hidden), dialog[open]")) return;
      if (e.target instanceof HTMLElement && e.target.matches("input:not([type=range]):not([type=checkbox]), textarea, select")) return;
      if (!edit.project || !(edit.project.items || []).length) return;
      const onControl = e.target instanceof HTMLElement && e.target.matches("input, button, a, summary");
      const k = e.key.toLowerCase();
      if (k === "s" || k === "d" || e.key === "Delete") {
        e.preventDefault();
        if (e.repeat) return;
        if (k === "s") splitAtPlayhead();
        else if (k === "d") duplicateSelectedClip();
        else removeSelectedClip();
        return;
      }
      if (e.key === "," || e.key === ".") {
        e.preventDefault();
        const frame = 1 / Number((edit.project.settings || {}).fps || 30);
        return seekEditTime(editLive.t + (e.key === "," ? -frame : frame));
      }
      if (onControl) return; // mezerník a šipky patří tlačítku nebo posuvníku
      if (e.key === "Home" || e.key === "End") {
        e.preventDefault();
        return seekEditTime(e.key === "Home" ? 0 : Number(edit.project.total_sec || 0));
      }
      if (e.code === "Space") {
        e.preventDefault();
        if (editLive.playing) stopEditPlayback();
        else startEditPlayback();
      } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        const step = (e.shiftKey ? 1.0 : 0.1) * (e.key === "ArrowLeft" ? -1 : 1);
        seekEditTime(editLive.t + step);
      }
    });
    $("#edit-cut-pick").addEventListener("click", async (e) => {
      await withBusy(e.currentTarget, async () => {
        try {
          const res = await apiJson("/api/config/pick-folder", { method: "POST", body: JSON.stringify({ initial_dir: edit.cutDir }) });
          if (!res.selected) return;
          edit.cutDir = res.path;
          $("#edit-cut-dir").textContent = res.path;
        } catch (err) {
          const typed = prompt("Složka pro vyřezané záběry (celá cesta):", edit.cutDir);
          if (typed) {
            edit.cutDir = typed.trim();
            $("#edit-cut-dir").textContent = edit.cutDir;
          }
        }
      });
    });
    $("#edit-cut-start").addEventListener("click", async (e) => {
      if (!edit.project) return;
      await withBusy(e.currentTarget, async () => {
        try {
          const st = await apiJson(`/api/projects/${edit.project.id}/cut`, {
            method: "POST",
            body: JSON.stringify({ out_dir: edit.cutDir, precise: $("#edit-cut-precise").checked }),
          });
          renderCutStatus(st);
          pollCutStatus();
        } catch (err) {
          showToast(err.message, "err");
        }
      });
    });
    $("#edit-cut-stop").addEventListener("click", async () => renderCutStatus(await apiJson("/api/cut/stop", { method: "POST" })));
    $("#edit-cut-open").addEventListener("click", async () => {
      try {
        await apiJson("/api/cut/open", { method: "POST" });
      } catch (err) {
        showToast(err.message, "err");
      }
    });
  }

  function syncVideoFilterCount() {
    const n = Object.values(state.search.vf).filter(Boolean).length;
    $("#video-filters-count").textContent = n ? `(${n})` : "";
    if (n) $("#video-filters").open = true;
  }

  function bindEvents() {
    // Navigace
    $$(".nav-tab").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
    $("#brand-home").addEventListener("click", () => switchTab("gallery"));

    // Horní akce
    $("#hdd-status-btn").addEventListener("click", openSettingsModal);
    $("#btn-refresh-status").addEventListener("click", async () => {
      await Promise.all([loadStatus(), loadFacets()]);
      showToast("Stav HDD a statistiky aktualizovány");
    });
    $("#btn-export-catalog").addEventListener("click", () => {
      window.location.href = "/api/export/catalog?fmt=txt";
    });

    // Hledání
    $("#search-form").addEventListener("submit", (e) => {
      e.preventDefault();
      state.search.q = $("#search-input").value.trim();
      state.search.smart = true;
      state.search.similar = null;
      runSearch(true);
    });
    $("#search-input").addEventListener("input", () => {
      $("#btn-clear-search").classList.toggle("hidden", !$("#search-input").value);
    });
    $("#btn-clear-search").addEventListener("click", () => {
      $("#search-input").value = "";
      $("#btn-clear-search").classList.add("hidden");
      state.search.q = "";
      runSearch(true);
    });

    $$("#search-mode-toggle .mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.search.mode = btn.dataset.mode;
        $$("#search-mode-toggle .mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
        runSearch(true);
      });
    });

    // Filtry postranního panelu
    $$("#media-type-seg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.search.media_type = btn.dataset.type;
        $$("#media-type-seg .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        runSearch(true);
      });
    });
    const yearSel = $("#filter-year");
    if (yearSel) {
      yearSel.addEventListener("change", (e) => {
        const yr = e.target.value;
        state.search.date_from = yr ? `${yr}-01-01` : "";
        state.search.date_to = yr ? `${yr}-12-31` : "";
        $("#filter-date-from").value = state.search.date_from;
        $("#filter-date-to").value = state.search.date_to;
        runSearch(true);
      });
    }
    $("#filter-date-from").addEventListener("change", (e) => {
      state.search.date_from = e.target.value;
      syncYearSelect();
      runSearch(true);
    });
    $("#filter-date-to").addEventListener("change", (e) => {
      state.search.date_to = e.target.value;
      syncYearSelect();
      runSearch(true);
    });
    $("#filter-time-from").addEventListener("change", (e) => {
      state.search.time_from = e.target.value;
      syncTimePresetChips();
      runSearch(true);
    });
    $("#filter-time-to").addEventListener("change", (e) => {
      state.search.time_to = e.target.value;
      syncTimePresetChips();
      runSearch(true);
    });
    $$("#time-preset-chips .time-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const already =
          state.search.time_from === btn.dataset.from && state.search.time_to === btn.dataset.to;
        state.search.time_from = already ? "" : btn.dataset.from;
        state.search.time_to = already ? "" : btn.dataset.to;
        $("#filter-time-from").value = state.search.time_from;
        $("#filter-time-to").value = state.search.time_to;
        syncTimePresetChips();
        runSearch(true);
      });
    });
    $("#filter-location").addEventListener("change", (e) => {
      state.search.location = e.target.value;
      runSearch(true);
    });
    $("#filter-folder").addEventListener("change", (e) => {
      state.search.folder = e.target.value;
      runSearch(true);
    });
    $("#object-filter-search").addEventListener("input", renderSidebarObjects);
    $("#sort-select").addEventListener("change", (e) => {
      state.search.sort = e.target.value;
      runSearch(true);
    });
    const exportSel = $("#export-results-select");
    if (exportSel) {
      exportSel.addEventListener("change", (e) => {
        const fmt = e.target.value;
        e.target.value = "";
        if (fmt) exportSearchResults(fmt);
      });
    }
    const bulkBtn = $("#btn-bulk-remove-person");
    if (bulkBtn) bulkBtn.addEventListener("click", () => setBulkPersonMode(!bulkPerson.active));
    const bulkTarget = $("#bulk-person-target");
    if (bulkTarget) {
      bulkTarget.addEventListener("change", (e) => {
        bulkPerson.personId = Number(e.target.value) || null;
        bulkPerson.selected.clear();
        bulkPerson.lastIdx = -1;
        syncBulkPersonUi();
      });
    }
    const bulkSelectAll = $("#bulk-person-select-all");
    if (bulkSelectAll) {
      bulkSelectAll.addEventListener("click", () => {
        for (const it of state.search.items) bulkPerson.selected.add(it.id);
        bulkPerson.lastIdx = state.search.items.length - 1;
        syncBulkPersonUi();
      });
    }
    const bulkClear = $("#bulk-person-clear");
    if (bulkClear) {
      bulkClear.addEventListener("click", () => {
        bulkPerson.selected.clear();
        bulkPerson.lastIdx = -1;
        syncBulkPersonUi();
      });
    }
    const bulkApply = $("#bulk-person-apply");
    if (bulkApply) bulkApply.addEventListener("click", (e) => applyBulkPersonRemove(e.currentTarget));
    const bulkCancel = $("#bulk-person-cancel");
    if (bulkCancel) bulkCancel.addEventListener("click", () => setBulkPersonMode(false));

    $("#btn-clear-filters").addEventListener("click", () => {
      state.search.q = "";
      state.search.mode = "all";
      state.search.media_type = "all";
      state.search.date_from = "";
      state.search.date_to = "";
      state.search.time_from = "";
      state.search.time_to = "";
      state.search.location = "";
      state.search.cameras = [];
      state.search.exclude_origins = [];
      localStorage.removeItem("findex-exclude-origins");
      renderSidebarOrigins();
      state.search.folder = "";
      state.search.objects = [];
      state.search.person_ids = [];
      state.search.custom_object_ids = [];
      state.search.source_ids = [];
      state.search.bbox = null;
      state.search.similar = null;
      state.search.vf = { duration: "", orientation: "", resolution: "", fps: "" };
      ["#vf-duration", "#vf-orientation", "#vf-resolution", "#vf-fps"].forEach((sel) => ($(sel).value = ""));
      syncVideoFilterCount();
      Object.assign(state.search, { usable_only: false, best_of_series: false, sound: "", shot_type: "", event_id: null, collection_id: null });
      $("#qf-usable").checked = false;
      $("#qf-best-series").checked = false;
      $("#qf-sound").value = "";
      $("#qf-shot-type").value = "";
      $("#filter-event").value = "";
      $("#filter-collection").value = "";
      syncQualityFilterCount();
      $("#search-input").value = "";
      $("#btn-clear-search").classList.add("hidden");
      if ($("#filter-year")) $("#filter-year").value = "";
      $("#filter-date-from").value = "";
      $("#filter-date-to").value = "";
      $("#filter-time-from").value = "";
      $("#filter-time-to").value = "";
      $("#filter-location").value = "";
      $("#filter-folder").value = "";
      syncTimePresetChips();
      $$("#media-type-seg .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.type === "all"));
      $$("#search-mode-toggle .mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === "all"));
      renderSidebarCameras();
      renderSidebarSources();
      renderSidebarPersons();
      renderSidebarCustomObjects();
      renderSidebarObjects();
      runSearch(true);
    });
    $("#btn-load-more").addEventListener("click", () => loadMoreGallery());
    setupGalleryInfiniteScroll();
    $("#btn-toggle-sidebar").addEventListener("click", () => {
      $("#filter-sidebar").classList.toggle("open");
    });

    // Lightbox ovládání + klávesnice
    $("#lb-close").addEventListener("click", closeLightbox);
    $("#lb-prev").addEventListener("click", () => openLightboxByIndex(state.lightboxIndex - 1));
    $("#lb-next").addEventListener("click", () => openLightboxByIndex(state.lightboxIndex + 1));
    $("#lightbox-modal").addEventListener("click", (e) => {
      if (e.target.id === "lightbox-modal") closeLightbox();
    });
    // Esc a klik mimo okno zavírají i dialogy nastavení, přejmenování a slučování.
    const closeSettingsModal = () => $("#settings-modal").classList.add("hidden");
    const closeRenameModal = () => $("#rename-modal").classList.add("hidden");
    $("#settings-modal").addEventListener("click", (e) => {
      if (e.target.id === "settings-modal") closeSettingsModal();
    });
    $("#rename-modal").addEventListener("click", (e) => {
      if (e.target.id === "rename-modal") closeRenameModal();
    });
    $("#merge-person-modal").addEventListener("click", (e) => {
      if (e.target.id === "merge-person-modal") closeDirectMergeModal();
    });
    $("#person-zoom-modal").addEventListener("click", (e) => {
      if (e.target.id === "person-zoom-modal") closePersonZoomModal();
    });
    document.addEventListener("keydown", (e) => {
      if (!$("#loc-modal").classList.contains("hidden")) {
        if (e.key === "Escape") closeLocationModal();
        return; // šipky patří mapě, ne listování v detailu
      }
      if (e.key === "Escape") {
        if (!$("#person-zoom-modal").classList.contains("hidden")) return closePersonZoomModal();
        if (!$("#merge-person-modal").classList.contains("hidden")) return closeDirectMergeModal();
        if (!$("#index-modal").classList.contains("hidden")) return $("#index-modal").classList.add("hidden");
        if (!$("#rename-modal").classList.contains("hidden")) return closeRenameModal();
        if (!$("#settings-modal").classList.contains("hidden")) return closeSettingsModal();
      }
      if ($("#lightbox-modal").classList.contains("hidden")) {
        if (e.key === "Escape" && bulkPerson.active) setBulkPersonMode(false);
        else if (e.key === "Escape" && album.selecting && $("#album-folder-modal").classList.contains("hidden")) setAlbumSelectMode(false);
        return;
      }
      if (e.key !== "Escape" && e.target instanceof HTMLElement && e.target.matches("input, textarea, select")) return;
      if (e.key === "Escape") {
        if (lbFaceFocus.personId !== null) clearLightboxPersonFocus();
        else closeLightbox();
      }
      else if (e.key === "ArrowLeft" && state.lightboxIndex > 0) openLightboxByIndex(state.lightboxIndex - 1);
      else if (e.key === "ArrowRight" && state.lightboxIndex >= 0 && state.lightboxIndex < state.search.items.length - 1) {
        openLightboxByIndex(state.lightboxIndex + 1);
      }
    });

    // Zvětšený náhled obličeje osoby
    $("#person-zoom-close").addEventListener("click", closePersonZoomModal);
    $("#person-zoom-gallery").addEventListener("click", () => {
      const p = personZoom.person;
      if (!p) return;
      closePersonZoomModal();
      filterByPerson(p.id);
    });
    $("#person-zoom-rename").addEventListener("click", () => {
      const p = personZoom.person;
      if (!p) return;
      closePersonZoomModal();
      openRenameModal(p);
    });
    $("#person-zoom-merge").addEventListener("click", () => {
      const p = personZoom.person;
      if (!p) return;
      closePersonZoomModal();
      openDirectMergeModal(p);
    });
    $("#person-zoom-notface").addEventListener("click", async () => {
      const face = personZoom.faces[personZoom.activeIdx];
      if (!face) return;
      try {
        await markNotFace([face.face_id]);
        personZoom.faces.splice(personZoom.activeIdx, 1);
        personZoom.activeIdx = Math.min(personZoom.activeIdx, Math.max(0, personZoom.faces.length - 1));
        renderPersonZoomActive();
        loadPeople();
      } catch (e) {
        showToast(`Chyba: ${e.message}`, "err");
      }
    });
    $("#person-zoom-allnotface").addEventListener("click", async () => {
      const p = personZoom.person;
      if (!p) return;
      if (!confirm(`Opravdu „${p.name}“ nejsou obličeje? Všechny výřezy této osoby se schovají a Findex se z nich naučí poznávat podobné chyby.`)) return;
      try {
        const r = await apiJson(`/api/persons/${p.id}/not-faces`, { method: "POST" });
        showToast(`Schováno ${r.faces} výřezů — Findex se z nich učí.`);
        closePersonZoomModal();
        loadPeople();
        loadFaceSuspectsBadge();
      } catch (e) {
        showToast(`Chyba: ${e.message}`, "err");
      }
    });
    $("#btn-face-suspects").addEventListener("click", () => openFaceSuspects(true));
    $("#face-suspects-close").addEventListener("click", () => {
      $("#face-suspects-modal").classList.add("hidden");
      loadPeople();
    });
    $("#face-suspects-more").addEventListener("click", () => openFaceSuspects(false));
    $("#face-suspects-confirm").addEventListener("click", confirmAllSuspects);

    $("#person-zoom-open-photo").addEventListener("click", () => {
      const face = personZoom.faces[personZoom.activeIdx];
      if (!face) return;
      closePersonZoomModal();
      openLightboxByMediaId(face.media_id, face.timestamp_sec || 0, [], false);
    });

    // Lidé
    $("#people-search-input").addEventListener("input", renderPeopleGrid);
    $("#toggle-hidden-people").addEventListener("change", loadPeople);
    $("#btn-merge-mode").addEventListener("click", () => {
      state.people.mergeMode = !state.people.mergeMode;
      state.people.mergeSelection = [];
      updateMergeBanner();
      renderPeopleGrid();
    });
    $("#btn-cancel-merge").addEventListener("click", () => {
      state.people.mergeMode = false;
      state.people.mergeSelection = [];
      updateMergeBanner();
      renderPeopleGrid();
    });
    $("#btn-confirm-merge").addEventListener("click", () => {
      const [targetId, ...sourceIds] = state.people.mergeSelection;
      if (!sourceIds.length) return;
      state.people.mergeMode = false;
      state.people.mergeSelection = [];
      updateMergeBanner();
      queueMerge(targetId, sourceIds);
    });
    $("#btn-run-cluster").addEventListener("click", (ev) => withBusy(ev.currentTarget, async () => {
      try {
        const res = await apiJson("/api/persons/cluster", {
          method: "POST",
          body: JSON.stringify({}),
        });
        showToast(`Shlukování hotovo: +${res.new_persons} nových osob, celkem ${res.total_persons}`);
        await Promise.all([loadPeople(), loadFacets(), loadStatus()]);
      } catch (e) {
        showToast(e.message, "err");
      }
    }));

    // Přímý modal sloučení osoby
    $("#merge-person-close").addEventListener("click", closeDirectMergeModal);
    $("#merge-person-cancel").addEventListener("click", closeDirectMergeModal);
    $("#merge-target-search").addEventListener("input", renderDirectMergeTargets);
    $("#merge-person-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const dm = state.people.directMerge;
      if (!dm.source || !dm.targetId) return;
      const newName = ($("#merge-result-name").value || "").trim() || null;
      closeDirectMergeModal();
      queueMerge(dm.targetId, [dm.source.id], newName);
    });

    // Rename modal (při shodě se jménem jiné osoby nabídne rovnou sloučení do jedné)
    const closeRename = () => $("#rename-modal").classList.add("hidden");
    $("#rename-close").addEventListener("click", closeRename);
    $("#rename-cancel").addEventListener("click", closeRename);
    $("#rename-person-input").addEventListener("input", updateRenameMergeHint);
    $("#rename-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const pid = resolvePersonId(Number($("#rename-person-id").value));
      const name = $("#rename-person-input").value.trim();
      if (!name) return;
      const existing = findExistingPersonByName(name, pid);
      closeRename();
      if (existing) {
        queueMerge(existing.id, [pid]);
        return;
      }
      const rename = (p) => (p.id === pid ? { ...p, name, is_named: true } : p);
      state.people.items = state.people.items.map(rename);
      state.people.suggestions = (state.people.suggestions || []).map((p) => ({ ...p, target: rename(p.target), source: rename(p.source) }));
      queuePeopleChange(`/api/persons/${pid}`, { method: "PATCH", body: JSON.stringify({ name }) }, "Přejmenování se nepovedlo",
        () => showToast(`Osoba přejmenována na „${name}“`));
    });

    // Duplicity
    $("#dup-level-filter").addEventListener("change", loadDuplicates);
    $("#btn-export-diag").addEventListener("click", (ev) => withBusy(ev.currentTarget, exportDiagnostics));
    $("#btn-hl-check").addEventListener("click", (ev) => startLinkAnalysis(ev.currentTarget));
    $("#hl-result").addEventListener("click", (ev) => { const b = ev.target.closest("#btn-hl-link"); if (b) confirmLink(b); });
    $("#btn-hl-stop").addEventListener("click", (ev) => withBusy(ev.currentTarget, async () => {
      try { await apiJson("/api/duplicates/link/stop", { method: "POST" }); } catch (_) {}
      pollLink();
    }));
    pollLink(); // slučování mohlo běžet už před otevřením stránky
    $("#btn-export-dup-csv").addEventListener("click", () => {
      window.location.href = "/api/duplicates/export?fmt=csv";
    });
    $("#btn-export-dup-txt").addEventListener("click", () => {
      window.location.href = "/api/duplicates/export?fmt=txt";
    });
    $("#btn-scan-dups").addEventListener("click", (ev) => withBusy(ev.currentTarget, async () => {
      try {
        const res = await apiJson("/api/duplicates/scan", {
          method: "POST",
          body: JSON.stringify({ verify_hash: true }),
        });
        showToast(`Detekce dokončena: ${res.summary.group_count} skupin (${res.summary.wasted_human} navíc)`);
        state.hardlink = null; // skupiny mají nová ID, štítky by neseděly
        await Promise.all([loadDuplicates(), loadStatus()]);
      } catch (e) {
        showToast(e.message, "err");
      }
    }));

    // Nastavení HDD modal
    const closeSettings = () => $("#settings-modal").classList.add("hidden");
    $("#settings-close").addEventListener("click", closeSettings);
    $("#settings-cancel").addEventListener("click", closeSettings);
    $("#btn-pick-folder").addEventListener("click", (e) => pickSourceFolder(e.currentTarget));
    $("#src-new-cancel").addEventListener("click", closeNewSource);
    $("#src-new").addEventListener("submit", (e) => {
      e.preventDefault();
      const p = srcUi.picked;
      if (!p) return;
      addSource(
        { root: p.path, alias: $("#src-new-alias").value.trim(), volume_label: p.volume_label || "", subpath: p.subpath || "" },
        $("#src-new-save")
      );
    });
    $("#src-manual").addEventListener("submit", (e) => {
      e.preventDefault();
      addSource(
        {
          root: $("#src-manual-root").value.trim(),
          alias: $("#src-manual-alias").value.trim(),
          volume_label: $("#src-manual-label").value.trim(),
          subpath: $("#src-manual-subpath").value.trim(),
        },
        e.submitter
      );
    });
    $("#settings-index").addEventListener("click", () => {
      $("#settings-modal").classList.add("hidden");
      openIndexModal();
    });

    // Indexace
    const closeIndexModal = () => $("#index-modal").classList.add("hidden");
    $("#btn-open-index").addEventListener("click", openIndexModal);
    $("#btn-empty-index").addEventListener("click", openIndexModal);
    $("#btn-empty-pick").addEventListener("click", openSettingsModal);
    $("#index-close").addEventListener("click", closeIndexModal);
    $("#index-cancel").addEventListener("click", closeIndexModal);
    $("#accel-refresh").addEventListener("click", () => loadHardware(true));
    $("#accel-repair").addEventListener("click", (e) => repairGpu(e.currentTarget));
    $("#ai-toggle").addEventListener("click", (e) => toggleAiJob(e.currentTarget));
    const anToggle = $("#analysis-toggle");
    if (anToggle) anToggle.addEventListener("click", (e) => toggleAnalysisJob(e.currentTarget));
    $("#geo-run").addEventListener("click", (e) => toggleGeoJob(e.currentTarget));
    $("#missing-check").addEventListener("click", () => checkMissing(true));
    $("#missing-remove").addEventListener("click", removeMissing);
    $("#geo-track-file").addEventListener("change", (e) => uploadGeoTrack(e.currentTarget));

    // Ruční poloha
    $("#loc-close").addEventListener("click", closeLocationModal);
    $("#loc-cancel").addEventListener("click", closeLocationModal);
    $("#loc-clear").addEventListener("click", () => saveLocation(true));
    $("#loc-form").addEventListener("submit", (e) => {
      e.preventDefault();
      if (locUi.latlon) saveLocation(false);
    });
    $("#loc-coords").addEventListener("input", (e) => {
      const c = parseCoords(e.currentTarget.value);
      if (c) setLocPoint(c[0], c[1], { pan: true, updateInput: false });
      else $("#loc-save").disabled = true;
    });

    // Mapa
    $$("#map-layer-seg .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        mapUi.layer = b.dataset.layer;
        localStorage.setItem("findex-map-layer", mapUi.layer);
        applyMapLayer();
      })
    );
    $("#map-base").addEventListener("change", (e) => setBasemap(e.target.value));
    $("#map-fit").addEventListener("click", () => {
      mapUi.year = "";
      $("#map-year").value = "";
      $("#map-place").value = "";
      applyMapYear(true);
    });
    $("#map-year").addEventListener("change", (e) => {
      mapUi.year = e.target.value;
      applyMapYear(true);
    });
    const foreignBtn = $("#map-foreign");
    const syncForeignBtn = () => {
      foreignBtn.setAttribute("aria-pressed", String(mapUi.showForeign));
      foreignBtn.classList.toggle("active", mapUi.showForeign);
    };
    syncForeignBtn();
    foreignBtn.addEventListener("click", () => {
      mapUi.showForeign = !mapUi.showForeign;
      try {
        localStorage.setItem("findex-map-foreign", mapUi.showForeign ? "1" : "0");
      } catch (_) {}
      syncForeignBtn();
      fillMapYears();
      applyMapYear(false);
      if (!hasGalleryFilters()) setNavCount("#nav-map-count", mapBasePoints().length);
      $("#map-empty").classList.toggle("hidden", mapUi.points.length > 0);
    });
    $("#map-route").addEventListener("click", () => {
      mapUi.route = !mapUi.route;
      renderMapRoute();
    });
    $("#map-place").addEventListener("input", (e) => goToMapPlace(e.target.value, true)); // výběr z našeptávače
    $("#map-place").addEventListener("keydown", (e) => {
      if (e.key === "Enter") goToMapPlace(e.target.value, false);
    });
    $("#map-more").addEventListener("click", renderMapGrid);
    $("#map-to-gallery").addEventListener("click", mapAreaToGallery);
    $("#map-cluster-clear")?.addEventListener("click", clearClusterSelection);
    $("#index-modal").addEventListener("click", (e) => {
      if (e.target.id === "index-modal") closeIndexModal();
    });
    $("#index-change-archive").addEventListener("click", () => {
      closeIndexModal();
      openSettingsModal();
    });
    $("#index-start").addEventListener("click", (e) => startIndexing(e.currentTarget));
    $("#index-stop").addEventListener("click", async () => {
      try {
        renderIndexStatus(await apiJson("/api/index/stop", { method: "POST" }));
      } catch (e) {
        showToast(e.message, "err");
      }
    });
  }

  // ==========================================================================
  // Střih s AI: kvalita záběrů, zvuky, akce, alba, uložená hledání,
  // hudba a střih do rytmu, náhled MP4, historie (Ctrl+Z / Ctrl+Y)
  // ==========================================================================

  const scope = { events: [], dismissedEvents: [], collections: [], saved: [], sounds: [], previewTimer: null, lastPreview: null };

  function plural(n, one, few, many) {
    return `${n} ${n === 1 ? one : n >= 2 && n <= 4 ? few : many}`;
  }

  async function loadScopes() {
    const [ev, disEv, col, saved, vocab] = await Promise.all([
      apiJson("/api/events?limit=5000").catch(() => ({ events: [] })),
      apiJson("/api/events/dismissed?limit=500").catch(() => ({ events: [] })),
      apiJson("/api/collections").catch(() => ({ collections: [] })),
      apiJson("/api/saved-searches").catch(() => ({ searches: [] })),
      scope.sounds.length ? Promise.resolve(null) : apiJson("/api/analysis/vocabulary").catch(() => null),
    ]);
    scope.events = ev.events || [];
    scope.dismissedEvents = disEv.events || [];
    scope.collections = col.collections || [];
    scope.saved = saved.searches || [];
    if (vocab) scope.sounds = vocab.sounds || [];
    $("#qf-sound-list").innerHTML = scope.sounds.map((x) => `<option value="${escHtml(x)}"></option>`).join("");
    const evSel = $("#filter-event");
    evSel.innerHTML = '<option value="">Všechny akce</option>' +
      scope.events.map((e) => `<option value="${e.id}">${escHtml(e.name)} (${e.media_count})</option>`).join("");
    evSel.value = state.search.event_id ? String(state.search.event_id) : "";
    const colSel = $("#filter-collection");
    colSel.innerHTML = '<option value="">Bez alba</option>' +
      scope.collections.map((c) => `<option value="${c.id}">${escHtml(c.name)} (${c.item_count})</option>`).join("");
    colSel.value = state.search.collection_id ? String(state.search.collection_id) : "";
    $("#filter-scope-group").classList.toggle("hidden", !scope.events.length && !scope.collections.length);
    const ss = $("#saved-search-select");
    ss.innerHTML = '<option value="">Uložená hledání…</option>' +
      scope.saved.map((x) => `<option value="${x.id}">${escHtml(x.name)}</option>`).join("");
    ss.classList.toggle("hidden", !scope.saved.length);
    setNavCount("#nav-collections-count", String(scope.collections.length + scope.events.length));
    refreshAlbumTargetSelect();
    if (album.selecting) syncAlbumUi();
  }

  function syncQualityFilterCount() {
    const n = [state.search.usable_only, state.search.best_of_series, state.search.sound, state.search.shot_type].filter(Boolean).length;
    $("#quality-filters-count").textContent = n ? `(${n})` : "";
    if (n) $("#quality-filters").open = true;
  }

  /** Odznak kvality na kartě: vady záběru (rozmazané, roztřesené…) nebo „TOP“ u velmi dobrých. */
  function qualityBadge(item) {
    const q = (item.shot && item.shot.quality) || item.quality;
    if (!q || q.score == null) return "";
    const flags = (q.flag_labels || []).filter((f) => f !== "bez pohybu");
    if (!q.usable || flags.length) {
      const txt = flags.length ? flags.join(", ") : "slabší kvalita";
      return `<span class="badge-q bad" title="Kvalita ${Math.round(q.score * 100)} % · ${escHtml(txt)}">${escHtml(flags[0] || "slabší")}</span>`;
    }
    const type = item.quality && item.quality.shot_type ? ` · ${item.quality.shot_type}` : "";
    return q.score >= 0.8 ? `<span class="badge-q good" title="Ostré, stabilní a dobře exponované${escHtml(type)}">${icon("check")}</span>` : "";
  }

  // --- Lightbox: kvalita, nejlepší momenty, zvuky, akce a alba ---

  function renderLightboxAnalysis(d) {
    const sec = $("#lb-analysis-section");
    const an = d.analysis;
    const isVideo = d.media_type === "video";
    const scopeBits = [];
    if (d.event) scopeBits.push(`<button type="button" class="mini-tag scope-chip" data-event="${d.event.id}">${icon("calendar")}${escHtml(d.event.name)}</button>`);
    const seenCols = new Set();
    for (const c of d.collections || []) {
      if (seenCols.has(c.collection_id)) continue;
      seenCols.add(c.collection_id);
      scopeBits.push(`<button type="button" class="mini-tag scope-chip" data-collection="${c.collection_id}">${icon("star")}${escHtml(c.name)}</button>`);
    }
    $("#lb-scope").innerHTML = scopeBits.join("");
    $$("#lb-scope [data-event]").forEach((b) => (b.onclick = () => applyScope({ event_id: Number(b.dataset.event) })));
    $$("#lb-scope [data-collection]").forEach((b) => (b.onclick = () => applyScope({ collection_id: Number(b.dataset.collection) })));
    sec.classList.toggle("hidden", !an && !scopeBits.length && !d.hdd_connected);
    $("#lb-analyze-now").classList.toggle("hidden", !d.hdd_connected);
    const qEl = $("#lb-quality");
    if (!an) {
      qEl.innerHTML = `<p class="muted-xs">${d.hdd_connected ? "Ještě neanalyzováno — proběhne samo na pozadí po indexaci." : "Analýza potřebuje připojený disk."}</p>`;
      $("#lb-highlights-wrap").classList.add("hidden");
      $("#lb-sounds-wrap").classList.add("hidden");
      return;
    }
    const pct = (v) => (v == null ? "–" : `${Math.round(v * 100)} %`);
    const bar = (label, v) => `<div class="q-row"><span>${label}</span><span class="q-bar"><span style="width:${Math.round((v || 0) * 100)}%"></span></span><span class="q-val">${pct(v)}</span></div>`;
    qEl.innerHTML = `
      <div class="q-head">
        <strong class="${an.usable ? "q-ok" : "q-bad"}">${an.usable ? "Použitelné" : "Slabší kvalita"} · ${pct(an.quality)}</strong>
        ${an.shot_type ? `<span class="mini-tag">${escHtml(an.shot_type)}</span>` : ""}
        ${(an.flag_labels || []).map((f) => `<span class="mini-tag warn">${escHtml(f)}</span>`).join("")}
      </div>
      ${bar("Ostrost", an.sharpness)}${bar("Expozice", an.exposure)}${isVideo ? bar("Stabilita", an.stability) + bar("Děj", an.activity) : ""}`;
    const hl = an.highlights || [];
    $("#lb-highlights-wrap").classList.toggle("hidden", !isVideo || !hl.length);
    const hlEl = $("#lb-highlights");
    hlEl.innerHTML = "";
    hl.forEach((h) => {
      const li = document.createElement("li");
      li.className = "lb-ai-row";
      li.innerHTML = `<button type="button" class="lb-ai-time">${fmtTc(h.in_sec)}–${fmtTc(h.out_sec)}</button>
        <span>${escHtml(h.reason)}</span>
        <button type="button" class="icon-btn btn-xs" data-hl-mid="${d.id}" data-hl-in="${h.in_sec}" data-hl-out="${h.out_sec}" title="Přidat tento moment do střihu">${icon("plus")}</button>`;
      li.querySelector(".lb-ai-time").onclick = () => {
        lbClip.in = h.in_sec;
        lbClip.out = h.out_sec;
        updateLbRange();
        seekLightbox(h.in_sec);
      };
      li.querySelector(".icon-btn").onclick = (e) => addToEdit(
        [{ media_id: d.id, in_sec: h.in_sec, out_sec: h.out_sec }],
        e.currentTarget,
        { skipExisting: true, mediaTypes: ["video"] }
      );
      hlEl.appendChild(li);
    });
    syncLightboxEditState();
    const snd = an.sounds || [];
    $("#lb-sounds-wrap").classList.toggle("hidden", !snd.length);
    $("#lb-sounds").innerHTML = "";
    snd.slice(0, 30).forEach((x) => {
      const li = document.createElement("li");
      li.className = "lb-ai-row";
      li.innerHTML = `<button type="button" class="lb-ai-time">${fmtTc(x.start_sec)}</button><span>${escHtml(x.labels.join(", "))}</span>`;
      li.querySelector("button").onclick = () => seekLightbox(x.start_sec);
      $("#lb-sounds").appendChild(li);
    });
  }

  function applyScope(sc) {
    state.search.event_id = sc.event_id || null;
    state.search.collection_id = sc.collection_id || null;
    $("#filter-event").value = state.search.event_id ? String(state.search.event_id) : "";
    $("#filter-collection").value = state.search.collection_id ? String(state.search.collection_id) : "";
    if (sc.collection_id) state.search.view = "shots";
    closeLightbox();
    switchTab("gallery");
    runSearch(true);
  }

  async function addLbToCollection(btn) {
    const d = lbClip.detail;
    if (!d) return;
    const names = scope.collections.map((c) => c.name);
    const target = albumById(album.targetId);
    const def = (target && target.name) || localStorage.getItem("findex.lastCollection") || names[0] || "Oblíbené";
    const name = prompt(`Do kterého alba?${names.length ? "\nExistující: " + names.join(", ") : ""}`, def);
    if (!name || !name.trim()) return;
    let tIn = null;
    let tOut = null;
    if (d.media_type === "video") {
      const v = $("#lb-video-player");
      tIn = lbClip.in != null ? lbClip.in : v ? Math.max(0, v.currentTime - 1) : 0;
      tOut = lbClip.out != null ? lbClip.out : tIn + 5;
      if (d.duration_sec) tOut = Math.min(Number(d.duration_sec), tOut);
    }
    try {
      let col = scope.collections.find((c) => c.name.toLowerCase() === name.trim().toLowerCase());
      if (!col) col = (await apiJson("/api/collections", { method: "POST", body: JSON.stringify({ name: name.trim() }) })).collection;
      await apiJson(`/api/collections/${col.id}/items`, {
        method: "POST",
        body: JSON.stringify({ items: [{ media_id: d.id, in_sec: tIn, out_sec: tOut }] }),
      });
      localStorage.setItem("findex.lastCollection", col.name);
      if (col.id === album.targetId) {
        album.members.add(d.id);
        syncAlbumCards();
      }
      showToast(`Uloženo do alba „${col.name}“${tIn != null ? ` (${fmtTc(tIn, true)}–${fmtTc(tOut, true)})` : ""}`);
      if (btn) btn.classList.add("done");
      await loadScopes();
      const det = await apiJson(`/api/media/${d.id}`);
      if (state.lightboxDetail && state.lightboxDetail.id === d.id) renderLightboxAnalysis(det);
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  // --- Záložka Akce & alba ---

  async function loadCollectionsView() {
    await loadScopes();
    renderCollectionsView();
  }

  function renderCollectionsView() {
    const grid = $("#coll-grid");
    grid.innerHTML = "";
    $("#coll-empty").classList.toggle("hidden", scope.collections.length > 0);
    for (const c of scope.collections) {
      const card = document.createElement("article");
      card.className = "coll-card";
      card.innerHTML = `
        <button type="button" class="coll-cover">${c.cover_thumb ? `<img src="${thumbUrl(c.cover_thumb)}" alt="" loading="lazy" />` : icon("star")}</button>
        <div class="coll-body">
          <strong>${escHtml(c.name)}</strong>
          <span class="muted-xs">${plural(c.item_count, "položka", "položky", "položek")}${c.note ? " · " + escHtml(c.note) : ""}</span>
          <div class="coll-actions">
            <button type="button" class="btn-link" data-act="open">Zobrazit</button>
            <button type="button" class="btn-link" data-act="folder" title="Vytvořit skutečnou složku s odkazy nebo kopiemi — např. Media Pool pro DaVinci Resolve">Složka pro DaVinci…</button>
            <button type="button" class="btn-link" data-act="target">${album.targetId === c.id ? "★ Cílové album" : "Přidávat sem"}</button>
            <button type="button" class="btn-link" data-act="edit">Do střihu</button>
            <button type="button" class="btn-link" data-act="rename">Přejmenovat</button>
            <button type="button" class="btn-link danger" data-act="delete">Smazat</button>
          </div>
        </div>`;
      const open = () => applyScope({ collection_id: c.id });
      card.querySelector(".coll-cover").onclick = open;
      card.querySelector('[data-act="open"]').onclick = open;
      card.querySelector('[data-act="folder"]').onclick = () => {
        if (!c.item_count) return showToast("Album je zatím prázdné.");
        openAlbumFolderModal(c);
      };
      card.querySelector('[data-act="target"]').onclick = async () => {
        await setAlbumTarget(c.id);
        showToast(`Hvězdička v Galerii teď přidává do alba „${c.name}“.`);
        renderCollectionsView();
      };
      card.querySelector('[data-act="edit"]').onclick = async (e) => {
        const btn = e.currentTarget;
        const col = (await apiJson(`/api/collections/${c.id}`)).collection;
        addToEdit(
          col.items.map((it) => ({ media_id: it.media_id, in_sec: it.in_sec, out_sec: it.out_sec, note: it.note || "" })),
          btn,
          { skipExisting: true, mediaTypes: col.items.map((it) => it.media_type) }
        );
      };
      card.querySelector('[data-act="rename"]').onclick = async () => {
        const name = prompt("Nový název alba:", c.name);
        if (!name || !name.trim()) return;
        await apiJson(`/api/collections/${c.id}`, { method: "PATCH", body: JSON.stringify({ name: name.trim() }) });
        loadCollectionsView();
      };
      card.querySelector('[data-act="delete"]').onclick = async () => {
        if (!confirm(`Smazat album „${c.name}“? Fotky a videa zůstanou, jen zmizí z alba. Složka v počítači, kterou jste z alba vytvořili, zůstane.`)) return;
        await apiJson(`/api/collections/${c.id}`, { method: "DELETE" });
        if (state.search.collection_id === c.id) state.search.collection_id = null;
        if (album.targetId === c.id) await setAlbumTarget(null);
        loadCollectionsView();
      };
      grid.appendChild(card);
    }
    const sl = $("#saved-list");
    sl.innerHTML = "";
    $("#saved-empty").classList.toggle("hidden", scope.saved.length > 0);
    for (const x of scope.saved) {
      const row = document.createElement("div");
      row.className = "saved-row";
      row.innerHTML = `<button type="button" class="btn-ghost btn-xs">${icon("search")}${escHtml(x.name)}</button>
        <span class="muted-xs">${escHtml(describeSaved(x.params))}</span>
        <button type="button" class="icon-btn btn-xs danger" title="Smazat">${icon("x")}</button>`;
      row.querySelector(".btn-ghost").onclick = () => applySavedSearch(x);
      row.querySelector(".danger").onclick = async () => {
        await apiJson(`/api/saved-searches/${x.id}`, { method: "DELETE" });
        loadCollectionsView();
      };
      sl.appendChild(row);
    }
    renderEventGrid();
  }

  const eventMerge = { active: false, selected: [] };

  function syncEventMergeBanner() {
    const banner = $("#events-merge-banner");
    const modeBtn = $("#btn-events-merge-mode");
    const confirmBtn = $("#btn-events-confirm-merge");
    const statusEl = $("#events-merge-status");
    if (!banner) return;
    banner.classList.toggle("hidden", !eventMerge.active);
    if (modeBtn) modeBtn.classList.toggle("hidden", eventMerge.active);
    const ids = eventMerge.selected;
    if (confirmBtn) confirmBtn.disabled = ids.length < 2;
    if (!statusEl) return;
    if (ids.length === 0) {
      statusEl.textContent = "Vyberte 2 nebo více akcí, které patří k sobě.";
    } else if (ids.length === 1) {
      const first = scope.events.find((e) => e.id === ids[0]);
      statusEl.textContent = `Vybrána 1 akce („${first ? first.name : "#" + ids[0]}“) — vyberte alespoň ještě jednu.`;
    } else {
      const first = scope.events.find((e) => e.id === ids[0]);
      statusEl.textContent = `Vybráno ${ids.length} akcí — sloučí se do „${first ? first.name : "#" + ids[0]}“.`;
    }
  }

  function enterEventMergeMode(initialEventId = null) {
    eventMerge.active = true;
    eventMerge.selected = initialEventId != null ? [Number(initialEventId)] : [];
    const nameInput = $("#events-merge-name");
    if (nameInput) nameInput.value = "";
    syncEventMergeBanner();
    renderEventGrid();
  }

  function exitEventMergeMode() {
    eventMerge.active = false;
    eventMerge.selected = [];
    const nameInput = $("#events-merge-name");
    if (nameInput) nameInput.value = "";
    syncEventMergeBanner();
    renderEventGrid();
  }

  function toggleEventMergeSelect(eventId) {
    const id = Number(eventId);
    const idx = eventMerge.selected.indexOf(id);
    if (idx >= 0) eventMerge.selected.splice(idx, 1);
    else eventMerge.selected.push(id);
    syncEventMergeBanner();
    renderEventGrid();
  }

  async function confirmEventMerge(btn) {
    if (eventMerge.selected.length < 2) return;
    const targetId = eventMerge.selected[0];
    const sourceIds = eventMerge.selected.slice(1);
    const customName = ($("#events-merge-name")?.value || "").trim() || null;
    await withBusy(btn, async () => {
      try {
        const res = await apiJson("/api/events/merge", {
          method: "POST",
          body: JSON.stringify({ target_id: targetId, source_ids: sourceIds, name: customName }),
        });
        const merged = res.event;
        showToast(`Sloučeno ${sourceIds.length + 1} akcí do „${merged ? merged.name : "akce"}“`);
        exitEventMergeMode();
        await Promise.all([loadCollectionsView(), loadScopes()]);
      } catch (err) {
        showToast(err.message, "err");
      }
    });
  }

  async function dismissEventById(eventId, { confirmFirst = false, fromGallery = false } = {}) {
    const id = Number(eventId);
    const ev = scope.events.find((x) => x.id === id);
    if (confirmFirst) {
      const ok = confirm(`Zrušit akci „${ev ? ev.name : "#" + id}“? Fotky a videa zůstanou v archivu, jen už nebudou vedené jako akce.`);
      if (!ok) return;
    }
    try {
      await apiJson(`/api/events/${id}`, { method: "DELETE" });
      if (state.search.event_id === id) {
        state.search.event_id = null;
        if ($("#filter-event")) $("#filter-event").value = "";
      }
      if (eventMerge.selected.includes(id)) {
        eventMerge.selected = eventMerge.selected.filter((x) => x !== id);
      }
      showToast(`Akce „${ev ? ev.name : "#" + id}“ zrušena — fotky zůstaly v archivu.`);
      await loadScopes();
      if (state.tab === "collections") renderCollectionsView();
      if (fromGallery || state.tab === "gallery") runSearch(true);
    } catch (err) {
      showToast(err.message, "err");
    }
  }

  async function restoreEventById(eventId) {
    const id = Number(eventId);
    try {
      const res = await apiJson(`/api/events/${id}/restore`, { method: "POST" });
      showToast(`Akce „${res.event ? res.event.name : "#" + id}“ obnovena.`);
      await Promise.all([loadCollectionsView(), loadScopes()]);
    } catch (err) {
      showToast(err.message, "err");
    }
  }

  function renderDismissedEvents() {
    const box = $("#events-dismissed-box");
    const listEl = $("#events-dismissed-list");
    const sumEl = $("#events-dismissed-summary");
    if (!box || !listEl || !sumEl) return;
    const list = scope.dismissedEvents || [];
    box.classList.toggle("hidden", list.length === 0);
    sumEl.textContent = `Zrušené akce (${list.length})`;
    listEl.innerHTML = "";
    for (const e of list) {
      const vids = e.video_count ? `${plural(e.video_count, "video", "videa", "videí")}` : "";
      const photos = e.photo_count ? plural(e.photo_count, "fotka", "fotky", "fotek") : "";
      const row = document.createElement("div");
      row.className = "dismissed-event-row";
      row.innerHTML = `
        ${e.cover_thumb ? `<img class="dismissed-event-thumb" src="${thumbUrl(e.cover_thumb)}" alt="" loading="lazy" />` : `<span class="dismissed-event-thumb">${icon("calendar")}</span>`}
        <div class="dismissed-event-info">
          <strong title="${escHtml(e.name)}">${escHtml(e.name)}</strong>
          <span class="muted-xs">${escHtml([e.date_range, vids, photos].filter(Boolean).join(" · "))}</span>
        </div>
        <button type="button" class="btn-ghost btn-xs" data-restore-event="${e.id}">Obnovit akci</button>`;
      row.querySelector("[data-restore-event]").onclick = () => restoreEventById(e.id);
      listEl.appendChild(row);
    }
  }

  function renderEventGrid() {
    const q = ($("#events-filter").value || "").trim().toLowerCase();
    const list = scope.events.filter((e) => !q || `${e.name} ${e.city || ""} ${e.country || ""} ${e.date_range || ""}`.toLowerCase().includes(q));
    const grid = $("#event-grid");
    grid.innerHTML = "";
    $("#events-empty").classList.toggle("hidden", scope.events.length > 0);
    syncEventMergeBanner();
    const shownEvents = list.slice(0, scope.eventsShown || CARDS_STEP);
    renderShowMore("#events-more", list.length, shownEvents.length, () => {
      scope.eventsShown = shownEvents.length + CARDS_STEP;
      renderEventGrid();
    });
    for (const e of shownEvents) {
      const card = document.createElement("article");
      const selIdx = eventMerge.selected.indexOf(e.id);
      const isSelected = eventMerge.active && selIdx >= 0;
      card.className = "event-card" + (eventMerge.active ? " merge-selectable" : "") + (isSelected ? " selected" : "");
      const vids = e.video_count ? `${plural(e.video_count, "video", "videa", "videí")} (${fmtLen(e.video_sec)})` : "";
      const photos = e.photo_count ? plural(e.photo_count, "fotka", "fotky", "fotek") : "";
      const badge = isSelected ? `<span class="event-merge-badge">${selIdx === 0 ? "Cíl" : `#${selIdx + 1}`}</span>` : "";
      card.innerHTML = `
        ${badge}
        <button type="button" class="coll-cover">${e.cover_thumb ? `<img src="${thumbUrl(e.cover_thumb)}" alt="" loading="lazy" />` : icon("calendar")}</button>
        <div class="coll-body">
          <strong title="${escHtml(e.name)}">${escHtml(e.name)}</strong>
          <span class="muted-xs">${escHtml([e.date_range, vids, photos].filter(Boolean).join(" · "))}</span>
          <div class="coll-actions">
            ${eventMerge.active
              ? `<button type="button" class="btn-link" data-act="select">${isSelected ? "Odebrat z výběru" : "Vybrat ke sloučení"}</button>`
              : `<button type="button" class="btn-link" data-act="open">Zobrazit</button>
                 <button type="button" class="btn-link" data-act="rename">Přejmenovat</button>
                 <button type="button" class="btn-link" data-act="merge">Sloučit</button>
                 <button type="button" class="btn-link danger" data-act="dismiss" title="Odebrat status akce (fotky v archivu zůstanou)">Zrušit akci</button>`}
          </div>
        </div>`;
      if (eventMerge.active) {
        card.onclick = () => toggleEventMergeSelect(e.id);
        card.querySelector(".coll-cover").onclick = (ev) => { ev.stopPropagation(); toggleEventMergeSelect(e.id); };
        card.querySelector('[data-act="select"]').onclick = (ev) => { ev.stopPropagation(); toggleEventMergeSelect(e.id); };
      } else {
        card.querySelector(".coll-cover").onclick = () => applyScope({ event_id: e.id });
        card.querySelector('[data-act="open"]').onclick = () => applyScope({ event_id: e.id });
        card.querySelector('[data-act="rename"]').onclick = async () => {
          const name = prompt("Název akce:", e.name);
          if (!name || !name.trim()) return;
          await apiJson(`/api/events/${e.id}`, { method: "PATCH", body: JSON.stringify({ name: name.trim() }) });
          await Promise.all([loadCollectionsView(), loadScopes()]);
        };
        card.querySelector('[data-act="merge"]').onclick = () => enterEventMergeMode(e.id);
        card.querySelector('[data-act="dismiss"]').onclick = () => dismissEventById(e.id);
      }
      grid.appendChild(card);
    }
    renderDismissedEvents();
  }

  // --- Uložená hledání ---

  function currentSearchParams() {
    const s = state.search;
    return {
      q: s.q, mode: s.mode !== "all" ? s.mode : "", media_type: s.media_type !== "all" ? s.media_type : "",
      date_from: s.date_from, date_to: s.date_to, time_from: s.time_from, time_to: s.time_to,
      location: s.location, cameras: s.cameras, exclude_origins: s.exclude_origins, folder: s.folder, objects: s.objects, person_ids: s.person_ids,
      custom_object_ids: s.custom_object_ids, source_ids: s.source_ids, view: s.view !== "files" ? s.view : "",
      vf: Object.values(s.vf).some(Boolean) ? s.vf : null, usable_only: s.usable_only, sound: s.sound,
      shot_type: s.shot_type, event_id: s.event_id, collection_id: s.collection_id, sort: s.sort !== "relevance" ? s.sort : "",
    };
  }

  function describeSaved(p) {
    const bits = [];
    if (p.q) bits.push(`„${p.q}“`);
    if (p.view === "shots") bits.push("záběry");
    if (p.usable_only) bits.push("jen použitelné");
    if (p.sound) bits.push(`zvuk: ${p.sound}`);
    if (p.shot_type) bits.push(p.shot_type);
    if (p.location) bits.push(p.location);
    const savedCams = Array.isArray(p.cameras) ? p.cameras : (p.camera ? [p.camera] : []);
    if (savedCams.length) bits.push(savedCams.map((c) => (c === "__unknown__" ? "bez zařízení" : c)).join(", "));
    if (p.date_from || p.date_to) bits.push(`${p.date_from || "…"} – ${p.date_to || "…"}`);
    if ((p.person_ids || []).length) bits.push(plural(p.person_ids.length, "osoba", "osoby", "osob"));
    if ((p.objects || []).length) bits.push(p.objects.join(", "));
    return bits.join(" · ") || "všechno";
  }

  async function saveCurrentSearch() {
    const p = currentSearchParams();
    const name = prompt("Název uloženého hledání:", p.q || "Moje hledání");
    if (!name || !name.trim()) return;
    try {
      await apiJson("/api/saved-searches", { method: "POST", body: JSON.stringify({ name: name.trim(), params: p }) });
      showToast(`Hledání „${name.trim()}“ uloženo`);
      loadScopes();
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  function applySavedSearch(x) {
    const p = x.params || {};
    const s = state.search;
    const savedCams = Array.isArray(p.cameras) ? p.cameras : (p.camera ? [p.camera] : []);
    Object.assign(s, {
      q: p.q || "", mode: p.mode || "all", media_type: p.media_type || "all",
      date_from: p.date_from || "", date_to: p.date_to || "", time_from: p.time_from || "", time_to: p.time_to || "",
      location: p.location || "", cameras: savedCams, exclude_origins: p.exclude_origins || [], folder: p.folder || "", objects: p.objects || [],
      person_ids: p.person_ids || [], custom_object_ids: p.custom_object_ids || [], source_ids: p.source_ids || [],
      view: p.view || "files", vf: p.vf || { duration: "", orientation: "", resolution: "", fps: "" },
      usable_only: Boolean(p.usable_only), sound: p.sound || "", shot_type: p.shot_type || "",
      event_id: p.event_id || null, collection_id: p.collection_id || null, sort: p.sort || "relevance",
      similar: null, bbox: null,
    });
    $("#search-input").value = s.q;
    $("#btn-clear-search").classList.toggle("hidden", !s.q);
    $("#filter-date-from").value = s.date_from;
    $("#filter-date-to").value = s.date_to;
    $("#filter-time-from").value = s.time_from;
    $("#filter-time-to").value = s.time_to;
    $("#filter-location").value = s.location;
    renderSidebarCameras();
    renderSidebarOrigins();
    $("#filter-folder").value = s.folder;
    $("#sort-select").value = s.sort;
    $("#vf-duration").value = s.vf.duration || "";
    $("#vf-orientation").value = s.vf.orientation || "";
    $("#vf-resolution").value = s.vf.resolution || "";
    $("#vf-fps").value = s.vf.fps || "";
    $("#qf-usable").checked = s.usable_only;
    $("#qf-best-series").checked = Boolean(s.best_of_series);
    $("#qf-sound").value = s.sound;
    $("#qf-shot-type").value = s.shot_type;
    $("#filter-event").value = s.event_id ? String(s.event_id) : "";
    $("#filter-collection").value = s.collection_id ? String(s.collection_id) : "";
    $$("#media-type-seg .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.type === s.media_type));
    $$("#search-mode-toggle .mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === s.mode));
    syncVideoFilterCount();
    syncQualityFilterCount();
    syncYearSelect();
    syncTimePresetChips();
    renderSidebarPersons();
    renderSidebarCustomObjects();
    renderSidebarObjects();
    switchTab("gallery");
    runSearch(true);
  }

  // --- Střih: historie, hudba, beaty, náhled MP4 ---

  /** Konec záběru idx na ose (s) leží na beatu hudby? → malá značka ♪ u záběru. */
  function editBeatMark(idx) {
    const p = edit.project;
    const mus = p && p.music;
    if (!mus || !mus.analysis || !(mus.analysis.beats || []).length) return "";
    let end = 0;
    for (let i = 0; i <= idx; i++) end += p.items[i].length_sec;
    const off = Number(mus.offset_sec) || 0;
    const near = mus.analysis.beats.reduce((best, b) => Math.min(best, Math.abs(b - off - end)), 1e9);
    return near < 0.05
      ? `<span class="edit-beat ok" title="Střih na konci záběru padá na beat">${icon("music")}</span>`
      : `<span class="edit-beat" title="Střih je ${near.toFixed(2).replace(".", ",")} s od beatu — použijte Střih do rytmu">${icon("music")}</span>`;
  }

  function renderEditExtras(p) {
    const hist = (p && p.history) || {};
    const undo = hist.undo || {};
    const redo = hist.redo || {};
    $("#edit-undo").disabled = !undo.count;
    $("#edit-redo").disabled = !redo.count;
    $("#edit-undo").title = undo.count ? `Zpět: ${undo.label} (Ctrl+Z)` : "Není co vrátit";
    $("#edit-redo").title = redo.count ? `Znovu: ${redo.label} (Ctrl+Y)` : "Není co zopakovat";
    const hasItems = Boolean(p && p.items.length);
    $("#edit-preview-start").disabled = !hasItems || Boolean(scope.lastPreview && scope.lastPreview.running);
    $("#edit-music").classList.toggle("hidden", !p);
    const mus = p && p.music;
    $("#edit-music-empty").classList.toggle("hidden", Boolean(mus));
    $("#edit-music-set").classList.toggle("hidden", !mus);
    if (!mus) return;
    const an = mus.analysis || {};
    $("#edit-music-name").textContent = mus.name;
    $("#edit-music-meta").textContent = `${an.tempo ? Math.round(an.tempo) + " BPM" : ""}${an.duration ? " · " + fmtTc(an.duration) : ""}`;
    const audio = $("#edit-music-audio");
    const src = `/api/projects/${p.id}/music/file`;
    if (audio.dataset.src !== `${src}|${mus.path}`) {
      audio.dataset.src = `${src}|${mus.path}`;
      audio.src = `${src}?v=${encodeURIComponent(mus.path)}`;
    }
    const focus = document.activeElement;
    if (focus !== $("#edit-music-offset")) $("#edit-music-offset").value = String(Number(mus.offset_sec || 0).toFixed(2));
    if (focus !== $("#edit-music-volume")) $("#edit-music-volume").value = String(mus.volume != null ? mus.volume : 1);
    $("#edit-music-mode").value = mus.audio_mode || "music";
    renderBeatStrip(p);
  }

  /** Pruh s beaty hudby (čárky) a střihy (zvýrazněné) přes celou délku sestřihu. */
  function renderBeatStrip(p) {
    const el = $("#edit-beats");
    const mus = p.music;
    const total = Number(p.total_sec) || 0;
    if (!total || !mus.analysis) {
      el.innerHTML = "";
      return;
    }
    const off = Number(mus.offset_sec) || 0;
    const beats = (mus.analysis.beats || []).map((b) => b - off).filter((b) => b >= 0 && b <= total);
    const bars = new Set((mus.analysis.bars || []).map((b) => Math.round((b - off) * 100)));
    let html = beats.map((b) => `<i class="${bars.has(Math.round(b * 100)) ? "bar" : ""}" style="left:${(b / total) * 100}%"></i>`).join("");
    let pos = 0;
    for (const it of p.items.slice(0, -1)) {
      pos += it.length_sec;
      html += `<b style="left:${(pos / total) * 100}%"></b>`;
    }
    const musEnd = (Number(mus.analysis.duration) || 0) - off;
    if (musEnd > 0 && musEnd < total) html += `<u style="left:${(musEnd / total) * 100}%" title="Tady končí hudba"></u>`;
    el.innerHTML = html;
  }

  async function historyStep(kind) {
    if (!edit.project) return;
    try {
      const res = await apiJson(`/api/projects/${edit.project.id}/${kind}`, { method: "POST" });
      edit.project = res.project;
      showToast(kind === "undo" ? `Vráceno: ${res.undone}` : `Zopakováno: ${res.redone}`);
      await loadEditProjects();
      renderEdit();
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  async function setMusic(body) {
    if (!edit.project) return;
    try {
      const res = await apiJson(`/api/projects/${edit.project.id}/music`, { method: "POST", body: JSON.stringify(body) });
      edit.project = res.project;
      renderEdit();
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  async function uploadMusic(file, btn) {
    const pid = edit.project ? edit.project.id : (await ensureEditProject());
    if (!pid) return;
    const fd = new FormData();
    fd.append("file", file, file.name);
    $("#edit-music-empty").classList.add("is-busy");
    showToast(`Nahrávám a hledám beaty v „${file.name}“…`);
    try {
      const res = await fetch(`/api/projects/${pid}/music/upload`, { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      edit.project = data.project;
      showToast(`Hudba: ${Math.round(data.music.tempo)} BPM, ${(data.music.analysis.beats || []).length} beatů`);
      renderEdit();
    } catch (e) {
      showToast(e.message, "err");
    } finally {
      $("#edit-music-empty").classList.remove("is-busy");
    }
  }

  async function fitToBeats(btn) {
    if (!edit.project) return;
    const body = { unit: $("#edit-fit-bars").checked ? "bars" : "beats" };
    const n = Number($("#edit-fit-beats").value);
    if (n) body.beats_per_clip = n;
    await withBusy(btn, async () => {
      try {
        const res = await apiJson(`/api/projects/${edit.project.id}/fit-to-beats`, { method: "POST", body: JSON.stringify(body) });
        edit.project = res.project;
        const f = res.fit;
        $("#edit-fit-info").textContent =
          `${Math.round(f.tempo)} BPM · doba ${String(f.beat_sec).replace(".", ",")} s · střih ${fmtLen(f.total_sec)}` +
          (f.clips_after_music_end ? ` · ${plural(f.clips_after_music_end, "záběr je", "záběry jsou", "záběrů je")} až za koncem hudby` : "") +
          " · Ctrl+Z vrátí původní délky";
        await loadEditProjects();
        renderEdit();
      } catch (e) {
        showToast(e.message, "err");
      }
    });
  }

  function renderPreviewStatus(st) {
    scope.lastPreview = st;
    const box = $("#edit-preview-status");
    const mine = st && edit.project && st.project_id === edit.project.id;
    box.classList.toggle("hidden", !(mine && (st.running || st.stage === "error" || st.stage === "stopped")));
    $("#edit-preview-start").disabled = !(edit.project && edit.project.items.length) || (st && st.running);
    if (!mine) return;
    const pct = st.total ? Math.round((st.done / st.total) * 100) : 0;
    $("#edit-preview-fill").style.width = `${pct}%`;
    $("#edit-preview-text").textContent = st.running
      ? `Skládám náhled ${Math.min(st.done + 1, st.total)}/${st.total}${st.current ? ` · ${st.current}` : ""}…`
      : st.stage === "error" ? `Chyba: ${st.error}` : "Zastaveno.";
    $("#edit-preview-stop").classList.toggle("hidden", !st.running);
    if (st.stage === "done" && st.result && !st.running) showPreviewResult(st.result);
  }

  function showPreviewResult(res) {
    const wrap = $("#edit-preview");
    const v = $("#edit-preview-video");
    if (v.dataset.url === res.url) return;
    v.dataset.url = res.url;
    v.src = res.url;
    wrap.classList.remove("hidden");
    $("#edit-preview-download").href = res.url;
    const bits = [`${res.width}×${res.height}`, fmtLen(res.duration_sec), plural(res.clips, "záběr", "záběry", "záběrů")];
    if (res.music) bits.push(`hudba ${res.music}`);
    if (res.subtitles) bits.push(`titulky (${res.subtitles})`);
    if (res.encoder) bits.push(res.encoder);
    if ((res.skipped || []).length) bits.push(`vynecháno: ${res.skipped.join("; ")}`);
    if ((res.notes || []).length) bits.push(`pozor: ${res.notes.join("; ")}`);
    $("#edit-preview-info").textContent = bits.join(" · ");
    stopEditPlayback();
    wrap.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function pollPreview() {
    clearTimeout(scope.previewTimer);
    try {
      const st = await apiJson("/api/preview/status");
      renderPreviewStatus(st);
      if (st.running) scope.previewTimer = setTimeout(pollPreview, 600);
    } catch (_) {}
  }

  async function startPreview(btn) {
    if (!edit.project) return;
    await withBusy(btn, async () => {
      try {
        const qs = new URLSearchParams({ height: $("#edit-preview-height").value, subtitles: String($("#edit-preview-subs").checked), wait: "false" });
        renderPreviewStatus(await apiJson(`/api/projects/${edit.project.id}/preview?${qs}`, { method: "POST" }));
        pollPreview();
      } catch (e) {
        showToast(e.message, "err");
      }
    });
  }

  function bindStrihAiEvents() {
    // Filtry kvality / zvuku / typu záběru
    $("#qf-usable").addEventListener("change", (e) => {
      state.search.usable_only = e.target.checked;
      syncQualityFilterCount();
      runSearch(true);
    });
    $$("#dup-mode-seg .seg-btn").forEach((b) => b.addEventListener("click", () => setDupMode(b.dataset.mode)));
    $("#series-kind").addEventListener("change", () => loadSeries(true));
    $("#series-more").addEventListener("click", () => loadSeries(false));
    $("#btn-series-scan").addEventListener("click", async (ev) => {
      const btn = ev.currentTarget;
      btn.disabled = true;
      try {
        await apiJson("/api/series/scan", { method: "POST" });
        showToast("Série a podobné fotky přepočítány.");
        loadSeries(true);
      } catch (e) {
        showToast(`Chyba: ${e.message}`, "err");
      } finally {
        btn.disabled = false;
      }
    });
    $("#btn-series-gallery").addEventListener("click", () => {
      state.search.best_of_series = true;
      $("#qf-best-series").checked = true;
      syncQualityFilterCount();
      switchTab("gallery");
      runSearch(true);
    });
    $("#qf-best-series").addEventListener("change", (e) => {
      state.search.best_of_series = e.target.checked;
      syncQualityFilterCount();
      runSearch(true);
    });
    $("#qf-shot-type").addEventListener("change", (e) => {
      state.search.shot_type = e.target.value;
      syncQualityFilterCount();
      runSearch(true);
    });
    $("#qf-sound").addEventListener("change", (e) => {
      state.search.sound = e.target.value.trim();
      syncQualityFilterCount();
      runSearch(true);
    });
    $("#filter-event").addEventListener("change", (e) => {
      state.search.event_id = Number(e.target.value) || null;
      runSearch(true);
    });
    $("#filter-collection").addEventListener("change", (e) => {
      state.search.collection_id = Number(e.target.value) || null;
      runSearch(true);
    });
    $("#btn-save-search").addEventListener("click", saveCurrentSearch);
    $("#saved-search-select").addEventListener("change", (e) => {
      const x = scope.saved.find((s) => s.id === Number(e.target.value));
      e.target.value = "";
      if (x) applySavedSearch(x);
    });
    // Lightbox
    $("#lb-collect-btn").addEventListener("click", (e) => addLbToCollection(e.currentTarget));
    $("#lb-analyze-now").addEventListener("click", (e) =>
      withBusy(e.currentTarget, async () => {
        const d = lbClip.detail;
        if (!d) return;
        try {
          const res = await apiJson(`/api/media/${d.id}/analyze`, { method: "POST" });
          d.analysis = res.analysis;
          renderLightboxAnalysis(d);
        } catch (err) {
          showToast(err.message, "err");
        }
      })
    );
    // Akce & alba
    $("#btn-new-collection").addEventListener("click", async () => {
      const name = prompt("Název nového alba (např. „Video Rakety 2024“):", "");
      if (!name || !name.trim()) return;
      const res = await apiJson("/api/collections", { method: "POST", body: JSON.stringify({ name: name.trim() }) });
      if (res.collection) await setAlbumTarget(res.collection.id);
      showToast(`Album „${name.trim()}“ založené — v Galerii ho plníte hvězdičkou na kartě.`);
      loadCollectionsView();
    });
    $("#btn-rebuild-events").addEventListener("click", (e) =>
      withBusy(e.currentTarget, async () => {
        const res = await apiJson("/api/events/rebuild", { method: "POST" });
        showToast(`Akcí: ${res.events}`);
        loadCollectionsView();
      })
    );
    $("#events-filter").addEventListener("input", renderEventGrid);
    $("#btn-events-merge-mode")?.addEventListener("click", () => enterEventMergeMode());
    $("#btn-events-cancel-merge")?.addEventListener("click", exitEventMergeMode);
    $("#btn-events-confirm-merge")?.addEventListener("click", (e) => confirmEventMerge(e.currentTarget));
    // Střih: historie
    $("#edit-undo").addEventListener("click", () => historyStep("undo"));
    $("#edit-redo").addEventListener("click", () => historyStep("redo"));
    document.addEventListener("keydown", (e) => {
      if (state.tab !== "edit" || !(e.ctrlKey || e.metaKey) || e.altKey) return;
      if (!$("#lightbox-modal").classList.contains("hidden")) return;
      if (e.target instanceof HTMLElement && e.target.matches("input, textarea, select")) return;
      const k = e.key.toLowerCase();
      if (k === "z" && !e.shiftKey) {
        e.preventDefault();
        historyStep("undo");
      } else if (k === "y" || (k === "z" && e.shiftKey)) {
        e.preventDefault();
        historyStep("redo");
      }
    });
    // Hudba
    $("#edit-music-file").addEventListener("change", (e) => {
      const f = e.target.files && e.target.files[0];
      e.target.value = "";
      if (f) uploadMusic(f);
    });
    $("#edit-music-path").addEventListener("click", async () => {
      const path = prompt("Celá cesta k souboru s hudbou (mp3, wav, m4a…):", "");
      if (!path || !path.trim()) return;
      if (!edit.project) await ensureEditProject();
      setMusic({ path: path.trim() });
    });
    $("#edit-music-remove").addEventListener("click", async () => {
      if (!edit.project) return;
      try {
        const res = await apiJson(`/api/projects/${edit.project.id}/music`, { method: "DELETE" });
        edit.project = res.project;
        renderEdit();
      } catch (e) {
        showToast(e.message, "err");
      }
    });
    $("#edit-music-mode").addEventListener("change", (e) => setMusic({ audio_mode: e.target.value }));
    $("#edit-music-offset").addEventListener("change", (e) => {
      const v = Number(String(e.target.value).replace(",", "."));
      if (!isNaN(v) && v >= 0) setMusic({ offset_sec: v });
    });
    $("#edit-music-volume").addEventListener("change", (e) => setMusic({ volume: Number(e.target.value) }));
    $("#edit-fit-start").addEventListener("click", (e) => fitToBeats(e.currentTarget));
    // Náhled MP4
    $("#edit-preview-start").addEventListener("click", (e) => startPreview(e.currentTarget));
    $("#edit-preview-stop").addEventListener("click", async () => renderPreviewStatus(await apiJson("/api/preview/stop", { method: "POST" })));
    $("#edit-preview-close").addEventListener("click", () => {
      const v = $("#edit-preview-video");
      v.pause();
      $("#edit-preview").classList.add("hidden");
    });
    pollPreview();
  }

  // --- Import z telefonu (kabel, Přenos souborů), z karty fotoaparátu Sony a z dronu DJI ---
  const phoneUi = { mode: "phone", camera: false, drone: false, devices: [], timer: null, status: null, readyKey: null, dupsFor: null, history: [] };

  function pluralWord(n, one, few, many) {
    return n === 1 ? one : n >= 2 && n <= 4 ? few : many;
  }

  function fmtBytes(n) {
    n = Number(n) || 0;
    const units = ["B", "KB", "MB", "GB", "TB"];
    let i = 0;
    while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
    return `${n.toLocaleString("cs-CZ", { maximumFractionDigits: i === 0 || n >= 100 ? 0 : 1 })} ${units[i]}`;
  }

  /** Texty okna podle toho, jestli se importuje z telefonu, z karty foťáku Sony, nebo z dronu DJI. */
  function phoneTexts(mode) {
    const m = mode === true ? "camera" : mode === false ? "phone" : (mode || "phone");
    phoneUi.mode = m;
    phoneUi.camera = m === "camera";
    phoneUi.drone = m === "drone";
    $$("#phone-modal [data-camera], #phone-modal [data-drone]").forEach((el) => {
      if (el.dataset.phone === undefined) el.dataset.phone = el.textContent;
      el.textContent = m === "drone" ? (el.dataset.drone ?? el.dataset.camera ?? el.dataset.phone)
        : m === "camera" ? (el.dataset.camera ?? el.dataset.phone)
        : el.dataset.phone;
    });
    $$("#ph-mode .seg-btn").forEach((b) => {
      const on = b.dataset.mode === m;
      b.classList.toggle("active", on);
      b.setAttribute("aria-pressed", String(on));
    });
    $("#ph-howto-phone").classList.toggle("hidden", m !== "phone");
    $("#ph-howto-camera").classList.toggle("hidden", m !== "camera");
    $("#ph-howto-drone").classList.toggle("hidden", m !== "drone");
    const destEl = $("#ph-dest");
    if (destEl) {
      destEl.placeholder = m === "drone" ? "např. E:\\Fotky\\Dron DJI"
        : m === "camera" ? "např. E:\\Fotky\\Sony" : "např. E:\\Fotky\\Telefon";
    }
    const findEl = $("#ph-find-name");
    if (findEl) {
      findEl.placeholder = m === "drone" ? "DJI_0001.MP4"
        : m === "camera" ? "DSC00001.JPG" : "IMG_20240403_144715.jpg";
    }
  }

  function phoneShow(step) {
    ["device", "scan", "ready", "loc", "copy", "done"].forEach((s) => $(`#ph-step-${s}`).classList.toggle("hidden", s !== step));
    $("#ph-start").classList.toggle("hidden", step !== "ready");
    $("#ph-stop").classList.toggle("hidden", !(step === "copy" || step === "scan" || step === "loc"));
    $("#ph-back").classList.toggle("hidden", !(step === "ready" || step === "done"));
    phoneUi.step = step;
  }

  async function openPhoneModal() {
    $("#settings-modal").classList.add("hidden");
    $("#phone-modal").classList.remove("hidden");
    loadPhoneConfig();
    let st = null;
    try { st = await apiJson("/api/import/status"); } catch (_) {}
    if (st && st.stage !== "idle") {
      phoneUi.status = null;
      phoneUi.readyKey = null;
      renderPhoneStatus(st, null);
      if (st.running) pollPhone();
    } else {
      phoneShow("device");
      loadPhoneDevices();
    }
    loadPhoneHistory();
  }

  function closePhoneModal() {
    $("#phone-modal").classList.add("hidden");
  }

  async function loadPhoneConfig() {
    try {
      const c = await apiJson("/api/import/config");
      if (!$("#ph-dest").value) $("#ph-dest").value = c.dest_root || "";
      $("#ph-layout").value = c.layout || "date";
      $("#ph-skip-dup").checked = c.skip_duplicates !== false;
      $("#ph-index-after").checked = c.index_after !== false;
      $("#ph-dest-info").textContent = c.dest_root && c.dest_free_human ? `Volné místo: ${c.dest_free_human}` : "";
    } catch (_) {}
  }

  async function loadPhoneDevices() {
    const ul = $("#ph-devices");
    ul.innerHTML = `<li class="muted-sm">Hledám připojená zařízení…</li>`;
    let res;
    try {
      res = await apiJson("/api/import/devices");
    } catch (e) {
      ul.innerHTML = `<li class="muted-sm">${escHtml(e.message)}</li>`;
      return;
    }
    phoneUi.devices = res.devices || [];
    $("#ph-notes").textContent = (res.notes || []).join(" ");
    renderPhoneDevices();
  }

  function renderPhoneDevices() {
    const ul = $("#ph-devices");
    const rank = (d) => {
      const dm = d.mode || (d.camera ? "camera" : d.drone ? "drone" : "phone");
      if (dm === phoneUi.mode) return 0;
      return dm === "phone" ? 1 : 2;
    };
    phoneUi.devices.sort((a, b) => rank(a) - rank(b));
    if (!phoneUi.devices.length) {
      if (phoneUi.drone) {
        ul.innerHTML = `<li class="ph-device"><span class="muted-sm">Žádná karta ani dron DJI nenalezeny. Vložte microSD kartu do čtečky,
          nebo <strong>zapněte dron DJI Mini 2 SE</strong>, připojte ho datovým USB-C kabelem a klikněte na <em>Hledat znovu</em>.</span></li>`;
        return;
      }
      if (phoneUi.camera) {
        ul.innerHTML = `<li class="ph-device"><span class="muted-sm">Žádná karta nenalezena. Vložte kartu do čtečky (nebo foťák v režimu
          <strong>Mass Storage</strong>) a klikněte na <em>Hledat znovu</em>.</span></li>`;
        return;
      }
      ul.innerHTML = `<li class="ph-device"><span class="muted-sm">Žádný telefon nenalezen. Zkontrolujte kabel, odemkněte telefon
        a v oznámení zvolte <strong>Přenos souborů</strong>. Pak klikněte na <em>Hledat znovu</em>.</span></li>`;
      return;
    }
    ul.innerHTML = phoneUi.devices.map((d, i) => `
      <li class="ph-device">
        <div class="ph-device-head">${icon(d.kind === "mtp" ? "phone" : "hdd")}
          <div><div class="ph-device-name">${escHtml(d.name)}</div><div class="ph-device-detail">${escHtml(d.detail || "")}</div></div>
        </div>
        ${d.camera && d.kind === "mtp" && !d.locked ? `<div class="ph-locked">Foťák je připojený v režimu MTP a nemusí ukázat všechna videa. V jeho menu nastavte <strong>USB Connection → Mass Storage</strong>, znovu ho připojte a klikněte na Hledat znovu.</div>` : ""}
        ${d.locked
          ? `<div class="ph-locked">${phoneUi.drone ? "Dron neukazuje žádné úložiště. Zkontrolujte, že je v něm vložená microSD karta a dron je zapnutý, pak klikněte na Hledat znovu." : phoneUi.camera ? "Zařízení neukazuje žádné úložiště. U foťáku nastavte USB Connection → Mass Storage a klikněte na Hledat znovu." : "Telefon je zamčený nebo se jen nabíjí — odemkněte ho, zvolte Přenos souborů a klikněte na Hledat znovu."}</div>`
          : `<div class="ph-storages">${(d.storages || []).map((s, j) =>
              `<button type="button" class="btn-primary btn-xs" data-dev="${i}" data-st="${j}">${icon("scan")}${escHtml(s.name)}</button>`).join("")}</div>`}
      </li>`).join("");
  }

  async function startPhoneScan(spec, btn) {
    await withBusy(btn, async () => {
      try {
        const st = await apiJson("/api/import/scan", { method: "POST", body: JSON.stringify(spec) });
        phoneUi.readyKey = null;
        renderPhoneStatus(st, null);
        pollPhone();
      } catch (e) {
        showToast(e.message, "err");
      }
    });
  }

  async function pollPhone() {
    clearTimeout(phoneUi.timer);
    let st;
    try {
      st = await apiJson("/api/import/status");
    } catch (_) {
      phoneUi.timer = setTimeout(pollPhone, 2000);
      return;
    }
    const prev = phoneUi.status;
    phoneUi.status = st;
    renderPhoneStatus(st, prev);
    if (st.running) {
      phoneUi.timer = setTimeout(pollPhone, $("#phone-modal").classList.contains("hidden") ? 1500 : 500);
    }
  }

  function phoneSelectedFolders() {
    return $$("#ph-folders input[type=checkbox]").filter((cb) => cb.checked).map((cb) => cb.value);
  }

  function updatePhoneStartText() {
    const st = phoneUi.status;
    if (!st || !st.folders) return;
    const chosen = new Set(phoneSelectedFolders());
    let n = 0, bytes = 0;
    st.folders.forEach((g) => { if (chosen.has(g.folder)) { n += g.files; bytes += g.bytes; } });
    $("#ph-start-text").textContent = n ? `Kopírovat ${n.toLocaleString("cs-CZ")} ${pluralWord(n, "soubor", "soubory", "souborů")} (${fmtBytes(bytes)})` : "Kopírovat";
    $("#ph-start").disabled = !n;
    $("#ph-folders-count").textContent = `· vybráno ${chosen.size} z ${st.folders.length}`;
  }

  function updatePhoneKnownNote() {
    const el = $("#ph-known-note");
    if (el) el.textContent = $("#ph-skip-dup").checked ? "už dříve zkopírováno — přeskočí se" : "už dříve zkopírováno — zkopíruje se znovu";
  }

  function renderPhoneReady(st) {
    const s = st.summary || {};
    $("#ph-summary").innerHTML = `
      <div><b>${(s.photos || 0).toLocaleString("cs-CZ")}</b><span>fotek${s.raw ? ` · z toho ${s.raw.toLocaleString("cs-CZ")} RAW` : ""}</span></div>
      <div><b>${(s.videos || 0).toLocaleString("cs-CZ")}</b><span>videí${s.srt ? ` · z toho ${s.srt.toLocaleString("cs-CZ")} s GPS (.SRT)` : ""}</span></div>
      <div><b>${fmtBytes(s.bytes)}</b><span>celkem · ${escHtml(st.device || "telefon")}</span></div>
      ${s.known ? `<div><b class="ph-known">${s.known.toLocaleString("cs-CZ")}</b><span id="ph-known-note">už dříve zkopírováno</span></div>` : ""}`;
    updatePhoneKnownNote();
    $("#ph-folders").innerHTML = (st.folders || []).map((g) => {
      const parts = [];
      if (g.photos) parts.push(`${g.photos} ${pluralWord(g.photos, "fotka", "fotky", "fotek")}`);
      if (g.videos) parts.push(`${g.videos} ${pluralWord(g.videos, "video", "videa", "videí")}`);
      parts.push(fmtBytes(g.bytes));
      return `<li><input type="checkbox" value="${escHtml(g.folder)}"${g.preselect === false ? "" : " checked"} aria-label="${escHtml(g.label)}" />
        <span class="ph-f-name" title="${escHtml(g.label)}">${escHtml(g.label)}${g.note ? ` <span class="muted-xs">${escHtml(g.note)}</span>` : ""}</span>
        ${g.known ? `<span class="ph-f-meta ph-known">✓ ${g.known} už zkopírováno</span>` : ""}
        <span class="ph-f-meta">${escHtml(parts.join(" · "))}</span></li>`;
    }).join("");
    $("#ph-folders-box").open = (st.folders || []).length <= 8;
    updatePhoneStartText();
    renderPhoneResume(st.resume);
    const fmt = (n) => Number(n || 0).toLocaleString("cs-CZ");
    $("#ph-months").innerHTML = (s.months || []).map((m) => `<tr><th scope="row">${escHtml(m.month)}</th><td>${fmt(m.files)}</td>
      <td>${fmt(m.known)}</td><td>${fmt(m.files - m.known)}</td></tr>`).join("");
    const noVideo = st.camera && s.files && !s.videos;
    const emptyDrone = st.drone && !s.files;
    $("#ph-camera-note").classList.toggle("hidden", !(noVideo || emptyDrone));
    $("#ph-camera-note").textContent = noVideo
      ? "Na kartě nejsou žádná videa (prohledala se celá, i PRIVATE a MP_ROOT). Pokud tam být mají, nastavte ve foťáku USB Connection → Mass Storage nebo vložte kartu do čtečky."
      : emptyDrone
      ? "Na kartě dronu DJI nejsou žádné fotky ani videa (prohledala se celá složka DCIM)." : "";
    const bad = st.incomplete || [];
    $("#ph-incomplete").classList.toggle("hidden", !bad.length);
    $("#ph-incomplete").innerHTML = bad.length ? `<strong>Telefon nevydal všechny soubory</strong>
      <ul>${bad.slice(0, 8).map((b) => `<li>${escHtml(b.folder || "(kořen úložiště)")}${b.expect > b.got ? `: načteno ${fmt(b.got)} z ${fmt(b.expect)} položek` : ""}</li>`).join("")}</ul>
      <p>Odemkněte telefon, odpojte a znovu připojte kabel a nechte fotky načíst znovu.</p>` : "";
    renderPhoneHidden($("#ph-hidden-ready"), st.hidden);
  }

  /** Soubory z telefonu, které na disku jsou, ale Findex je neukazuje: proč a jak to napravit. */
  function renderPhoneHidden(box, h) {
    const files = (n) => `${Number(n).toLocaleString("cs-CZ")} ${pluralWord(n, "soubor", "soubory", "souborů")}`;
    box.classList.toggle("hidden", !h);
    if (!h) { box.innerHTML = ""; return; }
    box.innerHTML = `${h.outside ? `<strong>Na disku už jsou, ale Findex je nevidí: ${files(h.outside)}</strong>
      <p>Znovu se nekopírují. Leží ve složkách, které Findex neprochází. Přidejte je a zaindexují se.</p>
      <ul>${h.folders.map((g) => `<li><span class="geo-why-name">${escHtml(g.folder)}</span> <span>${files(g.files)}</span>
        <button type="button" class="btn-link" data-add-source="${escHtml(g.folder)}" aria-label="Přidat do Findexu složku ${escHtml(g.folder)}">Přidat do Findexu</button></li>`).join("")}</ul>` : ""}
      ${h.unindexed ? `<p>Na disku, ale zatím nezaindexováno: ${files(h.unindexed)}.
        <button type="button" class="btn-link" data-index-sources="${escHtml(h.source_ids.join(","))}">Zaindexovat</button></p>` : ""}`;
  }

  async function onPhoneHiddenClick(e) {
    const b = e.target.closest("button[data-add-source], button[data-index-sources]");
    if (!b) return;
    await withBusy(b, async () => {
      try {
        let ids = (b.dataset.indexSources || "").split(",").filter(Boolean).map(Number);
        if (b.dataset.addSource) {
          const r = await apiJson("/api/sources", { method: "POST", body: JSON.stringify({ root: b.dataset.addSource }) });
          ids = [r.source.id];
          b.replaceWith("přidáno");
        }
        await apiJson("/api/index/start", { method: "POST", body: JSON.stringify({ source_ids: ids }) });
        showToast("Indexace běží — průběh uvidíte v horní liště.");
        pollIndexStatus();
      } catch (err) {
        showToast(err.message, "err");
      }
    });
  }

  async function findPhoneFile(e) {
    e.preventDefault();
    const out = $("#ph-find-result");
    await withBusy($("#ph-find-btn"), async () => {
      try {
        const r = await apiJson(`/api/import/find?name=${encodeURIComponent($("#ph-find-name").value.trim())}`);
        out.innerHTML = `${r.note ? `<p>${escHtml(r.note)}</p>` : ""}
          ${r.items.map((i) => `<div><b>${escHtml(i.phone_path)}</b><p>${escHtml(i.verdict)}</p>${i.where ? `<p class="muted-xs">Na disku: ${escHtml(i.where)}</p>` : ""}</div>`).join("")}
          ${r.archive.length ? `<p class="muted-xs">Ve Findexu: ${r.archive.map(escHtml).join(", ")}</p>` : `<p class="muted-xs">Ve Findexu soubor s tímto názvem není.</p>`}`;
      } catch (err) {
        out.textContent = err.message;
      }
    });
  }

  /** „Doplnit jen polohy“: kolika fotkám archivu bez polohy odpovídá originál v telefonu, a výsledek posledního běhu. */
  function renderPhoneLocations(st, prev) {
    const fmt = (n) => Number(n || 0).toLocaleString("cs-CZ");
    const files = (n) => `${fmt(n)} ${pluralWord(n, "soubor", "soubory", "souborů")}`;
    const o = st.loc_offer;
    const p = (o && o.photo) || { files: 0 }, v = (o && o.video) || { files: 0 };
    const r = st.loc_result;
    $("#ph-loc").classList.toggle("hidden", !(p.files || v.files));
    $("#ph-loc-line").textContent = p.files
      ? `V archivu je ${fmt(p.archive)} ${pluralWord(p.archive, "fotka", "fotky", "fotek")} bez přesné polohy, ke kterým je v telefonu nejspíš originál. Přečte se ${files(p.files)} (${p.size_human}), nic se nezkopíruje.`
      : "Fotky jsou hotové, zbývají videa.";
    $("#ph-loc-video-row").classList.toggle("hidden", !v.files);
    $("#ph-loc-video-text").textContent = `I videa: ${files(v.files)}, ${v.size_human || ""} (trvá déle)`;
    if (!p.files && v.files) $("#ph-loc-videos").checked = true;
    const box = $("#ph-loc-result");
    box.classList.toggle("hidden", !r);
    if (!r) return;
    const bits = [r.filled ? `Poloha doplněna u ${fmt(r.filled)} ${pluralWord(r.filled, "souboru", "souborů", "souborů")}.` : "Žádná poloha se nedoplnila."];
    if (r.no_gps) bits.push(`Bez polohy i v telefonu: ${files(r.no_gps)}.`);
    if (r.wiped) bits.push(`S prázdným polem pro polohu i v telefonu: ${files(r.wiped)}.`);
    if (r.different) bits.push(`Stejný název, ale jiná fotka: ${files(r.different)}.`);
    if (r.errors) bits.push(`Nešlo přečíst: ${files(r.errors)}.`);
    if (r.stopped) bits.push("Zastaveno, příště se naváže.");
    if (r.error) bits.push(r.error);
    box.textContent = bits.join(" ");
    box.classList.toggle("warn", Boolean(r.error));
    if (prev && prev.stage === "locating") {
      showToast(bits[0], r.error ? "err" : "ok");
      pollGeoStatus();
    }
  }

  /** Nedokončený import z tohoto telefonu: ukáže, kolik zbývá, a nabídne pokračovat se stejným nastavením. */
  function renderPhoneResume(r) {
    const box = $("#ph-resume");
    if (!box) return;
    box.classList.toggle("hidden", !r);
    if (!r) return;
    const when = r.started_at
      ? new Date(r.started_at).toLocaleString("cs-CZ", { day: "numeric", month: "numeric", hour: "2-digit", minute: "2-digit" })
      : "";
    const why = r.status === "stopped" ? "zastaven" : r.status === "error" ? "skončil chybou" : "přerušen (odpojení / zavření Findexu)";
    $("#ph-resume-line").textContent =
      ` · ${when ? when + ", " : ""}${why}. Hotovo ${r.done_files.toLocaleString("cs-CZ")}, zbývá ` +
      `${r.remaining_files.toLocaleString("cs-CZ")} ${pluralWord(r.remaining_files, "soubor", "soubory", "souborů")} (${r.remaining_human}) → ${r.dest_root}`;
  }

  function applyPhoneResume() {
    const r = (phoneUi.status || {}).resume;
    if (!r) return false;
    $("#ph-dest").value = r.dest_root;
    if ($$("#ph-layout option").some((o) => o.value === r.layout)) $("#ph-layout").value = r.layout;
    $("#ph-skip-dup").checked = Boolean(r.skip_duplicates);
    updatePhoneKnownNote();
    const want = r.folders ? new Set(r.folders) : null;
    $$("#ph-folders input[type=checkbox]").forEach((cb) => (cb.checked = !want || want.has(cb.value)));
    updatePhoneStartText();
    return true;
  }

  function renderPhoneStatus(st, prev) {
    const stage = st.stage;
    const stMode = st.mode || (st.camera ? "camera" : st.drone ? "drone" : "phone");
    if (stage !== "idle" && stMode !== phoneUi.mode) phoneTexts(stMode);
    if (stage === "idle") {
      phoneShow("device");
      return;
    }
    if (stage === "connecting" || stage === "scanning") {
      phoneShow("scan");
      $("#ph-scan-title").textContent = st.stage_label;
      $("#ph-scan-line").textContent = stage === "connecting"
        ? `Připojuji se k: ${st.device || "telefon"}${st.storage ? " · " + st.storage : ""}`
        : `Nalezeno ${st.found.toLocaleString("cs-CZ")} fotek a videí · prošlo ${st.dirs.toLocaleString("cs-CZ")} složek`;
      return;
    }
    if (stage === "ready") {
      const key = `${st.started_at}`;
      if (phoneUi.readyKey !== key) {
        phoneUi.readyKey = key;
        renderPhoneReady(st);
      }
      renderPhoneLocations(st, prev);
      phoneShow("ready");
      return;
    }
    if (stage === "locating") {
      phoneShow("loc");
      const l = st.loc || {};
      const bar = $("#ph-loc-progress");
      if (l.total) { bar.max = l.total; bar.value = l.done || 0; } else bar.removeAttribute("value");
      $("#ph-loc-count").textContent = l.total ? `${l.done.toLocaleString("cs-CZ")} / ${l.total.toLocaleString("cs-CZ")}` : "";
      $("#ph-loc-current").textContent = `Doplněno ${(l.filled || 0).toLocaleString("cs-CZ")}${l.current ? " · " + l.current : ""}`;
      return;
    }
    if ((stage === "error" || stage === "stopped") && !st.import_id) {
      // chyba při připojování / procházení zařízení
      phoneShow("device");
      if (stage === "error") $("#ph-notes").textContent = st.error || "";
      loadPhoneDevices();
      if (stage === "error" && (!prev || prev.stage !== "error")) showToast(st.error || "Zařízení se nepodařilo načíst", "err");
      return;
    }
    const disconnectWhat = st.drone ? "kartu / dron" : st.camera ? "kartu" : "telefon";
    if (prev && !prev.safe_to_disconnect && st.safe_to_disconnect) {
      showToast(`Kopírování dokončeno — ${disconnectWhat} můžete odpojit`, "ok");
    }
    if (!st.safe_to_disconnect) {
      phoneShow("copy");
      const frac = st.bytes_total > 0 ? st.bytes_done / st.bytes_total : (st.total ? st.done / st.total : 0);
      const pct = stage === "disk_scan" ? 0 : Math.min(100, Math.round(frac * 100));
      $("#ph-stage").textContent = st.stage_label;
      $("#ph-percent").textContent = stage === "disk_scan" ? "" : `${pct} %`;
      $("#ph-fill").style.width = `${pct}%`;
      $("#ph-current").textContent = stage === "disk_scan"
        ? `${st.disk_root || ""} — zatím ${st.disk_files.toLocaleString("cs-CZ")} fotek a videí`
        : stage === "reconnecting"
          ? (st.drone ? "Připojte a zapněte dron DJI (nebo vložte kartu). Import pak sám pokračuje."
            : st.camera ? "Připojte foťák. Import pak sám pokračuje."
            : "Připojte a odemkněte telefon (Přenos souborů). Import pak sám pokračuje.")
        : `${st.done.toLocaleString("cs-CZ")} / ${st.total.toLocaleString("cs-CZ")}${st.current ? " · " + st.current : ""}`;
      $("#ph-stat-copied").textContent = st.copied.toLocaleString("cs-CZ");
      $("#ph-stat-dup").textContent = (st.skipped_duplicates + st.skipped_known).toLocaleString("cs-CZ");
      $("#ph-stat-errors").textContent = st.errors.toLocaleString("cs-CZ");
      $("#ph-stat-bytes").textContent = st.bytes_total ? `${fmtBytes(st.bytes_done)} / ${fmtBytes(st.bytes_total)}` : "–";
      const spdBits = [];
      if (st.speed_bps) spdBits.push(`${fmtBytes(st.speed_bps)}/s`);
      if (st.items_per_sec >= 1) spdBits.push(`${Math.round(st.items_per_sec).toLocaleString("cs-CZ")}/s`);
      $("#ph-stat-speed").textContent = spdBits.length ? spdBits.join(" · ") : "–";
      $("#ph-stat-eta").textContent = st.eta_sec != null && stage === "copying" ? fmtDuration(st.eta_sec) : "–";
      return;
    }
    renderPhoneDone(st, prev);
  }

  function renderPhoneDone(st, prev) {
    phoneShow("done");
    const stage = st.stage;
    const ok = stage === "done" || st.running;
    const what = st.drone ? "kartu / dron" : st.camera ? "kartu" : "telefon";
    $("#ph-disconnect").classList.toggle("warn", !ok);
    $("#ph-done-title").textContent = stage === "done" || st.running
      ? `Hotovo — ${what} můžete odpojit`
      : stage === "stopped" ? `Zastaveno — ${what} můžete odpojit` : `Import se nedokončil — ${what} můžete odpojit`;
    const skipped = st.skipped_duplicates + st.skipped_known;
    const parts = [`Zkopírováno ${st.copied.toLocaleString("cs-CZ")} ${pluralWord(st.copied, "soubor", "soubory", "souborů")} do ${st.dest_root || "cílové složky"}.`];
    if (skipped) parts.push(`${skipped.toLocaleString("cs-CZ")} už na disku bylo — nekopírovalo se.`);
    if (st.errors) parts.push(`${st.errors} se nepodařilo zkopírovat.`);
    if (stage === "error" && st.error) parts.push(st.error);
    if (stage === "stopped" && st.stop_message) parts.push(st.stop_message);
    $("#ph-done-line").textContent = parts.join(" ");
    let idx = "";
    if (stage === "verifying") idx = "Kontroluji, jestli nové soubory nejsou na disku dvakrát…";
    else if (stage === "indexing") idx = "Spouštím indexaci nových souborů…";
    else if (st.index_started) idx = "Nové fotky a videa se indexují — průběh uvidíte v horní liště.";
    else if (st.index_source_id) idx = "Indexace nových souborů se spustí, jakmile doběhne ta, která právě běží.";
    else if (stage === "done" && st.copied && !$("#ph-index-after").checked) idx = "Indexace je vypnutá — spusťte ji tlačítkem Indexovat, až budete chtít.";
    $("#ph-index-line").textContent = idx;
    renderPhoneHidden($("#ph-hidden-done"), st.running ? null : st.hidden);
    const errs = st.error_list || [];
    $("#ph-errors").classList.toggle("hidden", !errs.length);
    $("#ph-errors").innerHTML = errs.map((e) => `<li>${escHtml(e)}</li>`).join("");
    if (!st.running && (!prev || prev.running)) {
      loadStatus().catch(() => {});
      pollIndexStatus();
      loadPhoneHistory();
    }
    if (!st.running && st.import_id && phoneUi.dupsFor !== st.import_id) {
      loadPhoneDups(st.import_id);
    }
  }

  async function loadPhoneDups(importId) {
    phoneUi.dupsFor = importId;
    let d;
    try {
      d = await apiJson(`/api/imports/${importId}/duplicates`);
    } catch (_) {
      return;
    }
    const items = (d.items || []).filter((i) => i.exists);
    $("#ph-dups").classList.toggle("hidden", !items.length);
    $("#ph-dup-list").innerHTML = items.map((i) => `
      <li><input type="checkbox" class="ph-dup-cb" value="${i.id}" aria-label="Vybrat ${escHtml(i.filename)}" />
        <span class="ph-f-name" title="${escHtml(i.dest_path)}">${escHtml(i.dest_rel || i.dest_path)}<small title="${escHtml(i.dup_of)}">stejný obsah jako: ${escHtml(i.dup_rel || i.dup_of)}</small></span>
        <span class="ph-f-meta">${escHtml(i.size_human)}</span></li>`).join("");
    $("#ph-dups h4").textContent = `Duplicity mezi nově zkopírovanými soubory (${items.length})`;
    updatePhoneDupButton();
  }

  function updatePhoneDupButton() {
    const n = $$("#ph-dup-list .ph-dup-cb").filter((cb) => cb.checked).length;
    $("#ph-dups-delete").disabled = !n;
    $("#ph-dups-delete").lastChild.textContent = n ? `Smazat vybrané nové kopie (${n})` : "Smazat vybrané nové kopie";
  }

  async function deletePhoneDups(btn) {
    const ids = $$("#ph-dup-list .ph-dup-cb").filter((cb) => cb.checked).map((cb) => Number(cb.value));
    if (!ids.length || !phoneUi.dupsFor) return;
    const ok = window.confirm(
      `Smazat ${ids.length} ${pluralWord(ids.length, "novou kopii", "nové kopie", "nových kopií")}?\n\n` +
      "Původní soubory na disku zůstanou. Ve Windows se soubory přesunou do Koše (u některých USB disků Windows maže rovnou)."
    );
    if (!ok) return;
    await withBusy(btn, async () => {
      try {
        const res = await apiJson(`/api/imports/${phoneUi.dupsFor}/delete-duplicates`, { method: "POST", body: JSON.stringify({ file_ids: ids }) });
        showToast(`Smazáno ${res.deleted} ${pluralWord(res.deleted, "soubor", "soubory", "souborů")} · uvolněno ${res.freed_human}`);
        if ((res.errors || []).length) showToast(res.errors.slice(0, 2).join(" · "), "err");
        phoneUi.dupsFor = null;
        await loadPhoneDups(res.duplicates.import_id);
        loadStatus().catch(() => {});
      } catch (e) {
        showToast(e.message, "err");
      }
    });
  }

  async function loadPhoneHistory() {
    let res;
    try { res = await apiJson("/api/imports?limit=5"); } catch (_) { return; }
    phoneUi.history = res.imports || [];
    const last = phoneUi.history.find((i) => i.status !== "running");
    const box = $("#ph-last");
    if (!last) { box.classList.add("hidden"); return; }
    const when = new Date(last.started_at).toLocaleString("cs-CZ", { day: "numeric", month: "numeric", hour: "2-digit", minute: "2-digit" });
    const s = last.stats || {};
    box.innerHTML = `<span>Poslední import (${escHtml(when)}, ${escHtml(last.device || "telefon")}): zkopírováno ${s.copied || 0},
      přeskočeno ${(s.skipped_duplicates || 0) + (s.skipped_known || 0)}.</span>
      ${last.duplicates_offered ? `<button type="button" class="btn-link" id="ph-last-dups" data-id="${last.id}">Duplicity k vyřešení: ${last.duplicates_offered}</button>` : ""}`;
    box.classList.remove("hidden");
  }

  function showPastDuplicates(importId) {
    const imp = phoneUi.history.find((i) => i.id === importId) || {};
    phoneShow("done");
    $("#ph-disconnect").classList.remove("warn");
    $("#ph-done-title").textContent = "Poslední import";
    $("#ph-done-line").textContent = `${imp.device || "Telefon"} → ${imp.dest_root || ""}`;
    $("#ph-index-line").textContent = "";
    $("#ph-errors").classList.add("hidden");
    renderPhoneHidden($("#ph-hidden-done"), null);
    phoneUi.dupsFor = null;
    loadPhoneDups(importId);
  }

  async function startPhoneImport(btn) {
    const dest = $("#ph-dest").value.trim();
    if (!dest) {
      showToast("Vyberte, kam se mají fotky a videa zkopírovat", "err");
      $("#ph-dest").focus();
      return;
    }
    const st = phoneUi.status || {};
    const chosen = phoneSelectedFolders();
    const all = chosen.length === (st.folders || []).length;
    await withBusy(btn, async () => {
      try {
        const res = await apiJson("/api/import/start", {
          method: "POST",
          body: JSON.stringify({
            dest_root: dest,
            layout: $("#ph-layout").value,
            skip_duplicates: $("#ph-skip-dup").checked,
            index_after: $("#ph-index-after").checked,
            folders: all ? null : chosen,
          }),
        });
        phoneUi.dupsFor = null;
        renderPhoneStatus(res, phoneUi.status);
        pollPhone();
      } catch (e) {
        showToast(e.message, "err");
      }
    });
  }

  async function pickPhoneFolder(btn, forDest) {
    await withBusy(btn, async () => {
      try {
        const res = await apiJson("/api/config/pick-folder", {
          method: "POST", body: JSON.stringify({ initial_dir: forDest ? $("#ph-dest").value : "" }),
        });
        if (!res.selected) return;
        if (forDest) {
          $("#ph-dest").value = res.path;
          $("#ph-dest-info").textContent = "";
        } else {
          const name = res.path.replace(/[\\/]+$/, "").split(/[\\/]/).pop() || res.path;
          startPhoneScan({
            kind: "fs", path: res.path, device_name: name,
            camera_expected: phoneUi.camera, drone_expected: phoneUi.drone, mode: phoneUi.mode,
          }, null);
        }
      } catch (e) {
        showToast(`${e.message} — zadejte cestu ručně.`, "err");
      }
    });
  }

  function bindPhoneEvents() {
    $("#ph-hidden-ready").addEventListener("click", onPhoneHiddenClick);
    $("#ph-hidden-done").addEventListener("click", onPhoneHiddenClick);
    $("#ph-find").addEventListener("submit", findPhoneFile);
    $("#ph-resume-btn").addEventListener("click", (e) => {
      if (applyPhoneResume()) startPhoneImport(e.currentTarget);
    });
    $("#ph-loc-btn").addEventListener("click", (e) => withBusy(e.currentTarget, async () => {
      try {
        const st = await apiJson("/api/import/locations", { method: "POST", body: JSON.stringify({ videos: $("#ph-loc-videos").checked }) });
        phoneUi.status = st;
        renderPhoneStatus(st, null);
        pollPhone();
      } catch (err) {
        showToast(err.message, "err");
      }
    }));
    $("#geo-from-phone").addEventListener("click", () => { $("#index-modal").classList.add("hidden"); phoneTexts("phone"); openPhoneModal(); });
    $("#geo-why-body").addEventListener("click", async (e) => {
      const b = e.target.closest("button[data-media]");
      if (!b) return;
      await withBusy(b, async () => {
        try { await openLocationModal(await apiJson(`/api/media/${b.dataset.media}`), "folder"); } catch (err) { showToast(err.message, "err"); }
      });
    });
    $("#geo-why").addEventListener("toggle", (e) => { if (e.currentTarget.open) loadGeoWhy(); });
    $("#btn-open-phone").addEventListener("click", openPhoneModal);
    $("#btn-settings-phone").addEventListener("click", openPhoneModal);
    $("#phone-close").addEventListener("click", closePhoneModal);
    $("#ph-cancel").addEventListener("click", closePhoneModal);
    $("#phone-modal").addEventListener("keydown", (e) => { if (e.key === "Escape") closePhoneModal(); });
    $("#ph-mode").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-mode]");
      if (!b) return;
      phoneTexts(b.dataset.mode);
      $("#ph-notes").textContent = "";
      renderPhoneDevices();
    });
    $("#ph-refresh").addEventListener("click", (e) => withBusy(e.currentTarget, loadPhoneDevices));
    $("#ph-pick-folder").addEventListener("click", (e) => pickPhoneFolder(e.currentTarget, false));
    $("#ph-dest-pick").addEventListener("click", (e) => pickPhoneFolder(e.currentTarget, true));
    $("#ph-devices").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-dev]");
      if (!b) return;
      const d = phoneUi.devices[Number(b.dataset.dev)];
      const s = d && d.storages[Number(b.dataset.st)];
      if (!d || !s) return;
      startPhoneScan({
        kind: d.kind, device_path: d.device_path || "", device_name: d.name,
        storage: s.id, storage_name: s.name, path: d.kind === "fs" ? s.id : "",
        camera_expected: phoneUi.camera, drone_expected: phoneUi.drone, mode: phoneUi.mode,
      }, b);
    });
    $("#ph-folders").addEventListener("change", updatePhoneStartText);
    $("#ph-skip-dup").addEventListener("change", updatePhoneKnownNote);
    $("#ph-all").addEventListener("click", () => { $$("#ph-folders input").forEach((cb) => { cb.checked = true; }); updatePhoneStartText(); });
    $("#ph-none").addEventListener("click", () => { $$("#ph-folders input").forEach((cb) => { cb.checked = false; }); updatePhoneStartText(); });
    $("#ph-start").addEventListener("click", (e) => startPhoneImport(e.currentTarget));
    $("#ph-stop").addEventListener("click", async (e) => {
      await withBusy(e.currentTarget, async () => {
        try { await apiJson("/api/import/stop", { method: "POST" }); } catch (_) {}
        pollPhone();
      });
    });
    $("#ph-back").addEventListener("click", async (e) => {
      await withBusy(e.currentTarget, async () => {
        try { await apiJson("/api/import/reset", { method: "POST" }); } catch (_) {}
        phoneUi.status = null;
        phoneUi.readyKey = null;
        phoneShow("device");
        loadPhoneDevices();
        loadPhoneHistory();
      });
    });
    $("#ph-dup-list").addEventListener("change", updatePhoneDupButton);
    $("#ph-dups-all").addEventListener("click", () => { $$("#ph-dup-list .ph-dup-cb").forEach((cb) => { cb.checked = true; }); updatePhoneDupButton(); });
    $("#ph-dups-none").addEventListener("click", () => { $$("#ph-dup-list .ph-dup-cb").forEach((cb) => { cb.checked = false; }); updatePhoneDupButton(); });
    $("#ph-dups-delete").addEventListener("click", (e) => deletePhoneDups(e.currentTarget));
    $("#ph-last").addEventListener("click", (e) => {
      const b = e.target.closest("#ph-last-dups");
      if (b) showPastDuplicates(Number(b.dataset.id));
    });
    // Import mohl běžet už před otevřením stránky
    apiJson("/api/import/status").then((st) => { if (st.running) { phoneUi.status = st; pollPhone(); } }).catch(() => {});
  }

  // --- Stahování z YouTube a zvuk z videa ---

  const tools = { kind: "youtube", media: null, timer: null, infoTimer: null, watching: { youtube: 0, audio: 0 } };
  const TOOL_LOSSLESS = ["wav", "flac"];

  function toolsOpen() {
    return !$("#tools-modal").classList.contains("hidden");
  }

  function syncToolsForm() {
    const yt = tools.kind === "youtube";
    $$("#tools-kind .seg-btn").forEach((b) => {
      const on = b.dataset.kind === tools.kind;
      b.classList.toggle("active", on);
      b.setAttribute("aria-pressed", String(on));
    });
    $("#tools-pane-youtube").classList.toggle("hidden", !yt);
    $("#tools-pane-audio").classList.toggle("hidden", yt);
    $("#tools-submit").textContent = yt ? "Stáhnout" : "Vytáhnout zvuk";
    const fmt = $(yt ? "#yt-format" : "#au-format").value;
    const isVideo = yt && Boolean($("#yt-format").selectedOptions[0].closest('optgroup[label="Video"]'));
    $("#yt-height").disabled = !isVideo;
    $("#tools-bitrate-row").classList.toggle("hidden", isVideo || TOOL_LOSSLESS.includes(fmt));
  }

  function setToolsKind(kind) {
    tools.kind = kind;
    syncToolsForm();
    $("#tools-progress").classList.add("hidden");
    $("#tools-reveal").classList.add("hidden");
    pollTools();
  }

  async function openToolsModal(kind, media = null) {
    tools.media = media;
    $("#au-path").value = media ? media.abs_path || media.rel_path : "";
    $("#au-start").value = "";
    $("#au-end").value = "";
    $("#tools-modal").classList.remove("hidden");
    setToolsKind(kind || tools.kind);
    $(tools.kind === "youtube" ? "#yt-url" : "#au-path").focus();
    try {
      const dir = (await apiJson("/api/media-tools")).out_dir;
      if (!$("#tools-dir").value) $("#tools-dir").value = dir;
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  /** Průběh úlohy zvolené záložky; po zavření okna se úloha hlídá dál a výsledek oznámí toast. */
  async function pollTools() {
    clearTimeout(tools.timer);
    const kinds = Object.keys(tools.watching).filter((k) => tools.watching[k] || (toolsOpen() && k === tools.kind));
    let again = false;
    for (const kind of kinds) {
      let st;
      try {
        st = await apiJson(`/api/media-tools/${kind}/status`);
      } catch (_) {
        again = again || Boolean(tools.watching[kind]);
        continue;
      }
      if (st.running) {
        tools.watching[kind] = st.job_id;
        again = true;
      }
      if (toolsOpen() && kind === tools.kind) renderToolsStatus(st);
      if (!st.running && tools.watching[kind]) {
        tools.watching[kind] = 0;
        if (st.stage === "done") showToast(`Uloženo: ${st.result.filename}`);
        else if (st.stage === "error") showToast(st.error, "err");
      }
    }
    clearTimeout(tools.timer);
    if (again) tools.timer = setTimeout(pollTools, 700);
  }

  function renderToolsStatus(st) {
    const box = $("#tools-progress");
    $("#tools-submit").disabled = Boolean(st.running);
    $("#tools-stop").classList.toggle("hidden", !st.running);
    $("#tools-reveal").classList.toggle("hidden", st.stage !== "done");
    box.classList.toggle("hidden", st.stage === "idle");
    box.classList.toggle("err", st.stage === "error");
    if (st.running) {
      box.innerHTML = `<div class="af-bar"><span style="width:${Number(st.done) || 0}%"></span></div>${escHtml(st.current)} · ${Number(st.done) || 0} %<br><span class="muted-xs">${escHtml(st.title)}</span>`;
    } else if (st.stage === "done") {
      box.innerHTML = `<strong>Hotovo:</strong> ${escHtml(st.result.filename)} (${(st.result.size_bytes / 1048576).toFixed(1).replace(".", ",")} MB)<br><span class="muted-xs">${escHtml(st.result.path)}</span>`;
    } else if (st.stage === "error") {
      box.textContent = st.error;
    } else {
      box.textContent = "Zastaveno, nic se neuložilo.";
    }
  }

  async function startTool(btn) {
    const kind = tools.kind;
    const body = { out_dir: $("#tools-dir").value.trim(), bitrate: Number($("#tools-bitrate").value) };
    if (kind === "youtube") {
      const h = $("#yt-height").value;
      Object.assign(body, { url: $("#yt-url").value.trim(), format: $("#yt-format").value, max_height: h ? Number(h) : null });
      if (!body.url) { showToast("Vložte odkaz na video."); $("#yt-url").focus(); return; }
    } else {
      const path = $("#au-path").value.trim();
      if (!path) { showToast("Zadejte cestu k videu."); $("#au-path").focus(); return; }
      const num = (sel) => ($(sel).value === "" ? null : Number($(sel).value));
      Object.assign(body, tools.media ? { media_id: tools.media.id } : { path },
        { format: $("#au-format").value, start_sec: num("#au-start"), end_sec: num("#au-end"), normalize: $("#au-normalize").checked });
    }
    await withBusy(btn, async () => {
      try {
        const st = await apiJson(`/api/media-tools/${kind}`, { method: "POST", body: JSON.stringify(body) });
        tools.watching[kind] = st.job_id;
      } catch (e) {
        showToast(e.message, "err");
      }
    });
    pollTools();
  }

  function loadYoutubeInfo() {
    clearTimeout(tools.infoTimer);
    const url = $("#yt-url").value.trim();
    const box = $("#yt-info");
    box.textContent = "";
    if (!/youtu\.?be/i.test(url)) return;
    tools.infoTimer = setTimeout(async () => {
      box.textContent = "Zjišťuji informace o videu…";
      let text;
      try {
        const i = await apiJson(`/api/media-tools/youtube/info?url=${encodeURIComponent(url)}`);
        const sec = Math.round(i.duration_sec);
        const len = `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;
        text = [i.title, i.uploader, len, i.heights.length ? `až ${i.heights[0]}p` : ""].filter(Boolean).join(" · ");
      } catch (e) {
        text = e.message;
      }
      if ($("#yt-url").value.trim() === url) box.textContent = text;
    }, 600);
  }

  function bindToolsEvents() {
    const close = () => $("#tools-modal").classList.add("hidden");
    $("#btn-open-tools").addEventListener("click", () => openToolsModal());
    $("#tools-close").addEventListener("click", close);
    $("#tools-modal").addEventListener("click", (e) => { if (e.target === $("#tools-modal")) close(); });
    // Okno může být nad detailem videa: klávesy nesmí ovládat detail pod ním, ani když fokus spadne na stránku
    window.addEventListener("keydown", (e) => {
      if (!toolsOpen()) return;
      e.stopPropagation();
      if (e.key === "Escape") close();
    }, true);
    $$("#tools-kind .seg-btn").forEach((b) => b.addEventListener("click", () => setToolsKind(b.dataset.kind)));
    $("#yt-format").addEventListener("change", syncToolsForm);
    $("#au-format").addEventListener("change", syncToolsForm);
    $("#yt-url").addEventListener("input", loadYoutubeInfo);
    $("#au-path").addEventListener("input", () => { tools.media = null; });
    $("#tools-form").addEventListener("submit", (e) => { e.preventDefault(); startTool($("#tools-submit")); });
    $("#tools-stop").addEventListener("click", () =>
      apiJson(`/api/media-tools/${tools.kind}/stop`, { method: "POST" }).catch((e) => showToast(e.message, "err")));
    $("#tools-reveal").addEventListener("click", () =>
      apiJson(`/api/media-tools/${tools.kind}/reveal`, { method: "POST" }).catch((e) => showToast(e.message, "err")));
    $("#tools-dir-pick").addEventListener("click", (e) => withBusy(e.currentTarget, async () => {
      try {
        const picked = await apiJson("/api/config/pick-folder", {
          method: "POST",
          body: JSON.stringify({ initial_dir: $("#tools-dir").value.trim() }),
        });
        if (picked.selected) $("#tools-dir").value = picked.path || picked.root || "";
      } catch (err) {
        showToast(`Výběr složky: ${err.message} — cestu můžete vložit ručně.`, "err");
      }
    }));
  }

  // --- AI / MCP připojení přímo z GUI (ekvivalent mcp_pripojit.bat) ---

  function renderMcpStatus(st) {
    if (!st) return;
    const setCard = (stId, dtId, ok, warn, label, detail) => {
      const b = $(stId);
      b.className = `mcp-badge ${ok ? "ok" : warn ? "warn" : ""}`;
      b.textContent = label;
      $(dtId).textContent = detail || "";
    };
    const cc = st.claude_code || {};
    setCard("#mcp-st-claude", "#mcp-dt-claude", cc.configured, cc.available && !cc.configured,
      cc.configured ? "Připojeno" : cc.available ? "Připraveno" : "Nenalezeno", cc.detail);
    const ag = st.antigravity || {};
    setCard("#mcp-st-ag", "#mcp-dt-ag", ag.configured && ag.matches_current, ag.configured || ag.dir_exists,
      ag.configured ? (ag.matches_current ? "Připojeno" : "Jiná cesta") : ag.dir_exists ? "Nepřipojeno" : "Nenalezeno",
      ag.detail + (ag.config_path ? ` (${ag.config_path})` : ""));
    const cd = st.claude_desktop || {};
    setCard("#mcp-st-desktop", "#mcp-dt-desktop", cd.configured && cd.matches_current, cd.configured || cd.dir_exists,
      cd.configured ? (cd.matches_current ? "Připojeno" : "Jiná cesta") : cd.dir_exists ? "Nepřipojeno" : "Nenalezeno",
      cd.detail);
    if (st.auto_connect != null) $("#mcp-auto").checked = st.auto_connect;
    $("#mcp-snippet").textContent = st.config_snippet || "";
    $("#mcp-claude-cmd").textContent = st.claude_manual_cmd || "";
  }

  async function loadMcpStatus() {
    try {
      const st = await apiJson("/api/mcp/status");
      renderMcpStatus(st);
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  function openMcpModal() {
    $("#mcp-modal").classList.remove("hidden");
    $("#mcp-results").classList.add("hidden");
    loadMcpStatus();
  }

  function closeMcpModal() {
    $("#mcp-modal").classList.add("hidden");
  }

  async function runMcpSetup(btn) {
    await withBusy(btn, async () => {
      try {
        const force = $("#mcp-force-create").checked;
        const res = await apiJson("/api/mcp/setup", {
          method: "POST",
          body: JSON.stringify({ force_create: force }),
        });
        renderMcpStatus(res.status);
        const box = $("#mcp-results");
        box.innerHTML = (res.results || []).map((r) =>
          `<div class="mcp-res-row ${escHtml(r.status)}"><strong>${escHtml(r.label)}:</strong><span>${escHtml(r.message)}</span></div>`
        ).join("");
        box.classList.remove("hidden");
        showToast(res.ok ? "MCP server připojen k nalezeným AI agentům." : "Žádná cílová složka nebyla nalezena — použijte ruční JSON níže.");
      } catch (e) {
        showToast(e.message, "err");
      }
    });
  }

  function bindMcpEvents() {
    $("#btn-open-mcp")?.addEventListener("click", openMcpModal);
    $("#mcp-modal-close")?.addEventListener("click", closeMcpModal);
    $("#mcp-modal")?.addEventListener("click", (e) => { if (e.target === $("#mcp-modal")) closeMcpModal(); });
    $("#mcp-refresh-status")?.addEventListener("click", loadMcpStatus);
    $("#mcp-auto")?.addEventListener("change", async (e) => {
      const box = e.currentTarget;
      try {
        await apiJson("/api/mcp/auto", { method: "POST", body: JSON.stringify({ enabled: box.checked }) });
      } catch (err) {
        box.checked = !box.checked;
        showToast(err.message, "err");
      }
    });
    $("#mcp-run-setup")?.addEventListener("click", (e) => runMcpSetup(e.currentTarget));
    $("#mcp-copy-json")?.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText($("#mcp-snippet").textContent || "");
        showToast("JSON konfigurace zkopírována do schránky.");
      } catch (_) {
        showToast("Zkopírujte prosím text ručně.", "err");
      }
    });
    $("#mcp-copy-cmd")?.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText($("#mcp-claude-cmd").textContent || "");
        showToast("Příkaz pro Claude Code zkopírován.");
      } catch (_) {
        showToast("Zkopírujte prosím příkaz ručně.", "err");
      }
    });
  }

  // --- Fáze 1–3: Formát plátna, vizuální časová osa, inspektor efektů/split-screenu, dabing, texty a finální render ---

  const renderUi = { timer: null, last: null };

  function updateSplitCombineBtn() {
    const n = edit.selectedSplitIds ? edit.selectedSplitIds.size : 0;
    const btn = $("#edit-combine-split");
    if (!btn) return;
    btn.disabled = n < 2 || n > 3;
    $("#edit-combine-label").textContent = n >= 2 && n <= 3
      ? `Spojit ${n} vybrané záběry vedle sebe (${n}×)`
      : "Spojit 2–3 vybrané vedle sebe";
  }

  function applyStageAspect(p) {
    const stage = $("#edit-stage");
    if (!stage) return;
    const st = (p && p.settings) || {};
    stage.classList.remove("ar-9-16", "ar-16-9", "ar-1-1", "ar-4-5", "fit-cover");
    const { arClass } = resolveProjectAspectSize(p);
    if (arClass) stage.classList.add(arClass);
    if ((st.fit_mode || "cover") === "cover") stage.classList.add("fit-cover");
  }

  function renderPhase3Edit(p) {
    const hasProj = Boolean(p);
    const hasItems = Boolean(p && p.items && p.items.length);
    $("#edit-format-bar")?.classList.toggle("hidden", !hasProj);
    $("#edit-timeline")?.classList.toggle("hidden", !hasItems);
    $("#edit-split-bar")?.classList.toggle("hidden", !(p && p.items && p.items.length >= 2));
    $("#edit-voiceover")?.classList.toggle("hidden", !hasProj);
    $("#edit-overlays")?.classList.toggle("hidden", !hasProj);
    if ($("#edit-render-start")) {
      $("#edit-render-start").disabled = !hasItems || Boolean(renderUi.last && renderUi.last.running);
    }
    applyStageAspect(p);
    updateSplitCombineBtn();
    if (!p) {
      $("#edit-inspector")?.classList.add("hidden");
      return;
    }
    const st = p.settings || {};
    const focus = document.activeElement;
    if (focus !== $("#edit-set-aspect")) $("#edit-set-aspect").value = st.aspect_ratio || "auto";
    if (focus !== $("#edit-set-fps")) $("#edit-set-fps").value = String(st.fps || 30);
    if (focus !== $("#edit-set-fit")) $("#edit-set-fit").value = st.fit_mode || "cover";
    if (focus !== $("#edit-set-sub-style")) $("#edit-set-sub-style").value = st.subtitle_style || "reels_bold";
    if (focus !== $("#edit-set-sub-src")) $("#edit-set-sub-src").value = st.subtitle_source || "auto";
    if (focus !== $("#edit-set-sub-pos")) $("#edit-set-sub-pos").value = st.subtitle_position || "bottom";
    const fo = Number(st.fade_out_sec || 0);
    if (focus !== $("#edit-set-fadeout")) $("#edit-set-fadeout").value = String([0, 0.5, 1, 2].reduce((a, b) => (Math.abs(b - fo) < Math.abs(a - fo) ? b : a)));
    $("#edit-set-norm").checked = Boolean(st.normalize_audio);
    $("#edit-music-loop").checked = st.music_loop !== false;
    scheduleProjectCheck();
    const duckVal = st.music_ducking_db != null ? Number(st.music_ducking_db) : -12;
    if (focus !== $("#edit-duck-db")) $("#edit-duck-db").value = String(duckVal);
    $("#edit-duck-val").textContent = String(duckVal);

    renderTimeline(p);
    renderInspector(p);
    renderOverlaysPanel(p);
    renderVoiceoversPanel(p);
  }

  // --- Úpravy přímo na časové ose ---

  function clipUnderPlayhead() {
    return edit.project ? findActivePlaybackState(edit.project, editLive.t).curr : null;
  }

  /** Vybraný záběr, a když žádný vybraný není, ten pod přehrávací hlavou. */
  function targetClip() {
    const items = (edit.project && edit.project.items) || [];
    return items.find((x) => x.id === edit.selectedItemId) || clipUnderPlayhead();
  }

  async function splitAtPlayhead() {
    const it = clipUnderPlayhead();
    if (!it) return;
    const at = round3(editLive.t - Number(it.start_sec || 0));
    try {
      const res = await apiJson(`/api/clip-items/${it.id}/split`, { method: "POST", body: JSON.stringify({ at_sec: Math.max(0.001, at) }) });
      edit.selectedItemId = res.item_ids[1];
      await reloadEditProject();
      showToast("Záběr je rozdělený na dva.");
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  async function duplicateClipItem(itemId) {
    if (!itemId) return;
    try {
      const res = await apiJson(`/api/clip-items/${itemId}/duplicate`, { method: "POST" });
      edit.selectedItemId = res.item_id;
      await reloadEditProject();
      showToast("Záběr byl zduplikován.");
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  async function duplicateSelectedClip() {
    const it = targetClip();
    if (!it) return;
    await duplicateClipItem(it.id);
  }

  async function removeSelectedClip() {
    const it = targetClip();
    if (!it) return;
    try {
      const items = edit.project.items;
      const i = items.findIndex((x) => x.id === it.id);
      await apiJson(`/api/clip-items/${it.id}`, { method: "DELETE" });
      const next = items[i + 1] || items[i - 1];
      edit.selectedItemId = next ? next.id : null;
      await reloadEditProject();
      showToast(`Záběr „${it.filename}“ je odebraný. Zpět ho vrátí Ctrl+Z.`);
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  function applyTimelineZoom(keepPlayhead = false) {
    const z = edit.tlZoom || 1;
    const tracks = $("#tl-tracks");
    if (!tracks) return;
    tracks.style.width = z > 1 ? `${z * 100}%` : "";
    if (keepPlayhead) scrollTimelineToPlayhead(true);
  }

  function scrollTimelineToPlayhead(center = false) {
    const box = $("#tl-scroll");
    const head = $("#tl-playhead");
    if (!box || !head || box.scrollWidth <= box.clientWidth + 1) return;
    const b = box.getBoundingClientRect();
    const x = head.getBoundingClientRect().left - b.left;
    if (center || x < 80 || x > b.width - 24) box.scrollLeft += x - b.width / (center ? 2 : 3);
  }

  /** Tažení okraje vybraného záběru: mění začátek/konec v originálu, náhled ukazuje krajní snímek. */
  function bindTrimHandle(handle, it, p, total) {
    handle.addEventListener("click", (e) => e.stopPropagation());
    handle.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      e.stopPropagation();
      stopEditPlayback();
      const block = handle.closest(".tl-block");
      const lane = block.parentElement.getBoundingClientRect();
      const speed = clampNum(Number((it.effects || {}).speed || 1), 0.25, 4);
      const isIn = handle.dataset.edge === "in";
      const video = it.media_type === "video";
      const in0 = Number(it.in_sec || 0);
      const out0 = Number(it.out_sec || 0);
      const max = video ? Number(it.duration_sec || out0) : 600;
      const x0 = e.clientX;
      const width0 = parseFloat(block.style.width);
      const left0 = parseFloat(block.style.left);
      let val = isIn ? in0 : out0;
      const move = (ev) => {
        const d = ((ev.clientX - x0) / lane.width) * total * speed;
        val = isIn ? clampNum(in0 + d, 0, out0 - 0.1) : clampNum(out0 + d, in0 + 0.1, max);
        const dp = (((isIn ? in0 - val : val - out0) / speed) / total) * 100;
        block.style.width = `${Math.max(0.3, width0 + dp)}%`;
        if (isIn) block.style.left = `${left0 - dp}%`;
        $("#tl-total-label").textContent = `${isIn ? "Začátek" : "Konec"} ${fmtTc(val, true)} · záběr ${fmtLen((isIn ? out0 - val : val - in0) / speed)}`;
        const entry = video ? getVideoEntry(`${it.id}_p0_${it.media_id}`, it) : null;
        if (entry && entry.el && !entry.el.seeking) {
          try { entry.el.currentTime = Math.max(0, val - (isIn ? 0 : 0.04)); } catch (_) {}
        }
      };
      const up = async () => {
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
        window.removeEventListener("pointercancel", up);
        if (Math.abs(val - (isIn ? in0 : out0)) < 0.02) return renderEdit();
        try {
          await apiJson(`/api/clip-items/${it.id}`, { method: "PATCH", body: JSON.stringify(video ? { [isIn ? "in_sec" : "out_sec"]: round3(val) } : { in_sec: 0, out_sec: round3(isIn ? out0 - val : val) }) });
        } catch (err) {
          showToast(err.message, "err");
        }
        await reloadEditProject();
      };
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", up);
      window.addEventListener("pointercancel", up);
    });
  }

  /** Tažení textu po ose; kliknutí bez pohybu jen přesune přehrávací hlavu. */
  function bindOverlayDrag(el, ov, p, total) {
    el.addEventListener("pointerdown", (e) => {
      if (e.button) return;
      e.preventDefault();
      const lane = el.parentElement.getBoundingClientRect();
      const len = Number(ov.end_sec) - Number(ov.start_sec);
      const s0 = Number(ov.start_sec);
      let start = s0;
      const move = (ev) => {
        start = clampNum(s0 + ((ev.clientX - e.clientX) / lane.width) * total, 0, Math.max(0, total - Math.min(len, 0.3)));
        el.style.left = `${(start / total) * 100}%`;
      };
      const up = async () => {
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
        window.removeEventListener("pointercancel", up);
        if (Math.abs(start - s0) < total * 0.003) return seekEditTime(s0 + Math.min(0.2, len / 2));
        try {
          const res = await apiJson(`/api/projects/${p.id}/overlays/${encodeURIComponent(ov.id)}`, {
            method: "PATCH", body: JSON.stringify({ start_sec: round3(start), end_sec: round3(start + len) }),
          });
          edit.project = res.project;
        } catch (err) {
          showToast(err.message, "err");
        }
        renderEdit();
      };
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", up);
      window.addEventListener("pointercancel", up);
    });
  }

  // --- Kontrola střihu před renderem ---

  let checkTimer = null;
  function scheduleProjectCheck() {
    clearTimeout(checkTimer);
    checkTimer = setTimeout(runProjectCheck, 700);
  }

  async function runProjectCheck() {
    const p = edit.project;
    const box = $("#edit-check-box");
    if (!p || !(p.items || []).length || state.tab !== "edit") return box.classList.add("hidden");
    let res;
    try {
      res = await apiJson(`/api/projects/${p.id}/check`);
    } catch (_) {
      return box.classList.add("hidden");
    }
    if (!edit.project || edit.project.id !== p.id) return;
    const bad = res.issues.filter((x) => x.level !== "info").length;
    const tips = res.issues.length - bad;
    const btn = $("#edit-check-toggle");
    box.classList.remove("hidden");
    box.classList.toggle("bad", bad > 0);
    btn.disabled = !res.issues.length;
    btn.textContent = !res.issues.length ? "Kontrola střihu: v pořádku"
      : [bad ? plural(bad, "upozornění", "upozornění", "upozornění") : "", tips ? plural(tips, "tip", "tipy", "tipů") : ""].filter(Boolean).join(" a ") + " před renderem";
    const ul = $("#edit-check-list");
    if (!res.issues.length) ul.classList.add("hidden");
    btn.setAttribute("aria-expanded", String(!ul.classList.contains("hidden")));
    ul.innerHTML = res.issues.map((x, i) => `<li class="${x.level}">
      ${x.at_sec != null ? `<button type="button" class="btn-link" data-issue="${i}">${escHtml(x.text)}</button>` : escHtml(x.text)}
      ${x.fix ? `<span class="muted-xs">${escHtml(x.fix)}</span>` : ""}</li>`).join("");
    ul.querySelectorAll("[data-issue]").forEach((b) => b.addEventListener("click", () => {
      const x = res.issues[Number(b.dataset.issue)];
      if (x.item_id) edit.selectedItemId = x.item_id;
      seekEditTime(Number(x.at_sec) + 0.05);
      renderEdit();
    }));
  }

  function renderTimeline(p) {
    const tracks = $("#tl-tracks");
    if (!tracks) return;
    const total = Math.max(0.1, Number(p.total_sec) || 0.1);
    $("#tl-total-label").textContent = `Celkem ${fmtLen(p.total_sec)} · ${(p.settings || {}).aspect_ratio || "auto"} · ${(p.settings || {}).fps || 30} fps`;
    const pct = (sec) => Math.max(0, Math.min(100, (Number(sec) / total) * 100));

    // 0. Pravítko času
    const perScreen = total / (edit.tlZoom || 1);
    const tickStep = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600].find((x) => perScreen / x <= 9) || 1200;
    let rulerHtml = "";
    for (let ts = 0; ts < total - 0.15; ts += tickStep) {
      rulerHtml += `<span class="tl-tick" style="left:${pct(ts)}%">${fmtTc(ts)}</span>`;
    }
    if (total > tickStep * 0.4) {
      rulerHtml += `<span class="tl-tick" style="left:100%">${fmtTc(total)}</span>`;
    }

    // 1. Video stopa
    let videoHtml = "";
    (p.items || []).forEach((it, idx) => {
      const s = Number(it.start_sec != null ? it.start_sec : 0);
      const len = Math.max(0.1, Number(it.length_sec || 0));
      const left = pct(s);
      const width = Math.max(1.5, Math.min(100 - left, (len / total) * 100));
      const eff = it.effects || {};
      const panels = eff.panels || [];
      const isSplit = panels.length > 0;
      const cls = `tl-block clip${isSplit ? " split" : ""}${it.id === edit.selectedItemId ? " selected" : ""}${idx === edit.playIdx ? " playing" : ""}`;
      const label = `${idx + 1}. ${isSplit ? `[${panels.length + 1}×] ` : ""}${it.filename}`;
      videoHtml += `<button type="button" class="${cls}" data-clip-id="${it.id}" data-clip-idx="${idx}" style="left:${left}%;width:${width}%" title="${escHtml(label)} (${fmtLen(len)})">${it.id === edit.selectedItemId ? '<i class="tl-trim in" data-edge="in"></i>' : ""}<span class="tl-name">${escHtml(label)}</span>${it.id === edit.selectedItemId ? '<i class="tl-trim out" data-edge="out"></i>' : ""}</button>`;
      if (idx > 0 && eff.transition && eff.transition !== "none") {
        videoHtml += `<span class="tl-tr-dot" style="left:${left}%" title="Přechod: ${escHtml(eff.transition)} (${eff.transition_sec}s)"></span>`;
      }
    });

    // 2. Texty stopa
    const ovs = p.overlays || [];
    let textHtml = ovs.map((ov, oi) => {
      const left = pct(ov.start_sec);
      const width = Math.max(2, Math.min(100 - left, ((Number(ov.end_sec) - Number(ov.start_sec)) / total) * 100));
      return `<div class="tl-block text" data-ov="${oi}" style="left:${left}%;width:${width}%" title="${escHtml(ov.text)} (${fmtTc(ov.start_sec)}–${fmtTc(ov.end_sec)})">${escHtml(ov.text)}</div>`;
    }).join("");

    // 3. Dabing stopa
    const vos = p.voiceovers || [];
    let voHtml = vos.map((vo) => {
      const voDur = Math.max(0.5, (Number(vo.out_sec || vo.duration_sec || 3) - Number(vo.in_sec || 0)));
      const left = pct(vo.start_sec || 0);
      const width = Math.max(2, Math.min(100 - left, (voDur / total) * 100));
      return `<div class="tl-block vo" data-seek-sec="${Number(vo.start_sec || 0)}" style="left:${left}%;width:${width}%" title="${escHtml(vo.name)}">${escHtml(vo.name)}</div>`;
    }).join("");

    // 4. Hudba stopa (pokud je)
    let musRow = "";
    if (p.music && p.music.analysis) {
      const off = Number(p.music.offset_sec || 0);
      const beats = (p.music.analysis.beats || []).map((b) => b - off).filter((b) => b >= 0 && b <= total);
      const bars = new Set((p.music.analysis.bars || []).map((b) => Math.round((b - off) * 100)));
      const ticks = beats.map((b) => `<i class="${bars.has(Math.round(b * 100)) ? "bar" : ""}" style="left:${pct(b)}%"></i>`).join("");
      musRow = `<div class="tl-row"><span class="tl-label">Hudba</span><div class="tl-lane sm edit-beats">${ticks}</div></div>`;
    }

    tracks.innerHTML =
      `<div class="tl-ruler-row"><span class="tl-label">Čas</span><div class="tl-ruler" title="Tažením posunete přehrávací hlavu">${rulerHtml}</div></div>` +
      `<div class="tl-row"><span class="tl-label">Video</span><div class="tl-lane">${videoHtml}</div></div>` +
      (ovs.length ? `<div class="tl-row"><span class="tl-label">Texty</span><div class="tl-lane sm">${textHtml}</div></div>` : "") +
      (vos.length ? `<div class="tl-row"><span class="tl-label">Dabing</span><div class="tl-lane sm">${voHtml}</div></div>` : "") +
      musRow +
      `<div class="tl-playhead-wrap"><div class="tl-playhead" id="tl-playhead" style="left:${pct(editLive.t)}%"></div></div>`;

    const scrubFromPointer = (laneEl, clientX) => {
      const rect = laneEl.getBoundingClientRect();
      if (!rect.width) return;
      const frac = clampNum((clientX - rect.left) / rect.width, 0, 1);
      seekEditTime(frac * total);
    };
    const ruler = tracks.querySelector(".tl-ruler");
    if (ruler) {
      ruler.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        editLive.scrubbing = true;
        scrubFromPointer(ruler, e.clientX);
        const onMove = (ev) => scrubFromPointer(ruler, ev.clientX);
        const onUp = () => {
          editLive.scrubbing = false;
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
      });
    }
    applyTimelineZoom();
    tracks.querySelectorAll(".tl-trim").forEach((h) => {
      const it = p.items.find((x) => x.id === edit.selectedItemId);
      if (it) bindTrimHandle(h, it, p, total);
    });
    tracks.querySelectorAll(".tl-block[data-ov]").forEach((el) => bindOverlayDrag(el, ovs[Number(el.dataset.ov)], p, total));
    tracks.querySelectorAll(".tl-block[data-seek-sec]").forEach((el) => {
      el.addEventListener("click", () => seekEditTime(Number(el.dataset.seekSec || 0)));
    });
    tracks.querySelectorAll(".tl-block.clip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cid = Number(btn.dataset.clipId);
        const idx = Number(btn.dataset.clipIdx);
        const wasSelected = edit.selectedItemId === cid;
        edit.selectedItemId = cid;
        const it = (p.items || [])[idx];
        if (it && !wasSelected) {
          seekEditTime(Number(it.start_sec || 0));
        } else if (wasSelected) {
          playEditItem(idx, false);
        }
        renderEdit();
      });
    });
  }

  function renderInspector(p) {
    const box = $("#edit-inspector");
    if (!box) return;
    const it = (p.items || []).find((x) => x.id === edit.selectedItemId);
    box.classList.toggle("hidden", !it);
    if (!it) return;
    const eff = it.effects || {};
    const panels = eff.panels || [];
    $("#insp-title").textContent = it.filename;
    $("#insp-sub").textContent = `${fmtLen(it.length_sec)} · ${it.width || "?"}×${it.height || "?"}${panels.length ? ` · ${panels.length + 1}× vedle sebe` : ""}`;
    $("#insp-transition").value = eff.transition || "none";
    $("#insp-transition-sec").value = String(eff.transition_sec != null ? eff.transition_sec : 0.45);
    $("#insp-speed").value = String(eff.speed != null ? eff.speed : 1);
    $("#insp-fit").value = eff.fit_mode || "auto";
    $("#insp-zoom").value = String(eff.zoom != null ? eff.zoom : 1);
    $("#insp-zoom-val").textContent = Number(eff.zoom != null ? eff.zoom : 1).toFixed(2);
    const autoFace = eff.auto_face_crop !== false;
    const shownCx = eff.crop_x != null ? Number(eff.crop_x) : (autoFace && it.face_crop_x != null ? Number(it.face_crop_x) : 0.5);
    $("#insp-cropx").value = String(shownCx);
    $("#insp-cropx-val").textContent = eff.crop_x != null
      ? `${Math.round(Number(eff.crop_x) * 100)} %`
      : (autoFace && it.face_crop_x != null ? `auto (obličej ${Math.round(Number(it.face_crop_x) * 100)} %)` : "auto");
    $("#insp-kb").value = eff.ken_burns || "none";
    $("#insp-color").value = eff.color_preset || "none";
    $("#insp-brightness").value = String(eff.brightness || 0);
    $("#insp-br-val").textContent = String(eff.brightness || 0);
    $("#insp-contrast").value = String(eff.contrast != null ? eff.contrast : 1);
    $("#insp-ct-val").textContent = Number(eff.contrast != null ? eff.contrast : 1).toFixed(2);
    $("#insp-saturation").value = String(eff.saturation != null ? eff.saturation : 1);
    $("#insp-sat-val").textContent = Number(eff.saturation != null ? eff.saturation : 1).toFixed(2);
    $("#insp-volume").value = String(eff.volume != null ? eff.volume : 1);
    $("#insp-vol-val").textContent = String(Math.round(Number(eff.volume != null ? eff.volume : 1) * 100));
    $("#insp-autoface").checked = eff.auto_face_crop !== false;
    $("#insp-muted").checked = Boolean(eff.muted);
    $("#insp-rotate").value = String(eff.rotate || 0);
    $("#insp-sharpen").value = String(eff.sharpen || 0);
    $("#insp-sharp-val").textContent = String(Math.round(Number(eff.sharpen || 0) * 100));
    $("#insp-fadein").value = String(eff.audio_fade_in || 0);
    $("#insp-fadeout").value = String(eff.audio_fade_out || 0);
    $$("#insp-toggles [data-fx]").forEach((el) => {
      el.checked = Boolean(eff[el.dataset.fx]);
      if (el.dataset.fx === "reverse" || el.dataset.fx === "stabilize") el.disabled = it.media_type !== "video" || panels.length > 0;
    });

    $("#insp-unsplit").classList.toggle("hidden", !panels.length);
    const plist = $("#insp-panels");
    if (!panels.length) {
      plist.innerHTML = '<div class="muted-xs">Samostatný záběr. Pro 2–3 vertikální videa vedle sebe zaškrtněte 2–3 položky v seznamu níže a klikněte na „Spojit vedle sebe“.</div>';
    } else {
      const allP = [{ ...it, _primary: true }, ...panels];
      plist.innerHTML = allP.map((sp, k) => `
        <div class="insp-panel-row">
          ${sp.thumb_rel_path ? `<img src="${thumbUrl(sp.thumb_rel_path)}" alt="" />` : ""}
          <span class="insp-p-name"><strong>Panel ${k + 1}:</strong> ${escHtml(sp.filename || `#${sp.media_id}`)} <span class="muted-xs">(${fmtTc(sp.in_sec || 0)})</span></span>
          ${sp._primary ? '<span class="edit-chip">hlavní</span>' : `<button type="button" class="btn-link danger" data-rm-panel="${k - 1}">Odebrat</button>`}
        </div>
      `).join("");
      plist.querySelectorAll("[data-rm-panel]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = Number(btn.dataset.rmPanel);
          const next = panels.filter((_, j) => j !== idx).map((x) => ({
            media_id: x.media_id, in_sec: x.in_sec, out_sec: x.out_sec, speed: x.speed,
            crop_x: x.crop_x, crop_y: x.crop_y, zoom: x.zoom, ken_burns: x.ken_burns,
            color_preset: x.color_preset, volume: x.volume, muted: x.muted,
          }));
          saveSelectedClipEffects({ panels: next });
        });
      });
    }
  }

  async function saveProjectSettings(patch) {
    if (!edit.project) return;
    try {
      const res = await apiJson(`/api/projects/${edit.project.id}/settings`, { method: "PATCH", body: JSON.stringify(patch) });
      edit.project = res.project;
      renderEdit();
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  async function saveSelectedClipEffects(patch) {
    if (!edit.selectedItemId) return;
    try {
      await apiJson(`/api/clip-items/${edit.selectedItemId}`, { method: "PATCH", body: JSON.stringify({ effects: patch }) });
      await reloadEditProject();
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  function renderOverlaysPanel(p) {
    const list = $("#edit-ov-list");
    if (!list) return;
    const ovs = p.overlays || [];
    if (!ovs.length) {
      list.innerHTML = '<div class="muted-xs">Zatím žádné vlastní texty.</div>';
      return;
    }
    list.innerHTML = ovs.map((ov) => `
      <div class="edit-ov-item">
        <div class="edit-ov-top">
          <strong>${escHtml(ov.text)}</strong>
          <button type="button" class="btn-link danger" data-del-ov="${escHtml(ov.id)}">Smazat</button>
        </div>
        <div class="muted-xs">${fmtTc(ov.start_sec)} – ${fmtTc(ov.end_sec)} · ${escHtml(ov.position)} · ${escHtml(ov.style)}</div>
      </div>
    `).join("");
    list.querySelectorAll("[data-del-ov]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          const res = await apiJson(`/api/projects/${p.id}/overlays/${encodeURIComponent(btn.dataset.delOv)}`, { method: "DELETE" });
          edit.project = res.project;
          renderEdit();
        } catch (e) {
          showToast(e.message, "err");
        }
      });
    });
  }

  function renderVoiceoversPanel(p) {
    const list = $("#edit-vo-list");
    if (!list) return;
    const vos = p.voiceovers || [];
    if (!vos.length) {
      list.innerHTML = '<div class="muted-xs">Zatím žádný dabing.</div>';
      return;
    }
    list.innerHTML = vos.map((vo) => {
      const tr = vo.transcript || [];
      const trHtml = tr.length
        ? `<div class="edit-vo-tr">${tr.map((s) => `${fmtTc(s.start)}: ${escHtml(s.text)}`).join("<br/>")}</div>`
        : '<div class="muted-xs">Bez přepisu (klikněte na Přepsat řeč).</div>';
      return `
        <div class="edit-vo-item">
          <div class="edit-vo-top">
            <strong>${escHtml(vo.name)}</strong>
            <button type="button" class="btn-link danger" data-del-vo="${escHtml(vo.id)}">Odebrat</button>
          </div>
          <audio controls preload="none" src="/api/projects/${p.id}/voiceovers/${encodeURIComponent(vo.id)}/file"></audio>
          <div class="edit-inline">
            <label class="muted-xs">Od (s) <input type="number" class="input-xs vo-start" data-vo-id="${escHtml(vo.id)}" min="0" step="0.1" value="${Number(vo.start_sec || 0).toFixed(1)}" style="width:68px" /></label>
            <label class="muted-xs">Hlasitost <input type="number" class="input-xs vo-vol" data-vo-id="${escHtml(vo.id)}" min="0" max="2.5" step="0.1" value="${Number(vo.volume != null ? vo.volume : 1.15).toFixed(2)}" style="width:62px" /></label>
            <button type="button" class="btn-link" data-tr-vo="${escHtml(vo.id)}">Přepsat řeč</button>
          </div>
          ${trHtml}
        </div>
      `;
    }).join("");
    list.querySelectorAll("[data-del-vo]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          const res = await apiJson(`/api/projects/${p.id}/voiceovers/${encodeURIComponent(btn.dataset.delVo)}`, { method: "DELETE" });
          edit.project = res.project;
          renderEdit();
        } catch (e) { showToast(e.message, "err"); }
      });
    });
    list.querySelectorAll("[data-tr-vo]").forEach((btn) => {
      btn.addEventListener("click", () => withBusy(btn, async () => {
        try {
          const res = await apiJson(`/api/projects/${p.id}/voiceovers/${encodeURIComponent(btn.dataset.trVo)}/transcribe`, { method: "POST" });
          edit.project = res.project;
          showToast(`Přepis dabingu: ${res.segments} úseků.`);
          renderEdit();
        } catch (e) { showToast(e.message, "err"); }
      }));
    });
    list.querySelectorAll(".vo-start").forEach((inp) => {
      inp.addEventListener("change", async () => {
        const v = Number(String(inp.value).replace(",", "."));
        if (isNaN(v) || v < 0) return;
        try {
          const res = await apiJson(`/api/projects/${p.id}/voiceovers/${encodeURIComponent(inp.dataset.voId)}`, { method: "PATCH", body: JSON.stringify({ start_sec: v }) });
          edit.project = res.project;
          renderEdit();
        } catch (e) { showToast(e.message, "err"); }
      });
    });
    list.querySelectorAll(".vo-vol").forEach((inp) => {
      inp.addEventListener("change", async () => {
        const v = Number(String(inp.value).replace(",", "."));
        if (isNaN(v) || v < 0) return;
        try {
          const res = await apiJson(`/api/projects/${p.id}/voiceovers/${encodeURIComponent(inp.dataset.voId)}`, { method: "PATCH", body: JSON.stringify({ volume: v }) });
          edit.project = res.project;
          renderEdit();
        } catch (e) { showToast(e.message, "err"); }
      });
    });
  }

  function renderFinalStatus(st) {
    renderUi.last = st;
    const box = $("#edit-render-status");
    if (!box) return;
    const mine = st && edit.project && st.project_id === edit.project.id;
    box.classList.toggle("hidden", !(mine && (st.running || st.stage === "error" || st.stage === "stopped")));
    $("#edit-render-start").disabled = !(edit.project && edit.project.items.length) || (st && st.running);
    if (!mine) return;
    const pct = st.total ? Math.round((st.done / st.total) * 100) : 0;
    $("#edit-render-fill").style.width = `${pct}%`;
    $("#edit-render-text").textContent = st.running
      ? `Renderuji finální MP4 ${Math.min(st.done + 1, st.total)}/${st.total}${st.current ? ` · ${st.current}` : ""}…`
      : st.stage === "error" ? `Chyba: ${st.error}` : "Zastaveno.";
    $("#edit-render-stop").classList.toggle("hidden", !st.running);
    if (st.stage === "done" && st.result && !st.running) {
      $("#edit-preview-title").textContent = "Finální video MP4";
      showPreviewResult(st.result);
    }
  }

  async function pollFinalRender() {
    clearTimeout(renderUi.timer);
    try {
      const st = await apiJson("/api/render/status");
      renderFinalStatus(st);
      if (st.running) renderUi.timer = setTimeout(pollFinalRender, 700);
    } catch (_) {}
  }

  async function startFinalRender(btn) {
    if (!edit.project) return;
    await withBusy(btn, async () => {
      try {
        const qs = new URLSearchParams({
          subtitles: String($("#edit-render-subs").checked),
          overlays: String($("#edit-render-overlays").checked),
          music: "true",
          voiceover: "true",
          wait: "false",
        });
        renderFinalStatus(await apiJson(`/api/projects/${edit.project.id}/render?${qs}`, { method: "POST" }));
        pollFinalRender();
      } catch (e) {
        showToast(e.message, "err");
      }
    });
  }

  function previewClipEffectsLive(patch, opts = {}) {
    const seekToSelected = opts.seekToSelected !== false;
    const p = edit.project;
    if (!p || !edit.selectedItemId) return null;
    const it = (p.items || []).find((x) => x.id === edit.selectedItemId);
    if (!it) return null;
    it.effects = { ...(it.effects || {}), ...patch };
    if ("speed" in patch || "transition" in patch || "transition_sec" in patch) {
      recomputeEditTimings(p);
      if ($("#tl-total-label")) {
        $("#tl-total-label").textContent = `Celkem ${fmtLen(p.total_sec)} · ${(p.settings || {}).aspect_ratio || "auto"} · ${(p.settings || {}).fps || 30} fps`;
      }
    }
    if (seekToSelected && !editLive.playing) {
      const cStart = Number(it.start_sec || 0);
      const cEnd = Number(it.end_sec != null ? it.end_sec : cStart + Number(it.length_sec || 0));
      if (editLive.t < cStart || editLive.t >= cEnd) {
        editLive.t = cStart + Math.min(0.25, Number(it.length_sec || 0) * 0.2);
      }
    }
    syncMediaAtTime(editLive.t, editLive.playing);
    updateLiveTransportUI();
    renderLiveFrame();
    return it;
  }

  function bindPhase3EditEvents() {
    // Nastavení formátu projektu
    const previewProjectSettingLive = (patch) => {
      if (!edit.project) return;
      edit.project.settings = { ...(edit.project.settings || {}), ...patch };
      applyStageAspect(edit.project);
      if ("subtitle_source" in patch) refreshLiveSubtitles(edit.project);
      renderLiveFrame();
    };
    $("#edit-set-aspect")?.addEventListener("change", (e) => {
      previewProjectSettingLive({ aspect_ratio: e.target.value });
      saveProjectSettings({ aspect_ratio: e.target.value });
    });
    $("#edit-set-fps")?.addEventListener("change", (e) => saveProjectSettings({ fps: Number(e.target.value) }));
    $("#edit-set-fit")?.addEventListener("change", (e) => {
      previewProjectSettingLive({ fit_mode: e.target.value });
      saveProjectSettings({ fit_mode: e.target.value });
    });
    $("#edit-set-sub-style")?.addEventListener("change", (e) => {
      previewProjectSettingLive({ subtitle_style: e.target.value });
      saveProjectSettings({ subtitle_style: e.target.value });
    });
    $("#edit-set-sub-src")?.addEventListener("change", (e) => {
      previewProjectSettingLive({ subtitle_source: e.target.value });
      saveProjectSettings({ subtitle_source: e.target.value });
    });
    $("#edit-duck-db")?.addEventListener("input", (e) => {
      $("#edit-duck-val").textContent = e.target.value;
      if (edit.project) {
        edit.project.settings = { ...(edit.project.settings || {}), music_ducking_db: Number(e.target.value) };
        syncMediaAtTime(editLive.t, editLive.playing);
      }
    });
    $("#edit-duck-db")?.addEventListener("change", (e) => saveProjectSettings({ music_ducking_db: Number(e.target.value) }));

    // Inspektor vybraného klipu
    $("#insp-close")?.addEventListener("click", () => { edit.selectedItemId = null; renderEdit(); });
    const onTransitionChange = () => {
      const tr = $("#insp-transition").value;
      const trSec = Number($("#insp-transition-sec").value || 0.45);
      const it = previewClipEffectsLive({ transition: tr, transition_sec: trSec }, { seekToSelected: false });
      if (tr !== "none" && it) {
        startEditPlayback(Math.max(0, Number(it.start_sec || 0) - 0.35), { loopSelected: false });
      }
      saveSelectedClipEffects({ transition: tr, transition_sec: trSec });
    };
    $("#insp-transition")?.addEventListener("change", onTransitionChange);
    $("#insp-transition-sec")?.addEventListener("change", onTransitionChange);
    $("#insp-speed")?.addEventListener("change", (e) => {
      const v = Number(e.target.value);
      previewClipEffectsLive({ speed: v });
      saveSelectedClipEffects({ speed: v });
    });
    $("#insp-fit")?.addEventListener("change", (e) => {
      previewClipEffectsLive({ fit_mode: e.target.value });
      saveSelectedClipEffects({ fit_mode: e.target.value });
    });
    $("#insp-zoom")?.addEventListener("input", (e) => {
      const v = Number(e.target.value);
      $("#insp-zoom-val").textContent = v.toFixed(2);
      previewClipEffectsLive({ zoom: v });
    });
    $("#insp-zoom")?.addEventListener("change", (e) => saveSelectedClipEffects({ zoom: Number(e.target.value) }));
    $("#insp-cropx")?.addEventListener("input", (e) => {
      const v = Number(e.target.value);
      $("#insp-cropx-val").textContent = `${Math.round(v * 100)} %`;
      if ($("#insp-autoface")) $("#insp-autoface").checked = false;
      previewClipEffectsLive({ crop_x: v, auto_face_crop: false });
    });
    $("#insp-cropx")?.addEventListener("change", (e) => saveSelectedClipEffects({ crop_x: Number(e.target.value), auto_face_crop: false }));
    $("#insp-kb")?.addEventListener("change", (e) => {
      const val = e.target.value;
      const it = previewClipEffectsLive({ ken_burns: val });
      if (val !== "none" && it) {
        editLive.loopSelected = true;
        updateLoopBtnUI();
        startEditPlayback(Number(it.start_sec || 0), { loopSelected: true });
      }
      saveSelectedClipEffects({ ken_burns: val });
    });
    $("#insp-color")?.addEventListener("change", (e) => {
      previewClipEffectsLive({ color_preset: e.target.value });
      saveSelectedClipEffects({ color_preset: e.target.value });
    });
    $("#insp-brightness")?.addEventListener("input", (e) => {
      const v = Number(e.target.value);
      $("#insp-br-val").textContent = e.target.value;
      previewClipEffectsLive({ brightness: v });
    });
    $("#insp-brightness")?.addEventListener("change", (e) => saveSelectedClipEffects({ brightness: Number(e.target.value) }));
    $("#insp-contrast")?.addEventListener("input", (e) => {
      const v = Number(e.target.value);
      $("#insp-ct-val").textContent = v.toFixed(2);
      previewClipEffectsLive({ contrast: v });
    });
    $("#insp-contrast")?.addEventListener("change", (e) => saveSelectedClipEffects({ contrast: Number(e.target.value) }));
    $("#insp-saturation")?.addEventListener("input", (e) => {
      const v = Number(e.target.value);
      $("#insp-sat-val").textContent = v.toFixed(2);
      previewClipEffectsLive({ saturation: v });
    });
    $("#insp-saturation")?.addEventListener("change", (e) => saveSelectedClipEffects({ saturation: Number(e.target.value) }));
    $("#insp-volume")?.addEventListener("input", (e) => {
      const v = Number(e.target.value);
      $("#insp-vol-val").textContent = String(Math.round(v * 100));
      previewClipEffectsLive({ volume: v }, { seekToSelected: false });
    });
    $("#insp-volume")?.addEventListener("change", (e) => saveSelectedClipEffects({ volume: Number(e.target.value) }));
    $("#insp-autoface")?.addEventListener("change", (e) => {
      const patch = { auto_face_crop: e.target.checked, crop_x: e.target.checked ? null : Number($("#insp-cropx").value) };
      previewClipEffectsLive(patch);
      saveSelectedClipEffects(patch);
    });
    $("#insp-muted")?.addEventListener("change", (e) => {
      previewClipEffectsLive({ muted: e.target.checked }, { seekToSelected: false });
      saveSelectedClipEffects({ muted: e.target.checked });
    });

    $("#insp-rotate")?.addEventListener("change", (e) => {
      previewClipEffectsLive({ rotate: Number(e.target.value) });
      saveSelectedClipEffects({ rotate: Number(e.target.value) });
    });
    $("#insp-sharpen")?.addEventListener("input", (e) => { $("#insp-sharp-val").textContent = String(Math.round(Number(e.target.value) * 100)); });
    $("#insp-sharpen")?.addEventListener("change", (e) => saveSelectedClipEffects({ sharpen: Number(e.target.value) }));
    for (const [id, key] of [["#insp-fadein", "audio_fade_in"], ["#insp-fadeout", "audio_fade_out"]]) {
      $(id)?.addEventListener("change", (e) => saveSelectedClipEffects({ [key]: clampNum(Number(e.target.value) || 0, 0, 5) }));
    }
    $$("#insp-toggles [data-fx]").forEach((el) => el.addEventListener("change", () => {
      const patch = { [el.dataset.fx]: el.checked };
      previewClipEffectsLive(patch);
      saveSelectedClipEffects(patch);
    }));
    $("#edit-set-sub-pos")?.addEventListener("change", (e) => {
      previewProjectSettingLive({ subtitle_position: e.target.value });
      saveProjectSettings({ subtitle_position: e.target.value });
    });
    $("#edit-set-fadeout")?.addEventListener("change", (e) => saveProjectSettings({ fade_out_sec: Number(e.target.value) }));
    $("#edit-set-norm")?.addEventListener("change", (e) => saveProjectSettings({ normalize_audio: e.target.checked }));
    $("#edit-music-loop")?.addEventListener("change", (e) => saveProjectSettings({ music_loop: e.target.checked }));
    $("#edit-check-toggle")?.addEventListener("click", (e) => {
      const hidden = $("#edit-check-list").classList.toggle("hidden");
      e.currentTarget.setAttribute("aria-expanded", String(!hidden));
    });

    // Split-screen spojit / rozdělit
    $("#edit-combine-split")?.addEventListener("click", async (e) => {
      if (!edit.project || !edit.selectedSplitIds) return;
      const ordered = edit.project.items.map((x) => x.id).filter((id) => edit.selectedSplitIds.has(id));
      if (ordered.length < 2 || ordered.length > 3) return;
      await withBusy(e.currentTarget, async () => {
        try {
          const res = await apiJson(`/api/projects/${edit.project.id}/split-combine`, {
            method: "POST",
            body: JSON.stringify({ item_ids: ordered }),
          });
          edit.selectedSplitIds.clear();
          edit.selectedItemId = res.item_id;
          edit.project = res.project;
          showToast(`Spojeno ${ordered.length} záběrů vedle sebe.`);
          await loadEditProjects();
          renderEdit();
        } catch (err) {
          showToast(err.message, "err");
        }
      });
    });
    $("#insp-unsplit")?.addEventListener("click", async (e) => {
      if (!edit.selectedItemId) return;
      await withBusy(e.currentTarget, async () => {
        try {
          const res = await apiJson(`/api/clip-items/${edit.selectedItemId}/unsplit`, { method: "POST" });
          edit.project = res.project;
          showToast("Split-screen rozdělen zpět na samostatné záběry.");
          await loadEditProjects();
          renderEdit();
        } catch (err) {
          showToast(err.message, "err");
        }
      });
    });

    // Textové vrstvy
    $("#edit-overlay-form")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!edit.project) return;
      const txt = ($("#ov-text").value || "").trim();
      if (!txt) return showToast("Zadejte text nadpisu nebo popisku.", "err");
      try {
        const startSec = Number($("#ov-start").value || 0);
        const endSec = Number($("#ov-end").value || 3);
        const res = await apiJson(`/api/projects/${edit.project.id}/overlays`, {
          method: "POST",
          body: JSON.stringify({
            text: txt,
            start_sec: startSec,
            end_sec: endSec,
            position: $("#ov-pos").value,
            style: $("#ov-style").value,
            color: $("#ov-color").value || "#FFFFFF",
          }),
        });
        $("#ov-text").value = "";
        edit.project = res.project;
        if (!editLive.playing && (editLive.t < startSec || editLive.t > endSec)) {
          const ovLen = Math.max(0.2, endSec - startSec);
          editLive.t = Math.min(Number(res.project.total_sec || 0), startSec + Math.min(0.2, ovLen / 2));
        }
        renderEdit();
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    // Dabing / Voiceover
    $("#edit-vo-file")?.addEventListener("change", async (e) => {
      const f = e.target.files && e.target.files[0];
      e.target.value = "";
      if (!f) return;
      const pid = edit.project ? edit.project.id : (await ensureEditProject());
      const fd = new FormData();
      fd.append("file", f, f.name);
      showToast(`Nahrávám a přepisuji dabing „${f.name}“…`);
      try {
        const res = await fetch(`/api/projects/${pid}/voiceovers/upload?transcribe=true`, { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        edit.project = data.project;
        showToast(`Dabing připojen (${(data.voiceover.transcript || []).length} vět v přepisu).`);
        renderEdit();
      } catch (err) {
        showToast(err.message, "err");
      }
    });
    $("#edit-vo-path")?.addEventListener("click", async () => {
      const path = prompt("Celá cesta k audio souboru s dabingem (wav, mp3, m4a…):", "");
      if (!path || !path.trim()) return;
      const pid = edit.project ? edit.project.id : (await ensureEditProject());
      showToast("Připojuji a přepisuji dabing…");
      try {
        const res = await apiJson(`/api/projects/${pid}/voiceovers`, {
          method: "POST",
          body: JSON.stringify({ path: path.trim(), transcribe: true }),
        });
        edit.project = res.project;
        showToast("Dabing připojen.");
        renderEdit();
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    // Finální render MP4
    $("#edit-render-start")?.addEventListener("click", (e) => startFinalRender(e.currentTarget));
    $("#edit-render-stop")?.addEventListener("click", async () => renderFinalStatus(await apiJson("/api/render/stop", { method: "POST" })));
    pollFinalRender();
  }

  // --- Vylepšit starší soubory (texty, ostrost, řeč) ---
  const improveUi = { timer: null };

  function renderImprove(st) {
    const cs = (n) => Number(n || 0).toLocaleString("cs-CZ");
    const o = st.ocr;
    const show = Boolean(o.pending || o.running || o.error || !o.installed || st.photos || st.transcripts);
    $("#improve-panel").classList.toggle("hidden", !show);
    $("#improve-ocr").classList.toggle("hidden", o.installed && !o.pending && !o.running && !o.processed && !o.error);
    $("#improve-ocr-line").textContent = !o.installed
      ? "Čtení textů není nainstalované. Spusťte znovu setup.bat."
      : o.running ? `Čtu ${cs(o.processed)} hotovo, zbývá ${cs(o.pending)}. ${o.current || ""}`
      : o.error ? o.error
      : o.pending ? `${cs(o.pending)} souborů četl model bez českých písmen. Nový umí ě, š, č, ř i drobné písmo.`
      : `Hotovo, opravených textů: ${cs(o.changed)}.`;
    const ob = $("#improve-ocr-btn");
    ob.textContent = o.running ? "Zastavit" : "Přečíst znovu";
    ob.dataset.act = o.running ? "stop" : "start";
    ob.classList.toggle("hidden", !o.installed || (!o.running && !o.pending));
    $("#improve-photos").classList.toggle("hidden", !st.photos);
    $("#improve-photos-line").textContent = `${cs(st.photos)} fotek. Nové měření pozná i rozmazání pohybem a mírné rozostření.`;
    $("#improve-speech").classList.toggle("hidden", !st.transcripts);
    $("#improve-speech-line").textContent = `${cs(st.transcripts)} videí s řečí. Trvá to nejdéle, dosavadní přepis platí do hotového nového.`;
  }

  async function pollImprove() {
    clearTimeout(improveUi.timer);
    if ($("#index-modal").classList.contains("hidden")) return;
    let running = false;
    try {
      const st = await apiJson("/api/improve");
      renderImprove(st);
      running = st.ocr.running;
    } catch (_) {
      $("#improve-panel").classList.add("hidden");
    }
    improveUi.timer = setTimeout(pollImprove, running ? 1500 : 15000);
  }

  function bindImproveEvents() {
    const run = (sel, fn) => $(sel).addEventListener("click", (e) => withBusy(e.currentTarget, async () => {
      try {
        await fn();
      } catch (err) {
        showToast(err.message, "err");
      }
      pollImprove();
    }));
    run("#improve-ocr-btn", () => apiJson(`/api/ocr/refresh${$("#improve-ocr-btn").dataset.act === "stop" ? "/stop" : ""}`, { method: "POST" }));
    run("#improve-photos-btn", async () => {
      const r = await apiJson("/api/analysis/redo-photos", { method: "POST" });
      showToast(`Přeměřuji ${r.queued.toLocaleString("cs-CZ")} fotek na pozadí.${r.started ? "" : " Začne to, až skončí indexace."}`);
      pollAnalysisStatus();
    });
    run("#improve-speech-btn", async () => {
      if (!confirm("Přepsat znovu řeč ve všech videích? U velkého archivu to může trvat hodiny, běží to ale na pozadí a jde to pozastavit.")) return;
      const r = await apiJson("/api/ai-text/redo-transcripts", { method: "POST" });
      showToast(`Ve frontě je ${plural(r.queued, "video", "videa", "videí")}.${r.started ? "" : " Začne to, až skončí indexace."}`);
      pollAiStatus();
    });
  }

  // --- Nápověda ---

  function filterHelp() {
    const q = foldText($("#help-search").value);
    let hits = 0;
    $$("#help-body .help-sec").forEach((d) => {
      const hit = !q || q.split(/\s+/).every((w) => foldText(d.textContent).includes(w));
      d.classList.toggle("hidden", !hit);
      if (q) d.open = hit;
      if (hit) hits += 1;
    });
    $("#help-none").classList.toggle("hidden", hits > 0);
  }

  function openHelp(section) {
    const dlg = $("#help-dialog");
    $("#help-search").value = "";
    filterHelp();
    const id = section || { map: "mapa", people: "lide", objects: "predmety", edit: "strih", collections: "telefon", duplicates: "duplicity" }[state.tab]
      || (state.status && !state.status.stats.total_files ? "zacatek" : "hledani");
    $$("#help-body .help-sec").forEach((d) => { d.open = d.id === `help-${id}`; });
    if (!dlg.open) dlg.showModal();
    $(`#help-${id}`)?.scrollIntoView({ block: "start" });
  }

  function bindHelpEvents() {
    const dlg = $("#help-dialog");
    $$("[data-help]").forEach((b) => b.addEventListener("click", () => openHelp(b.dataset.help)));
    $("#help-search").addEventListener("input", filterHelp);
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e) => {
        const r = dlg.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let pressed = false;
      dlg.addEventListener("pointerdown", (e) => { pressed = outside(e); });
      dlg.addEventListener("pointerup", (e) => { if (pressed && outside(e)) dlg.close(); });
    }
    document.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey || dlg.open) return;
      if (e.target instanceof HTMLElement && (e.target.isContentEditable || e.target.matches("input, textarea, select"))) return;
      if (document.querySelector(".modal-backdrop:not(.hidden)") || !$("#lightbox-modal").classList.contains("hidden")) return;
      if (e.key === "?") {
        e.preventDefault();
        openHelp("");
      } else if (e.key === "/") {
        e.preventDefault();
        if (state.tab !== "gallery") switchTab("gallery");
        $("#search-input").focus();
        $("#search-input").select();
      }
    });
  }

  async function init() {
    bindEvents();
    watchTopbar();
    bindHelpEvents();
    bindImproveEvents();
    bindMcpEvents();
    bindToolsEvents();
    bindEditEvents();
    bindStrihAiEvents();
    bindPhase3EditEvents();
    bindPhoneEvents();
    bindAlbumEvents();
    loadScopes().then(loadAlbumMembers).catch(() => {});
    bindCustomObjectEvents();
    loadActiveEditProject().catch(() => {});
    loadCustomObjects();
    await Promise.all([loadStatus(), loadFacets()]);
    pollIndexStatus();    // indexace mohla běžet už před otevřením stránky
    pollAiStatus();       // stejně tak AI popisy a přepis řeči na pozadí
    pollAnalysisStatus(); // analýza záběrů a zvuků na pozadí
    pollBgJobsWatch();    // hlídá i úlohy spuštěné 25 s po startu serveru nebo hledání předmětů
    // První spuštění: archiv ještě není nastavený a nic není zaindexováno → rovnou nabídnout výběr složky.
    const st = state.status;
    if (st && !(st.sources || []).length && !st.stats.total_files) {
      openSettingsModal();
    }
    await runSearch(true);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
