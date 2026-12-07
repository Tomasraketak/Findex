/* ============================================================================
   Findex — Frontend logika (čistý vanilla JS, 100 % offline)
   ============================================================================ */

(() => {
  "use strict";

  const state = {
    tab: "gallery",
    status: null,
    facets: { objects: [], persons: [], locations: [], folders: [] },
    search: {
      q: "",
      mode: "all",
      media_type: "all",
      date_from: "",
      date_to: "",
      location: "",
      folder: "",
      objects: [],
      person_ids: [],
      sort: "relevance",
      limit: 60,
      offset: 0,
      total: 0,
      items: [],
    },
    people: {
      items: [],
      mergeMode: false,
      mergeSelection: [],
    },
    duplicates: {
      groups: [],
      summary: null,
    },
    lightboxIndex: -1,
    lightboxDetail: null,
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
    box.appendChild(el);
    setTimeout(() => el.remove(), 3400);
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errBody = await res.json();
        detail = errBody.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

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
    if (!btn || btn.disabled) return;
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

  function thumbUrl(rel) {
    return rel ? `/thumbs/${encodeURI(rel)}` : "";
  }

  function faceUrl(rel) {
    return rel ? `/faces/${encodeURI(rel)}` : "";
  }

  // --- Navigace záložek ---

  function switchTab(tabName) {
    state.tab = tabName;
    $$(".nav-tab").forEach((btn) => btn.classList.toggle("active", btn.dataset.tab === tabName));
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${tabName}`));
    if (tabName === "people") {
      loadPeople();
    } else if (tabName === "duplicates") {
      loadDuplicates();
    }
  }

  // --- Stav systému a HDD ---

  async function loadStatus() {
    try {
      const data = await apiJson("/api/status");
      state.status = data;
      const s = data.stats;
      $("#header-stats").textContent = `${s.photos.toLocaleString("cs-CZ")} fotek · ${s.videos.toLocaleString("cs-CZ")} videí · ${s.total_size_human}`;
      $("#nav-people-count").textContent = s.persons;
      $("#nav-dups-count").textContent = s.duplicate_groups;
      updateGalleryOnboarding();

      const pill = $("#hdd-status-btn");
      const txt = $("#hdd-status-text");
      if (data.archive.connected) {
        pill.classList.remove("disconnected");
        pill.classList.add("connected");
        const shortPath = data.archive.volume_label || data.archive.resolved_path || "HDD";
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

  function renderFacets() {
    // Lokace
    const locSel = $("#filter-location");
    const prevLoc = state.search.location;
    locSel.innerHTML = '<option value="">Všechny lokace</option>';
    for (const loc of state.facets.locations || []) {
      const opt = document.createElement("option");
      opt.value = loc.label;
      opt.textContent = `${loc.label} (${loc.count})`;
      locSel.appendChild(opt);
    }
    locSel.value = prevLoc;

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
    for (const p of persons) {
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
        runSearch(true);
      });
    }
    if (state.search.location) {
      addChip(`Lokace: ${state.search.location}`, () => {
        state.search.location = "";
        $("#filter-location").value = "";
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

  async function runSearch(reset = true) {
    const seq = ++searchSeq;
    if (reset) {
      state.search.offset = 0;
      state.search.items = [];
    }
    renderActiveFilterChips();

    const params = new URLSearchParams();
    if (state.search.q) params.set("q", state.search.q);
    params.set("mode", state.search.mode);
    params.set("media_type", state.search.media_type);
    if (state.search.date_from) params.set("date_from", state.search.date_from);
    if (state.search.date_to) params.set("date_to", state.search.date_to);
    if (state.search.location) params.set("location", state.search.location);
    if (state.search.folder) params.set("folder", state.search.folder);
    if (state.search.objects.length) params.set("objects", state.search.objects.join(","));
    if (state.search.person_ids.length) params.set("person_ids", state.search.person_ids.join(","));
    params.set("sort", state.search.sort);
    params.set("limit", String(state.search.limit));
    params.set("offset", String(state.search.offset));

    try {
      const data = await apiJson(`/api/search?${params.toString()}`);
      // Rychlé klikání po filtrech: pozdě doražená odpověď staršího dotazu nesmí přepsat novější výsledky.
      if (seq !== searchSeq) return;
      state.search.total = data.total;
      if (reset) {
        state.search.items = data.items;
      } else {
        state.search.items = state.search.items.concat(data.items);
      }
      renderMediaGrid(reset);
      const shown = state.search.items.length;
      const aiFlag = state.search.q && data.visual_active ? '<span class="ai-flag">SigLIP 2 aktivní</span>' : "";
      $("#results-count").innerHTML =
        `<strong>${data.total.toLocaleString("cs-CZ")}</strong> položek` +
        (shown < data.total ? ` · zobrazeno ${shown.toLocaleString("cs-CZ")}` : "") +
        aiFlag;
      $("#load-more-wrap").classList.toggle("hidden", shown >= data.total);
      $("#gallery-empty").classList.toggle("hidden", data.total > 0 || Boolean(state.status && !state.status.stats.total_files));
    } catch (e) {
      if (seq === searchSeq) showToast(`Chyba vyhledávání: ${e.message}`, "err");
    }
  }

  function renderMediaGrid(reset) {
    const grid = $("#media-grid");
    if (reset) grid.innerHTML = "";
    const startIdx = reset ? 0 : grid.children.length;

    for (let i = startIdx; i < state.search.items.length; i++) {
      const item = state.search.items[i];
      const card = document.createElement("article");
      card.className = "media-card";
      card.dataset.idx = String(i);

      const isVideo = item.media_type === "video";
      const seg = item.matched_segment;
      const extraSegs = (item.matched_segments || []).length - 1;
      const dateShort = item.taken_at ? item.taken_at.slice(0, 10) : "";

      let topLeftBadge = "";
      if (isVideo) {
        topLeftBadge = `<span class="badge-tl">${icon("film")}${escHtml(item.duration_str || "Video")}</span>`;
      }

      let bottomLeftBadge = "";
      if (isVideo && seg) {
        const extra = extraSegs > 0 ? ` (+${extraSegs})` : "";
        bottomLeftBadge = `<span class="badge-bl">${icon("play")}${escHtml(seg.time_range)}${extra}</span>`;
      }

      let topRightBadge = "";
      if (item.score !== null && item.score !== undefined && state.search.q) {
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
        </div>
        <div class="card-body">
          <div class="card-title" title="${escHtml(item.rel_path)}">${escHtml(item.filename)}</div>
          <div class="card-sub">
            <span>${escHtml(dateShort || "Bez data")}</span>
            <span>${escHtml(item.location || item.folder || "")}</span>
          </div>
          ${tagsHtml ? `<div class="card-tags">${tagsHtml}</div>` : ""}
        </div>
      `;
      card.tabIndex = 0;
      card.setAttribute("aria-label", `${item.filename}${dateShort ? ", " + dateShort : ""}`);
      card.addEventListener("click", () => openLightboxByIndex(i));
      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openLightboxByIndex(i);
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
    const matchedStart = item.matched_segment ? item.matched_segment.start_sec : 0;
    const matchedSegments = item.matched_segments || [];
    await openLightboxByMediaId(item.id, matchedStart, matchedSegments, true);
  }

  async function openLightboxByMediaId(mediaId, seekSec = 0, matchedSegments = [], showNav = false) {
    try {
      const detail = await apiJson(`/api/media/${mediaId}`);
      if (!showNav) state.lightboxIndex = -1;
      state.lightboxDetail = detail;
      renderLightbox(detail, seekSec, matchedSegments, showNav);
      $("#lightbox-modal").classList.remove("hidden");
    } catch (e) {
      showToast(`Nelze načíst detail: ${e.message}`, "err");
    }
  }

  function renderLightbox(d, seekSec = 0, matchedSegments = [], showNav = false) {
    $("#lb-prev").classList.toggle("hidden", !showNav || state.lightboxIndex <= 0);
    $("#lb-next").classList.toggle("hidden", !showNav || state.lightboxIndex >= state.search.items.length - 1);

    const stage = $("#lb-stage");
    stage.innerHTML = "";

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
        stage.appendChild(video);
      } else {
        const img = document.createElement("img");
        img.id = "lb-preview-img";
        img.src = thumbUrl(d.thumb_rel_path);
        img.alt = d.filename;
        stage.appendChild(img);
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
        if (d.thumb_rel_path) img.src = thumbUrl(d.thumb_rel_path);
      };
      stage.appendChild(img);
      if (!d.hdd_connected) {
        const note = document.createElement("div");
        note.className = "lb-offline-note";
        note.textContent = "Offline WebP náhled ze SSD (externí HDD je odpojen)";
        stage.appendChild(note);
      }
    }

    $("#lb-filename").textContent = d.filename;
    $("#lb-relpath").textContent = d.rel_path;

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
    }

    const btnCopy = document.createElement("button");
    btnCopy.className = d.hdd_connected ? "btn-ghost" : "btn-primary";
    btnCopy.textContent = "Zkopírovat cestu";
    btnCopy.onclick = () => copyText(d.abs_path || d.rel_path, "Cesta zkopírována");
    actionsWrap.appendChild(btnCopy);

    // Metadata tabulka
    const sourceLabels = { exif: "EXIF", video_meta: "Video", filename: "Název souboru", mtime: "Datum souboru" };
    const metaRows = [
      ["Typ", d.media_type === "video" ? `Video (${d.duration_str || "00:00"})` : "Fotografie"],
      ["Datum", d.taken_at ? `${d.taken_at} (${sourceLabels[d.taken_at_source] || d.taken_at_source || ""})` : "–"],
      ["Rozlišení", d.width && d.height ? `${d.width} × ${d.height} px` : "–"],
      ["Velikost", `${d.file_size_human} (${Number(d.file_size || 0).toLocaleString("cs-CZ")} B)`],
      ["Lokace", d.location || "–"],
      ["Fotoaparát", d.camera_model || "–"],
    ];
    if (d.gps_lat != null && d.gps_lon != null) {
      metaRows.push(["GPS", `${Number(d.gps_lat).toFixed(5)}, ${Number(d.gps_lon).toFixed(5)}`]);
    }
    $("#lb-meta-grid").innerHTML = metaRows
      .map(([k, v]) => `<dt>${escHtml(k)}</dt><dd>${escHtml(v)}</dd>`)
      .join("");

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

    // Osoby
    const personsSec = $("#lb-persons-section");
    const personsEl = $("#lb-persons");
    if (d.persons && d.persons.length) {
      personsSec.classList.remove("hidden");
      personsEl.innerHTML = "";
      for (const p of d.persons) {
        const btn = document.createElement("button");
        btn.className = "lb-person-pill";
        btn.innerHTML = `
          ${p.crop_rel_path ? `<img src="${faceUrl(p.crop_rel_path)}" alt="" />` : ""}
          <span>${escHtml(p.name)}</span>
        `;
        if (p.person_id) {
          btn.onclick = () => {
            closeLightbox();
            filterByPerson(p.person_id);
          };
        }
        personsEl.appendChild(btn);
      }
    } else {
      personsSec.classList.add("hidden");
    }

    // Objekty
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
  }

  function closeLightbox() {
    const vp = $("#lb-video-player");
    if (vp) vp.pause();
    $("#lightbox-modal").classList.add("hidden");
    state.lightboxIndex = -1;
    state.lightboxDetail = null;
  }

  function filterByPerson(personId) {
    state.search.person_ids = [personId];
    switchTab("gallery");
    renderSidebarPersons();
    runSearch(true);
  }

  // --- Záložka Lidé ---

  async function loadPeople() {
    const includeHidden = $("#toggle-hidden-people").checked;
    try {
      const data = await apiJson(`/api/persons?include_hidden=${includeHidden}`);
      state.people.items = data.persons || [];
      renderPeopleGrid();
    } catch (e) {
      showToast(`Chyba načtení osob: ${e.message}`, "err");
    }
  }

  function renderPeopleGrid() {
    const grid = $("#people-grid");
    const q = ($("#people-search-input").value || "").trim().toLowerCase();
    const list = state.people.items.filter((p) => !q || p.name.toLowerCase().includes(q));

    $("#people-empty").classList.toggle("hidden", list.length > 0);
    grid.innerHTML = "";

    for (const p of list) {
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
        <button type="button" class="person-avatar-btn" title="Zobrazit všechny fotky a videa">
          ${
            p.cover_crop
              ? `<img class="person-avatar" src="${faceUrl(p.cover_crop)}" alt="${escHtml(p.name)}" loading="lazy" />`
              : `<div class="person-avatar"></div>`
          }
        </button>
        <div class="person-name">${escHtml(p.name)}</div>
        <div class="person-counts">${p.photo_count} fotek · ${p.video_count} videí</div>
        <div class="person-card-actions">
          <button type="button" class="btn-card-sm act-rename">Přejmenovat</button>
          <button type="button" class="btn-card-sm act-hide">${p.is_hidden ? "Obnovit" : "Skrýt šum"}</button>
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
          filterByPerson(p.id);
        }
      };

      card.querySelector(".person-avatar-btn").onclick = handlePrimaryClick;
      if (state.people.mergeMode) {
        card.onclick = (e) => {
          if (e.target.closest(".person-card-actions")) return;
          handlePrimaryClick();
        };
      }

      card.querySelector(".act-rename").onclick = () => openRenameModal(p);
      card.querySelector(".act-hide").onclick = async () => {
        try {
          await apiJson(`/api/persons/${p.id}`, {
            method: "PATCH",
            body: JSON.stringify({ is_hidden: !p.is_hidden }),
          });
          showToast(p.is_hidden ? "Osoba obnovena" : "Shluk skryt jako šum");
          await Promise.all([loadPeople(), loadFacets(), loadStatus()]);
        } catch (e) {
          showToast(e.message, "err");
        }
      };

      grid.appendChild(card);
    }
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

  function openRenameModal(person) {
    $("#rename-person-id").value = String(person.id);
    $("#rename-person-input").value = person.name;
    $("#rename-modal").classList.remove("hidden");
    setTimeout(() => $("#rename-person-input").focus(), 40);
  }

  // --- Záložka Duplicity (přísně READ-ONLY) ---

  async function loadDuplicates() {
    const level = $("#dup-level-filter").value;
    const qs = level ? `?match_level=${encodeURIComponent(level)}` : "";
    try {
      const data = await apiJson(`/api/duplicates${qs}`);
      state.duplicates = data;
      const s = data.summary;
      $("#kpi-dup-groups").textContent = s.group_count.toLocaleString("cs-CZ");
      $("#kpi-dup-files").textContent = s.total_duplicate_files.toLocaleString("cs-CZ");
      $("#kpi-dup-wasted").textContent = s.wasted_human;
      $("#kpi-dup-split").textContent = `${s.exact_binary_groups} / ${s.metadata_size_groups}`;
      renderDuplicatesList(data.groups || []);
    } catch (e) {
      showToast(`Chyba načtení duplicit: ${e.message}`, "err");
    }
  }

  function renderDuplicatesList(groups) {
    const list = $("#dup-list");
    $("#dup-empty").classList.toggle("hidden", groups.length > 0);
    list.innerHTML = "";
    const connected = Boolean(state.status && state.status.archive && state.status.archive.connected);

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
          <div class="dup-wasted">Navíc zabírá <strong>${escHtml(g.wasted_human)}</strong></div>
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
            <div class="dup-path">${escHtml(it.rel_path)}</div>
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

  function openSettingsModal() {
    const cfg = (state.status && state.status.config) || {};
    $("#cfg-archive-root").value = cfg.archive_root || "";
    $("#cfg-volume-label").value = cfg.archive_volume_label || "";
    $("#cfg-subpath").value = cfg.archive_subpath || "";
    $("#cfg-marker-file").value = cfg.archive_marker_file || "";
    updatePickedPath();
    const arch = (state.status && state.status.archive) || {};
    $("#cfg-status-box").textContent = arch.message || "–";
    $("#cfg-status-box").classList.toggle("ok", Boolean(arch.connected));
    $("#settings-modal").classList.remove("hidden");
  }

  function updatePickedPath() {
    const root = $("#cfg-archive-root").value.trim();
    const label = $("#cfg-volume-label").value.trim();
    $("#cfg-picked-path").textContent = root
      ? root + (label ? `  ·  svazek „${label}“` : "")
      : "Zatím nevybráno — klikněte a vyberte složku nebo disk";
  }

  async function saveArchiveConfig() {
    const res = await apiJson("/api/config/archive", {
      method: "POST",
      body: JSON.stringify({
        archive_root: $("#cfg-archive-root").value,
        archive_volume_label: $("#cfg-volume-label").value,
        archive_subpath: $("#cfg-subpath").value,
        archive_marker_file: $("#cfg-marker-file").value,
      }),
    });
    $("#cfg-status-box").textContent = res.archive.message;
    $("#cfg-status-box").classList.toggle("ok", Boolean(res.archive.connected));
    await loadStatus();
    showToast(res.archive.connected ? "Archiv nalezen a uložen" : "Nastavení uloženo (HDD momentálně odpojen)");
    return res;
  }

  async function pickArchiveFolder(btn) {
    await withBusy(btn, async () => {
      $("#cfg-picked-path").textContent = "Otevírám Průzkumník… (okno se může objevit za prohlížečem)";
      try {
        const res = await apiJson("/api/config/pick-folder", {
          method: "POST",
          body: JSON.stringify({ initial_dir: $("#cfg-archive-root").value }),
        });
        if (!res.selected) {
          updatePickedPath();
          return;
        }
        $("#cfg-archive-root").value = res.path;
        // Název svazku + podsložka: Findex disk najde i pod jiným písmenem jednotky.
        $("#cfg-volume-label").value = res.volume_label || "";
        $("#cfg-subpath").value = res.subpath || "";
        updatePickedPath();
        const saved = await saveArchiveConfig();
        if (saved.archive.connected && state.status && !state.status.stats.total_files) {
          $("#settings-modal").classList.add("hidden");
          openIndexModal();
        }
      } catch (err) {
        updatePickedPath();
        $("#cfg-advanced").open = true;
        showToast(`${err.message} — zadejte cestu ručně v Pokročilém nastavení.`, "err");
      }
    });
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

  /** Celkový průběh 0..1 — video váží jako 20 fotek, rozpracované video se počítá poměrem času. */
  function indexFraction(st) {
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

  let lastIndexStatus = null;

  function renderIndexStatus(st) {
    lastIndexStatus = st;
    if (hardwareInfo && st.running && st.accel) renderAccel(st);
    const running = Boolean(st.running);
    const finished = !running && ["done", "stopped", "error"].includes(st.stage);
    const indeterminate = running && ["starting", "scanning"].includes(st.stage);
    let frac = indexFraction(st);
    if (st.stage === "faces" || st.stage === "duplicates" || st.stage === "done") frac = 1;

    // Odhad zbývajícího času z rychlosti od začátku vlastního zpracování (bez procházení disku)
    let eta = "–";
    if (running && frac !== null && !indeterminate) {
      if (indexUi.procStart === null) {
        indexUi.procStart = st.elapsed_sec;
        indexUi.procDone0 = frac;
      }
      const spent = st.elapsed_sec - indexUi.procStart;
      const gained = frac - indexUi.procDone0;
      if (spent > 5 && gained > 0.005 && frac < 1) eta = "≈ " + fmtDuration((spent / gained) * (1 - frac));
    }

    // Lišta nahoře
    const btn = $("#btn-open-index");
    btn.classList.toggle("running", running);
    const pct = frac === null ? null : Math.floor(frac * 100);
    $("#index-btn-text").textContent = running ? (pct === null || indeterminate ? "Indexuji…" : `Indexuji ${pct} %`) : "Indexovat";
    const bar = $("#topbar-progress");
    bar.classList.toggle("hidden", !running);
    bar.classList.toggle("indeterminate", indeterminate);
    $("#topbar-progress-fill").style.width = `${pct || 0}%`;

    // Dialog
    const showProgress = running || finished;
    $("#index-idle").classList.toggle("hidden", showProgress);
    $("#index-progress").classList.toggle("hidden", !showProgress);
    $("#index-start").classList.toggle("hidden", running);
    $("#index-start").lastChild.textContent = finished ? "Spustit znovu" : "Spustit indexaci";
    $("#index-stop").classList.toggle("hidden", !running);
    $("#index-stop").disabled = st.stage === "stopping";
    $("#index-change-archive").disabled = running;
    $("#index-bg-note").classList.toggle("hidden", !running);

    let stageText = st.stage_label || "–";
    if (st.stage === "scanning" && st.scanned) stageText += ` (${st.scanned.toLocaleString("cs-CZ")} souborů)`;
    $("#index-stage").textContent = stageText;
    $("#index-percent").textContent = indeterminate || pct === null ? "" : `${pct} %`;
    const track = $("#index-track");
    track.classList.toggle("indeterminate", indeterminate);
    track.classList.toggle("done", st.stage === "done");
    $("#index-fill").style.width = `${pct || 0}%`;
    $("#index-current").textContent = st.current || " ";

    const n = (x) => Number(x || 0).toLocaleString("cs-CZ");
    $("#index-stat-photos").textContent = `${n(st.photos_done)} / ${n(st.photos_total)}`;
    $("#index-stat-videos").textContent = `${n(st.videos_done)} / ${n(st.videos_total)}`;
    $("#index-stat-skipped").textContent = n(st.skipped);
    $("#index-stat-errors").textContent = n(st.errors);
    $("#index-stat-elapsed").textContent = fmtDuration(st.elapsed_sec);
    $("#index-stat-eta").textContent = eta;

    const resBox = $("#index-result");
    resBox.classList.remove("ok", "err");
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
      resBox.textContent = (st.stage === "stopped" ? "Zastaveno. " : "Hotovo. ") + parts.join(" · ");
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
      indexUi.timer = setTimeout(pollIndexStatus, 1000);
    } else if (indexUi.wasRunning) {
      indexUi.wasRunning = false;
      indexUi.procStart = null;
      if (st.stage === "error") showToast(`Indexace selhala: ${st.error}`, "err");
      else showToast(st.stage === "stopped" ? "Indexace zastavena — příště naváže" : "Indexace dokončena");
      await Promise.all([loadStatus(), loadFacets()]);
      await runSearch(true);
      if (state.tab === "people") loadPeople();
      if (state.tab === "duplicates") loadDuplicates();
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
  }

  function openIndexModal() {
    const arch = (state.status && state.status.archive) || {};
    const cfg = (state.status && state.status.config) || {};
    $("#index-archive-path").textContent = arch.connected
      ? arch.resolved_path
      : (cfg.archive_root ? `${cfg.archive_root} (nepřipojeno)` : "Zatím nevybráno");
    $("#index-start").disabled = false;
    $("#index-modal").classList.remove("hidden");
    pollIndexStatus();
    loadHardware();
  }

  async function startIndexing(btn) {
    const arch = (state.status && state.status.archive) || {};
    if (!arch.connected) {
      showToast("Archiv není dostupný — nejdřív vyberte disk nebo složku.", "err");
      $("#index-modal").classList.add("hidden");
      openSettingsModal();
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
    $("#filter-date-from").addEventListener("change", (e) => {
      state.search.date_from = e.target.value;
      runSearch(true);
    });
    $("#filter-date-to").addEventListener("change", (e) => {
      state.search.date_to = e.target.value;
      runSearch(true);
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
    $("#btn-clear-filters").addEventListener("click", () => {
      state.search.q = "";
      state.search.mode = "all";
      state.search.media_type = "all";
      state.search.date_from = "";
      state.search.date_to = "";
      state.search.location = "";
      state.search.folder = "";
      state.search.objects = [];
      state.search.person_ids = [];
      $("#search-input").value = "";
      $("#btn-clear-search").classList.add("hidden");
      $("#filter-date-from").value = "";
      $("#filter-date-to").value = "";
      $("#filter-location").value = "";
      $("#filter-folder").value = "";
      $$("#media-type-seg .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.type === "all"));
      $$("#search-mode-toggle .mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === "all"));
      renderSidebarPersons();
      renderSidebarObjects();
      runSearch(true);
    });
    $("#btn-load-more").addEventListener("click", (e) =>
      withBusy(e.currentTarget, () => {
        state.search.offset = state.search.items.length;
        return runSearch(false);
      })
    );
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
    // Esc a klik mimo okno zavírají i dialogy nastavení a přejmenování (dřív zůstaly viset).
    const closeSettingsModal = () => $("#settings-modal").classList.add("hidden");
    const closeRenameModal = () => $("#rename-modal").classList.add("hidden");
    $("#settings-modal").addEventListener("click", (e) => {
      if (e.target.id === "settings-modal") closeSettingsModal();
    });
    $("#rename-modal").addEventListener("click", (e) => {
      if (e.target.id === "rename-modal") closeRenameModal();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (!$("#index-modal").classList.contains("hidden")) return $("#index-modal").classList.add("hidden");
        if (!$("#rename-modal").classList.contains("hidden")) return closeRenameModal();
        if (!$("#settings-modal").classList.contains("hidden")) return closeSettingsModal();
      }
      if ($("#lightbox-modal").classList.contains("hidden")) return;
      if (e.key === "Escape") closeLightbox();
      else if (e.key === "ArrowLeft" && state.lightboxIndex > 0) openLightboxByIndex(state.lightboxIndex - 1);
      else if (e.key === "ArrowRight" && state.lightboxIndex >= 0 && state.lightboxIndex < state.search.items.length - 1) {
        openLightboxByIndex(state.lightboxIndex + 1);
      }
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
    $("#btn-confirm-merge").addEventListener("click", (ev) => withBusy(ev.currentTarget, async () => {
      if (state.people.mergeSelection.length < 2) return;
      const [target_id, ...source_ids] = state.people.mergeSelection;
      try {
        const res = await apiJson("/api/persons/merge", {
          method: "POST",
          body: JSON.stringify({ target_id, source_ids }),
        });
        showToast(`Sloučeno ${res.merged} shluk(y) do „${res.target_name}“`);
        state.people.mergeMode = false;
        state.people.mergeSelection = [];
        updateMergeBanner();
        await Promise.all([loadPeople(), loadFacets(), loadStatus()]);
      } catch (e) {
        showToast(e.message, "err");
      }
    }).then(updateMergeBanner));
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

    // Rename modal
    const closeRename = () => $("#rename-modal").classList.add("hidden");
    $("#rename-close").addEventListener("click", closeRename);
    $("#rename-cancel").addEventListener("click", closeRename);
    $("#rename-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const pid = Number($("#rename-person-id").value);
      const name = $("#rename-person-input").value.trim();
      if (!name) return;
      try {
        await apiJson(`/api/persons/${pid}`, {
          method: "PATCH",
          body: JSON.stringify({ name }),
        });
        closeRename();
        showToast(`Osoba přejmenována na „${name}“`);
        await Promise.all([loadPeople(), loadFacets(), loadStatus()]);
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    // Duplicity
    $("#dup-level-filter").addEventListener("change", loadDuplicates);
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
        await Promise.all([loadDuplicates(), loadStatus()]);
      } catch (e) {
        showToast(e.message, "err");
      }
    }));

    // Nastavení HDD modal
    const closeSettings = () => $("#settings-modal").classList.add("hidden");
    $("#settings-close").addEventListener("click", closeSettings);
    $("#settings-cancel").addEventListener("click", closeSettings);
    $("#btn-pick-folder").addEventListener("click", (e) => pickArchiveFolder(e.currentTarget));

    // Indexace
    const closeIndexModal = () => $("#index-modal").classList.add("hidden");
    $("#btn-open-index").addEventListener("click", openIndexModal);
    $("#btn-empty-index").addEventListener("click", openIndexModal);
    $("#btn-empty-pick").addEventListener("click", openSettingsModal);
    $("#index-close").addEventListener("click", closeIndexModal);
    $("#index-cancel").addEventListener("click", closeIndexModal);
    $("#accel-refresh").addEventListener("click", () => loadHardware(true));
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
    $("#cfg-archive-root").addEventListener("input", updatePickedPath);
    $("#cfg-volume-label").addEventListener("input", updatePickedPath);
    $("#settings-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        await saveArchiveConfig();
      } catch (err) {
        showToast(err.message, "err");
      }
    });
  }

  async function init() {
    bindEvents();
    await Promise.all([loadStatus(), loadFacets()]);
    pollIndexStatus(); // indexace mohla běžet už před otevřením stránky
    // První spuštění: archiv ještě není nastavený a nic není zaindexováno → rovnou nabídnout výběr složky.
    const st = state.status;
    if (st && !st.config.archive_root && !st.config.archive_volume_label && !st.stats.total_files) {
      openSettingsModal();
    }
    await runSearch(true);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
