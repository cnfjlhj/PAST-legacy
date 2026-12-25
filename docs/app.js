(() => {
  "use strict";
  const data = window.PAST_DATA;
  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => [...document.querySelectorAll(selector)];
  const green = "#207768",
    coral = "#c85c49",
    ink = "#202728",
    muted = "#697773";
  const mono = '"SFMono-Regular",Consolas,monospace';
  const state = {
    task: "ac1",
    budget: "epoch",
    scene: 2,
    traceTask: "ac1",
    traceEpoch: 22,
    step: 0,
    caseId: "ac1-e22",
    tab: "program",
    detail: false,
    probeSeed: "A",
    probeContext: 0,
    traceAll: false,
    hidden: new Set(),
  };
  let timer = null,
    heroTimer = null,
    toastTimer = null,
    chartGeometry = null,
    keyboardX = 0;
  const prefersReducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
  let conceptUserPaused = prefersReducedMotion,
    conceptInView = false;
  const fmt = (n, digits = 6) => Number(n).toFixed(digits);
  const number = (n) => Number(n).toLocaleString("en-US");
  const label = (id) =>
    id === "policy-root" ? "root" : `p${Number(id.slice(7))}`;
  const text = (selector, value) => {
    $(selector).textContent = value;
  };

  function readState() {
    const p = new URL(location.href).searchParams;
    if (data.tasks.some((t) => t.id === p.get("task")))
      state.task = p.get("task");
    if (["epoch", "rollout"].includes(p.get("budget")))
      state.budget = p.get("budget");
    if (["A", "B", "C"].includes(p.get("probeSeed"))) state.probeSeed = p.get("probeSeed");
    const rawProbeContext = Number.parseInt(p.get("probeContext") || "", 10);
    if (Number.isInteger(rawProbeContext) && rawProbeContext >= 0 && rawProbeContext < 8) state.probeContext = rawProbeContext;
    if (/^[0-2]$/.test(p.get("scene") || "")) state.scene = Number(p.get("scene"));
    if (data.traces?.[p.get("traceTask")]) state.traceTask = p.get("traceTask");
    const rawTraceEpoch = Number.parseInt(p.get("traceEpoch") || "", 10);
    if (Number.isInteger(rawTraceEpoch) && rawTraceEpoch >= 0 && rawTraceEpoch < 50) state.traceEpoch = rawTraceEpoch;
    if (Object.hasOwn(data.cases, p.get("case"))) state.caseId = p.get("case");
    if (["program", "prompt", "response", "verifier"].includes(p.get("tab")))
      state.tab = p.get("tab");
    if (/^[0-3]$/.test(p.get("step") || "")) state.step = Number(p.get("step"));
  }

  function stateURL(anchor = null) {
    const url = new URL(location.href);
    Object.entries({
      task: state.task,
      budget: state.budget,
      probeSeed: state.probeSeed,
      probeContext: state.probeContext,
      scene: state.scene,
      traceTask: state.traceTask,
      traceEpoch: state.traceEpoch,
      case: state.caseId,
      tab: state.tab,
      step: state.step,
    }).forEach(([k, v]) => url.searchParams.set(k, v));
    if (anchor) url.hash = anchor;
    return url;
  }

  function saveState() {
    history.replaceState(null, "", stateURL());
  }

  function notify(message) {
    clearTimeout(toastTimer);
    text("#toast", message);
    $("#toast").hidden = false;
    toastTimer = setTimeout(() => {
      $("#toast").hidden = true;
    }, 2500);
  }

  const heroText = [
    ["Two histories accumulate.", "Training leaves a sequence of learned states. Discovery leaves verified solutions. Both histories can be retained, even though Current-only gives the next update only to the latest state."],
    ["The context has moved forward.", "Solutions found after an earlier state was created are now available. The state is unchanged, but its possible proposal context is different."],
    ["A new continuation.", "The earlier trainable state is restored and paired with the current Solution Archive. Fresh on-policy proposals support an update that creates a new child. The accumulated discoveries stay available."],
  ];
  function stopHeroPlayback() {
    clearInterval(heroTimer);
    heroTimer = null;
    const button = $("#hero-play");
    if (!button) return;
    button.innerHTML = '<svg class="icon" aria-hidden="true"><use href="#i-play"></use></svg>';
    button.title = "Play core idea";
    button.setAttribute("aria-label", "Play core idea");
  }
  function renderHeroScene(save = true) {
    const scene = data.heroScenes?.[state.scene];
    if (!scene) return;
    const image = $("#hero-scene-desktop"), source = $("#hero-scene-mobile");
    image.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(scene.desktop)}`;
    source.srcset = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(scene.mobile)}`;
    image.alt = `${heroText[state.scene][0]} ${heroText[state.scene][1]}`;
    text("#hero-scene-title", heroText[state.scene][0]);
    text("#hero-scene-copy", heroText[state.scene][1]);
    $$('[data-hero-scene]').forEach((button) => {
      const active = Number(button.dataset.heroScene) === state.scene;
      button.setAttribute("aria-selected", String(active));
      button.tabIndex = active ? 0 : -1;
    });
    if (save) saveState();
  }

  function setConceptRunning(running) {
    const panel = $("#distribution-compare"),
      button = $("#concept-play");
    if (!panel || !button) return;
    panel.classList.toggle("is-running", running);
    button.querySelector("use").setAttribute("href", running ? "#i-pause" : "#i-play");
    button.title = running ? "Pause conceptual comparison" : "Play conceptual comparison";
    button.setAttribute("aria-label", button.title);
    button.setAttribute("aria-pressed", String(running));
  }

  function initConceptMotion() {
    const panel = $("#distribution-compare");
    if (!panel) return;
    setConceptRunning(!conceptUserPaused);
    if (!("IntersectionObserver" in window)) {
      conceptInView = true;
      return;
    }
    const observer = new IntersectionObserver(([entry]) => {
      conceptInView = entry.isIntersecting;
      if (!conceptUserPaused) setConceptRunning(conceptInView && !document.hidden);
    }, { threshold: 0.08 });
    observer.observe(panel);
  }

  async function copy(value) {
    try {
      await navigator.clipboard.writeText(value);
      notify("Copied");
    } catch {
      const area = document.createElement("textarea");
      area.value = value;
      area.style.cssText = "position:fixed;left:-9999px;top:0";
      document.body.append(area);
      const previous = document.activeElement;
      area.select();
      let success = false;
      try {
        success = document.execCommand("copy");
      } catch {
        /* Permission denied. */
      }
      area.remove();
      previous?.focus({ preventScroll: true });
      notify(success ? "Copied" : "Clipboard unavailable in this browser");
    }
  }

  function download(value, filename) {
    const blob = new Blob([JSON.stringify(value, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function canvasContext(canvas) {
    const { width, height } = canvas.getBoundingClientRect();
    const ratio = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    return { ctx, width, height };
  }

  function drawTree(canvas, step) {
    const { ctx, width: w, height: h } = canvasContext(canvas);
    const compact = w < 360;
    const root = [compact ? 28 : 46, h * 0.56];
    const railStart = compact ? 72 : 118;
    const railEnd = w - (compact ? 24 : 52);
    const railY = h * 0.32;
    const child = [railEnd, h * 0.76];
    const showChild = step >= 2;

    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = `${compact ? 8 : 10}px ${mono}`;
    ctx.fillStyle = muted;
    ctx.fillText("POLICY ARCHIVE AT E21", (railStart + railEnd) / 2, railY - 31);
    ctx.fillText(compact ? "21 states" : "21 retained states created by prior updates", (railStart + railEnd) / 2, railY - 15);

    ctx.beginPath();
    ctx.moveTo(railStart, railY);
    ctx.lineTo(railEnd, railY);
    ctx.strokeStyle = "#c8d2cf";
    ctx.lineWidth = 1.2;
    ctx.stroke();

    for (let index = 1; index <= 21; index += 1) {
      const x = railStart + ((railEnd - railStart) * (index - 1)) / 20;
      const latest = index === 21;
      ctx.beginPath();
      ctx.arc(x, railY, latest ? (compact ? 6 : 8) : (compact ? 2.4 : 3.2), 0, Math.PI * 2);
      ctx.fillStyle = latest ? "#ffffff" : "#aebbb7";
      ctx.fill();
      if (latest) {
        ctx.strokeStyle = "#899793";
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
    }

    ctx.beginPath();
    ctx.moveTo(root[0] + 16, root[1] - 5);
    ctx.bezierCurveTo(railStart - 18, root[1] - 20, railStart - 12, railY + 7, railStart, railY);
    ctx.strokeStyle = "#c8d2cf";
    ctx.lineWidth = 1.2;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(root[0], root[1], compact ? 16 : 19, 0, Math.PI * 2);
    ctx.fillStyle = green;
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.font = `${compact ? 9 : 10}px ${mono}`;
    ctx.fillText("root", root[0], root[1] + 1);
    ctx.fillStyle = green;
    ctx.font = `${compact ? 8 : 10}px Arial,sans-serif`;
    ctx.fillText(compact ? "selected" : "selected historical state", root[0] + (compact ? 12 : 30), root[1] - 31);

    ctx.fillStyle = muted;
    ctx.font = `${compact ? 8 : 10}px Arial,sans-serif`;
    ctx.fillText(compact ? "latest p21" : "latest state: policy-0021", railEnd, railY + 22);

    if (showChild) {
      ctx.beginPath();
      ctx.moveTo(root[0] + 17, root[1] + 6);
      const mid = root[0] + (child[0] - root[0]) * 0.55;
      ctx.bezierCurveTo(mid, root[1] + 54, mid, child[1], child[0] - 13, child[1]);
      ctx.strokeStyle = coral;
      ctx.lineWidth = 2.2;
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(child[0] - 17, child[1] - 4);
      ctx.lineTo(child[0] - 11, child[1]);
      ctx.lineTo(child[0] - 17, child[1] + 4);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(child[0], child[1], compact ? 14 : 17, 0, Math.PI * 2);
      ctx.fillStyle = "#f9e8e2";
      ctx.fill();
      ctx.strokeStyle = coral;
      ctx.lineWidth = 1.8;
      ctx.stroke();
      ctx.fillStyle = coral;
      ctx.font = `${compact ? 8 : 10}px ${mono}`;
      ctx.fillText("p22", child[0], child[1] + 1);
      ctx.font = `${compact ? 8 : 10}px Arial,sans-serif`;
      ctx.fillText(step === 3 ? "verified at E22" : "new child of root", child[0], child[1] + (compact ? 27 : 31));
    }

    if (!compact && step === 1) {
      ctx.textAlign = "left";
      ctx.fillStyle = green;
      ctx.font = `10px ${mono}`;
      ctx.fillText("restore root adapter + matching optimizer", 24, h - 12);
    }
  }

  const selection = data.selection;
  const stages = [
    {
      kicker: "E21 / CONTINUATION DECISION",
      title: "After 21 updates, the root is selected again.",
      copy: "The latest retained state is policy-0021. ProgressEMA instead gives the next update to policy-root, preserving a continuation that Current-only would no longer choose.",
      facts: [
        ["Selected state", selection.selectedParent],
        ["Latest state", selection.latestAtDecision],
      ],
    },
    {
      kicker: "E21 / CROSS-TIME REVISIT",
      title: "Restore the learner. Keep the current archive.",
      copy: "PAST restores the root adapter and its matching optimizer while keeping the Solution Archive accumulated through E21. Training history moves backward; solution context does not.",
      facts: [
        ["Trainable state", "Adapter + optimizer"],
        ["Archive after direct", number(selection.archiveAfterDirect)],
      ],
    },
    {
      kicker: "E21 / TRAIN AND APPEND",
      title: "The historical state becomes a new child.",
      copy: "Sixty-four fresh candidates support the update. Their verified writeback grows the archive, and the updated root is appended as policy-0022 rather than overwriting any retained state.",
      facts: [
        ["Fresh candidates", number(selection.freshRollouts)],
        ["Archive after fresh", number(selection.archiveAfterFresh)],
      ],
    },
    {
      kicker: "E22 / VERIFIED STRATEGY SHIFT",
      title: "The child proposes a different search plan.",
      copy: "Direct evaluation of policy-0022 produces a verified candidate that bypasses the archive-provided start and scores a six-family portfolio before LP refinement. The AC1 frontier moves lower.",
      facts: [
        ["New frontier", fmt(selection.frontierAfter, 9)],
        ["Frontier change", `−${fmt(selection.frontierGain, 9)}`],
      ],
    },
  ];
  function renderStage() {
    const s = stages[state.step];
    text("#stage-kicker", s.kicker);
    text("#stage-title", s.title);
    text("#stage-copy", s.copy);
    $("#stage-facts").replaceChildren(
      ...s.facts.map(([key, value]) => {
        const div = document.createElement("div"),
          dt = document.createElement("dt"),
          dd = document.createElement("dd");
        dt.textContent = key;
        dd.textContent = value;
        div.append(dt, dd);
        return div;
      }),
    );
    $$("[data-step]").forEach((b) =>
      b.setAttribute(
        "aria-pressed",
        String(Number(b.dataset.step) === state.step),
      ),
    );
    $("#previous-step").disabled = state.step === 0;
    $("#next-step").disabled = state.step === 3;
    drawTree($("#replay-tree"), state.step);
  }

  function stopPlayback() {
    clearInterval(timer);
    timer = null;
    $("#play-replay use").setAttribute("href", "#i-play");
    $("#play-replay").setAttribute("aria-label", "Play continuation");
    $("#play-replay").title = "Play continuation";
  }

  function setStep(step) {
    stopPlayback();
    state.step = step;
    renderStage();
    saveState();
  }

  function currentTask() {
    return data.tasks.find((t) => t.id === state.task);
  }
  function visiblePoints(method) {
    return state.budget === "epoch"
      ? method.points.slice(0, 50)
      : method.points;
  }

  function renderDetailSections() {
    const setup = data.setup;
    const makeCell = (value, className = "") => {
      const cell = document.createElement("td");
      cell.textContent = value;
      if (className) cell.className = className;
      return cell;
    };
    $("#task-card-grid").replaceChildren(...setup.tasks.map((task) => {
      const article = document.createElement("article"), domain = document.createElement("span"), heading = document.createElement("h3"), copy = document.createElement("p"), direction = document.createElement("strong");
      article.className = "task-card"; domain.className = "task-domain";
      domain.textContent = task.domain; heading.textContent = task.name; copy.textContent = task.description; direction.textContent = task.direction;
      article.append(domain, heading, copy, direction);
      return article;
    }));
    $("#overview-rows").replaceChildren(...data.tasks.map((task) => {
      const row = document.createElement("tr"), past = task.methods.find((method) => method.id === "past_progress_ema"), baselines = task.methods.filter((method) => method.id !== "past_progress_ema"), sign = task.direction === "max" ? 1 : -1;
      const summary = (matched) => {
        const point = matched ? past.points.at(-1) : past.points[49];
        const baselinePoints = baselines.map((method) => matched ? method.points.at(-1) : method.points[49]);
        const bestBaseline = baselinePoints.reduce((best, item) => item.y * sign > best.y * sign ? item : best);
        const relation = Math.abs(point.y - bestBaseline.y) < 1e-9 ? "tie" : point.y * sign > bestBaseline.y * sign ? "ahead" : "behind";
        return `PAST ${fmt(point.y)} · ${relation}; best baseline ${fmt(bestBaseline.y)}`;
      };
      row.append(makeCell(task.label), makeCell(summary(false), "past-cell"), makeCell(summary(true), "past-cell"));
      return row;
    }));
    const protocol = [["Base model", setup.model], ["Context", setup.context], ["Outer loop", `${setup.epochs} epochs / 1 update each`], ["Direct batch", `${setup.parents} parents × ${setup.rolloutsPerParent} candidates`], ["Solution Archive", `≤ ${number(setup.solutionArchive)} states`], ["LoRA", setup.lora], ["Optimizer", setup.optimizer], ["ProgressEMA", setup.progressEMA]];
    $("#protocol-grid").replaceChildren(...protocol.flatMap(([key, value]) => {
      const dt = document.createElement("dt"), dd = document.createElement("dd");
      dt.textContent = key; dd.textContent = value; return [dt, dd];
    }));
    $("#selector-definitions").replaceChildren(...data.selectorDefinitions.map((item) => {
      const article = document.createElement("article"), name = document.createElement("strong"), copy = document.createElement("p");
      article.className = `definition-card ${item.id.includes("past") ? "definition-past" : ""}`;
      name.textContent = item.name; copy.textContent = item.description; article.append(name, copy); return article;
    }));
    const optimizer = data.optimizer;
    const optimizerRows = [
      ["Post-update mean reward", `+${fmt(optimizer.matching_minus_fresh_reward_mean, 4)}`],
      ["Valid-candidate rate", `+${fmt(optimizer.matching_minus_fresh_valid_rate, 4)}`],
      ["Best generated candidate", `+${optimizer.matching_minus_fresh_candidate_best.toExponential(2)}`],
      ["Retained archive frontier", `${optimizer.matching_retained_frontier_gap.toExponential(2)} · numerical tie`],
    ];
    $("#optimizer-rows").replaceChildren(...optimizerRows.map(([metric, value]) => {
      const row = document.createElement("tr"); row.append(makeCell(metric), makeCell(value, "past-cell")); return row;
    }));
    const replications = Object.values(data.replication || {});
    $("#replication").hidden = replications.length === 0;
    if (replications.length) {
      text("#replication-scope", "At 50 updates, PAST–ProgressEMA found a better solution than Current-only in each of the nine task–seed pairs. These are individual runs, not a confidence interval or a comparison at equal rollout counts.");
      $("#replication-rows").replaceChildren(...replications.flatMap((task) => task.lanes.map((lane) => {
        const row = document.createElement("tr");
        row.append(makeCell(task.label), makeCell(lane.lane), makeCell(fmt(lane.currentOnly)), makeCell(fmt(lane.progressEMA), "past-cell"), makeCell(`+${fmt(lane.difference)}`, "past-cell"));
        return row;
      })));
    }
    renderOpportunity();
    renderDiagnostics();
    renderComparison();
  }

  function renderOpportunity() {
    const seed = state.probeSeed || "A";
    const context = state.probeContext || 0;
    const labels = {base: "Base", epochs005: "E5", epochs015: "E15", epochs025: "E25", epochs035: "E35", epochs045: "E45"};
    const winners = data.opportunity.winners.filter((item) => item.seed === seed);
    const observations = data.opportunity.cells.filter((item) => item.seed === seed && item.group === context);
    text("#opportunity-seed-label", `seed ${seed}`);
    $$('[data-probe-seed]').forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.probeSeed === seed)));
    $("#probe-context").replaceChildren(...data.opportunity.contexts.map((item) => {
      const option = document.createElement("option"); option.value = item; option.textContent = `C${item}`; option.selected = item === context; return option;
    }));
    const sorted = [...observations].sort((a, b) => b.best - a.best);
    const observedBest = sorted[0];
    text("#context-verdict", `${labels[observedBest.policy]} produces the best observed candidate in C${context}.`);
    text("#context-copy", `${labels[observedBest.policy]} reaches ${fmt(observedBest.best, 6)}. The latest E45 checkpoint is ${observedBest.policy === "epochs045" ? "also the leader here" : `not the leader in this context (${fmt(observations.find((item) => item.policy === "epochs045").best, 6)})`}.`);
    const low = Math.min(...observations.map((item) => item.best)), high = Math.max(...observations.map((item) => item.best)), span = Math.max(high - low, 1e-9);
    $("#context-policies").replaceChildren(...observations.map((item) => {
      const row = document.createElement("div"), name = document.createElement("span"), track = document.createElement("i"), bar = document.createElement("b"), value = document.createElement("strong");
      row.className = item.policy === observedBest.policy ? "context-policy winner" : "context-policy"; name.textContent = labels[item.policy]; value.textContent = fmt(item.best, 6); bar.style.width = `${18 + ((item.best - low) / span) * 82}%`; track.append(bar); row.append(name, track, value); return row;
    }));
    $("#opportunity-policy-axis").replaceChildren(...data.opportunity.policies.map((policy) => { const span = document.createElement("span"); span.textContent = labels[policy]; return span; }));
    $("#opportunity-context-axis").replaceChildren(...data.opportunity.contexts.map((item) => { const span = document.createElement("span"); span.textContent = `C${item}`; return span; }));
    const grid = $("#opportunity-grid");
    grid.replaceChildren(...data.opportunity.policies.flatMap((policy) => data.opportunity.contexts.map((item) => {
      const winner = winners.find((candidate) => candidate.policy === policy && candidate.group === item);
      const cell = document.createElement("div"), probability = winner?.probability || 0;
      cell.className = "opportunity-cell"; cell.setAttribute("role", "gridcell"); cell.textContent = `${Math.round(probability * 100)}%`;
      cell.title = `${labels[policy]} × context C${item}: ${probability.toFixed(4)} winner probability`;
      cell.style.setProperty("--heat", String(Math.min(1, probability / 0.7)));
      return cell;
    })));
    const oracle = data.opportunity.oracle.find((item) => item.seed === seed && item.metric === "best");
    text("#oracle-gap-value", oracle ? `+${oracle.oracleGain.toFixed(6)}` : "—");
  }

  function renderDiagnostics() {
    const selectorColor = {Uniform: "#b79a52", ScorePUCT: "#9a6fb0", ProgressEMA: green};
    const allocation = data.allocation;
    $("#allocation-table").replaceChildren(...allocation.map((item) => {
      const row = document.createElement("tr");
      const values = [item.task, item.selector, `${item.historical_selections}/${item.decisions}`, String(item.distinct_selected_parents), item.mean_parent_age.toFixed(1), String(item.meaningful_frontier_events), item.events_per_1k_rollouts.toFixed(2)];
      values.forEach((value, index) => { const cell = document.createElement("td"); cell.textContent = value; if (index === 1) cell.style.color = selectorColor[item.selector] || ink; row.append(cell); });
      return row;
    }));
    $("#genealogy-mini").replaceChildren(...data.genealogy.map((item) => {
      const row = document.createElement("div"), labelNode = document.createElement("span"), bar = document.createElement("i"), value = document.createElement("strong");
      labelNode.textContent = `${item.task} · ${item.selector}`; value.textContent = `${item.longest_path_nodes} path / ${item.leaves} leaves`; bar.style.width = `${Math.max(8, item.longest_path_nodes / 48 * 100)}%`; bar.style.background = selectorColor[item.selector] || ink; row.append(labelNode, bar, value); return row;
    }));
    const attribution = data.attribution.results;
    $("#attribution-bars").replaceChildren(...attribution.flatMap((item) => {
      const heading = document.createElement("h4"); heading.textContent = item.task;
      const rows = item.groups.map((group) => { const row = document.createElement("div"), name = document.createElement("span"), bar = document.createElement("i"), share = document.createElement("strong"); name.textContent = group.category.replaceAll("_", " "); bar.style.width = `${Math.max(2, group.observedGainShare * 100)}%`; share.textContent = `${(group.observedGainShare * 100).toFixed(1)}%`; row.append(name, bar, share); return row; });
      return [heading, ...rows];
    }));
  }

  function renderComparison() {
    const rows = [];
    const directionLabel = {max: "↑ higher", min: "↓ lower"};
    for (const task of data.comparison) for (const method of task.methods) {
      const row = document.createElement("tr"), endpoint = method.points.at(-1);
      const values = [task.label, directionLabel[task.direction], method.title, fmt(endpoint.y), number(method.actualRollouts), String(method.meaningfulEvents)];
      values.forEach((value, index) => { const cell = document.createElement("td"); cell.textContent = value; if (method.id === "past_progress_ema") cell.className = "past-cell"; if (index === 3) cell.style.color = method.color; row.append(cell); });
      rows.push(row);
    }
    $("#comparison-table").replaceChildren(...rows);
  }

  function renderResults() {
    const task = currentTask(),
      matched = state.budget === "rollout";
    const claims = {
      cp26: matched
        ? [
            "At 5,888 rollouts, the three frontiers meet.",
            "PAST reaches this frontier within 50 epochs. Both extended baselines also reach it by the matched generation budget.",
          ]
        : [
            "An earlier crossing within 50 training epochs.",
            "PAST first exceeds Current-only's 50-epoch frontier at E8. Extended-baseline results answer the separate matched-rollout question.",
          ],
      ac1: matched
        ? [
            "The AC1 advantage remains at matched rollouts.",
            "At 5,440 generated candidates per method, ProgressEMA retains the better best-found frontier.",
          ]
        : [
            "ProgressEMA continues improving late in the search.",
            "The best-found AC1 value reaches 1.507767 within the common 50-epoch horizon; lower is better.",
          ],
      erdos: matched
        ? [
            "The Erd\u0151s advantage remains at matched rollouts.",
            "At 4,544 generated candidates per method, ProgressEMA retains a better frontier than either extended baseline.",
          ]
        : [
            "Late improvements change the final frontier.",
            "ProgressEMA first exceeds Current-only's 50-epoch result at E42 and refines its frontier again at E45; lower is better.",
          ],
    };
    text("#result-title", claims[state.task][0]);
    text("#result-copy", claims[state.task][1]);
    text(
      "#chart-metric",
      `${task.label} / ${task.direction === "max" ? "total radius / higher is better" : "objective value / lower is better"}`,
    );
    $$("[data-task]").forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.task === state.task)),
    );
    $$("[data-budget]").forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.budget === state.budget)),
    );
    text(
      "#table-caption",
      matched
        ? `Frontier at ${number(task.budget)} actual rollouts`
        : "Frontier after E0-E49 / 50 training epochs",
    );
    const endpoints = task.methods.map((m) => visiblePoints(m).at(-1).y);
    const best =
      task.direction === "max"
        ? Math.max(...endpoints)
        : Math.min(...endpoints);
    const tie = Math.max(...endpoints) - Math.min(...endpoints) < 1e-9;
    $("#result-rows").replaceChildren(
      ...task.methods.map((m) => {
        const p = visiblePoints(m).at(-1),
          row = document.createElement("tr");
        if (m.id === "past_progress_ema") row.className = "past-row";
        [
          m.id === "past_progress_ema" ? "PAST (ProgressEMA)" : m.title,
          fmt(p.y),
          String(p.e + 1),
          number(p.b),
        ].forEach((v, i) => {
          const cell = document.createElement("td");
          cell.textContent = v;
          if (i === 1 && !tie && Math.abs(p.y - best) < 1e-9)
            cell.className = "best";
          row.append(cell);
        });
        return row;
      }),
    );
    $("#chart-legend").replaceChildren(
      ...task.methods.map((m) => {
        const b = document.createElement("button"),
          swatch = document.createElement("i"),
          name = document.createElement("span");
        b.type = "button";
        b.className = "legend-toggle";
        b.style.setProperty("--series-color", m.color);
        b.setAttribute("aria-pressed", String(!state.hidden.has(m.id)));
        b.setAttribute("aria-label", `${m.title} curve`);
        name.textContent =
          m.id === "past_progress_ema" ? "PAST / ProgressEMA" : m.title;
        b.append(swatch, name);
        b.addEventListener("click", () => {
          if (
            !state.hidden.has(m.id) &&
            state.hidden.size === task.methods.length - 1
          )
            return;
          state.hidden.has(m.id)
            ? state.hidden.delete(m.id)
            : state.hidden.add(m.id);
          renderResults();
        });
        return b;
      }),
    );
    const detail = state.detail
      ? " Final-score detail: earlier values outside the displayed y-range are clipped."
      : " Full trajectory range; raw objective values, no smoothing.";
    text(
      "#chart-caption",
      (matched
        ? "Cumulative best-found frontier versus actual rollouts. Dashed segments extend the baselines beyond E49 to the common generation budget."
        : "Cumulative best-found frontier over E0-E49. Equal epochs align the training horizon, not candidate-generation totals.") +
        detail,
    );
    $("#chart-tooltip").hidden = true;
    drawChart();
  }

  function traceLabel(id) {
    return id ? label(id) : "—";
  }
  function renderTraceAtlas() {
    const trace = data.traces?.[state.traceTask];
    if (!trace) return;
    const round = trace.rounds[state.traceEpoch];
    const visibleRounds = state.traceAll ? trace.rounds : trace.rounds.filter((item) => item.frontier.meaningful || item.frontier.changed);
    $("#trace-all").checked = state.traceAll;
    const list = $("#trace-round-list"), select = $("#trace-epoch-select");
    $$('[data-trace-task]').forEach((button) => button.setAttribute("aria-selected", String(button.dataset.traceTask === state.traceTask)));
    select.replaceChildren(...trace.rounds.map((item) => {
      const option = document.createElement("option");
      option.value = item.epoch;
      option.textContent = `E${item.epoch}${item.frontier.meaningful ? " · frontier" : item.frontier.changed ? " · change" : ""}`;
      option.selected = item.epoch === state.traceEpoch;
      return option;
    }));
    list.replaceChildren(...visibleRounds.map((item) => {
      const button = document.createElement("button"), top = document.createElement("span"), meta = document.createElement("span");
      button.type = "button";
      button.className = `trace-round ${item.epoch === state.traceEpoch ? "active" : ""} ${item.frontier.meaningful ? "meaningful" : item.frontier.changed ? "changed" : ""}`;
      button.setAttribute("role", "listitem");
      top.className = "trace-round-top";
      top.textContent = `E${item.epoch}`;
      meta.className = "trace-round-meta";
      meta.textContent = item.frontier.meaningful ? "frontier" : item.frontier.changed ? "archive change" : "no frontier";
      button.append(top, meta);
      button.addEventListener("click", () => { state.traceEpoch = item.epoch; renderTraceAtlas(); saveState(); });
      return button;
    }));
    const direct = `${number(round.direct.admitted)} / ${number(round.direct.evaluated)} admitted`;
    const fresh = round.fresh.evaluated ? `${number(round.fresh.admitted)} / ${number(round.fresh.evaluated)} admitted` : "none";
    const frontierText = round.frontier.meaningful ? "A meaningful frontier event occurs in this round." : round.frontier.changed ? "The retained frontier changes, but this is not marked as a meaningful event." : "The retained frontier does not change in this round.";
    text("#trace-detail-kicker", `E${round.epoch} / ${round.frontier.meaningful ? "meaningful frontier" : round.frontier.changed ? "frontier change" : "archive maintenance"}`);
    text("#trace-detail-title", `${traceLabel(round.evaluationPolicyId)} is evaluated; ${traceLabel(round.trainingPolicyId)} receives the next update.`);
    text("#trace-detail-copy", `${frontierText} ${round.trainingMode === "historical" ? `The selector chooses ${traceLabel(round.trainingPolicyId)} as a historical parent and appends ${traceLabel(round.nextPolicyId)}.` : `The selector continues from the current state ${traceLabel(round.trainingPolicyId)} and prepares ${traceLabel(round.nextPolicyId)}.`}`);
    const facts = [
      ["Direct evaluation", direct],
      ["Historical fresh", fresh],
      ["Archive", `${number(round.archive.before)} → ${number(round.archive.final)} retained`],
      ["Selector branch", round.selector.branch || "—"],
      ["Training mode", round.trainingMode || "—"],
      ["Frontier score", fmt(round.frontier.score, 9)],
    ];
    $("#trace-facts").replaceChildren(...facts.map(([key, value]) => {
      const item = document.createElement("div"), heading = document.createElement("span"), valueNode = document.createElement("strong");
      heading.textContent = key;
      valueNode.textContent = value;
      item.append(heading, valueNode);
      return item;
    }));
    $("#trace-solution-id").textContent = `frontier solution ${round.frontier.solutionId}`;
    const caseButton = $("#trace-open-case"), caseId = `${state.traceTask}-e${round.epoch}`;
    caseButton.hidden = !data.cases?.[caseId];
    caseButton.onclick = () => { state.caseId = caseId; state.tab = "verifier"; renderEvidence(); saveState(); $("#evidence").scrollIntoView({ behavior: "smooth" }); };
  }

  function drawChart() {
    const task = currentTask(),
      matched = state.budget === "rollout";
    const { ctx, width: w, height: h } = canvasContext($("#result-chart"));
    const small = w < 500,
      left = small ? 59 : 78,
      right = small ? 12 : 23,
      top = 17,
      bottom = 49;
    const plotW = w - left - right,
      plotH = h - top - bottom,
      maxX = matched ? task.budget : 49;
    const all = task.methods.flatMap(visiblePoints).map((p) => p.y);
    const fullMin = Math.min(...all),
      fullMax = Math.max(...all);
    let lo = fullMin,
      hi = fullMax;
    if (state.detail) {
      const last = task.methods.map((m) => visiblePoints(m).at(-1).y);
      lo = Math.min(...last);
      hi = Math.max(...last);
    }
    const span = Math.max(hi - lo, (fullMax - fullMin) * 0.03, 1e-6);
    lo -= span * 0.12;
    hi += span * 0.15;
    const X = (v) => left + (v / maxX) * plotW;
    const Y = (v) => top + ((hi - v) / (hi - lo)) * plotH;
    ctx.font = `${small ? 9 : 10}px ${mono}`;
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const v = lo + ((hi - lo) * i) / 4,
        y = Y(v);
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(w - right, y);
      ctx.strokeStyle = "#e6ebea";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = muted;
      ctx.textAlign = "right";
      ctx.fillText(fmt(v, 5), left - 9, y);
    }
    const ticks = matched
      ? small
        ? [0, task.budget / 2, task.budget]
        : [0, task.budget / 4, task.budget / 2, task.budget * 0.75, task.budget]
      : small
        ? [0, 20, 40, 49]
        : [0, 10, 20, 30, 40, 49];
    ctx.textAlign = "center";
    for (const v of ticks)
      ctx.fillText(matched ? number(v) : `E${v}`, X(v), h - bottom + 18);
    ctx.font = `${small ? 9 : 11}px Arial,sans-serif`;
    ctx.fillText(
      matched ? "Cumulative actual rollouts" : "Training epoch",
      left + plotW / 2,
      h - 8,
    );
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top - 1, plotW + 1, plotH + 2);
    ctx.clip();
    for (const method of task.methods) {
      if (state.hidden.has(method.id)) continue;
      const points = visiblePoints(method);
      const stroke = (pts, dash) => {
        if (!pts.length) return;
        ctx.beginPath();
        ctx.setLineDash(dash);
        ctx.strokeStyle = method.color;
        ctx.lineWidth = method.id === "past_progress_ema" ? 2.7 : 1.8;
        ctx.lineJoin = "round";
        ctx.moveTo(X(matched ? pts[0].b : pts[0].e), Y(pts[0].y));
        for (let i = 1; i < pts.length; i++) {
          const x = X(matched ? pts[i].b : pts[i].e);
          ctx.lineTo(x, Y(pts[i - 1].y));
          ctx.lineTo(x, Y(pts[i].y));
        }
        ctx.stroke();
        ctx.setLineDash([]);
      };
      stroke(points.slice(0, 50), []);
      if (matched && points.length > 50) stroke(points.slice(49), [5, 4]);
    }
    ctx.restore();
    chartGeometry = {
      X,
      Y,
      maxX,
      left,
      top,
      plotW,
      plotH,
      width: w,
      height: h,
    };
    $("#result-chart").setAttribute(
      "aria-label",
      `${task.label} cumulative best-found frontier. ${$("#result-title").textContent} Exact endpoints are in the following table.`,
    );
  }

  function chartTooltip(x, y) {
    if (!chartGeometry) return;
    const g = chartGeometry,
      task = currentTask(),
      matched = state.budget === "rollout";
    const budget = Math.max(
      0,
      Math.min(g.maxX, ((x - g.left) / g.plotW) * g.maxX),
    );
    keyboardX = budget;
    const tooltip = $("#chart-tooltip"),
      heading = document.createElement("b");
    heading.textContent = matched
      ? `${number(Math.floor(budget))} actual rollouts`
      : `Epoch ${Math.floor(budget)}`;
    const rows = task.methods
      .filter((m) => !state.hidden.has(m.id))
      .map((m) => {
        const p = visiblePoints(m)
          .filter((p) => (matched ? p.b : p.e) <= budget + 1e-8)
          .at(-1);
        const row = document.createElement("span"),
          name = document.createElement("span"),
          value = document.createElement("span");
        name.textContent = m.title;
        name.style.color = m.color;
        value.textContent = p ? fmt(p.y, 9) : "No batch yet";
        row.append(name, value);
        return row;
      });
    tooltip.replaceChildren(heading, ...rows);
    tooltip.hidden = false;
    const tw = tooltip.getBoundingClientRect().width,
      th = tooltip.getBoundingClientRect().height;
    tooltip.style.left = `${Math.max(2, Math.min(g.width - tw - 2, x + 12))}px`;
    tooltip.style.top = `${Math.max(2, Math.min(g.height - th - 2, y + 12))}px`;
  }

  function renderEvidence() {
    const c = data.cases[state.caseId];
    $("#evidence-case").value = state.caseId;
    const value =
      state.tab === "verifier"
        ? JSON.stringify(c.verifier, null, 2)
        : c[state.tab];
    text("#evidence-text", value);
    text(
      "#case-summary",
      `E${c.epoch} / ${c.evaluationPolicy} / verified score ${fmt(c.score, 9)}\nSolution ${c.solutionId}`,
    );
    text(
      "#source-note",
      `${c.source} / generating program and public verifier record`,
    );
    $$("[data-evidence-tab]").forEach((b) => {
      const selected = b.dataset.evidenceTab === state.tab;
      b.setAttribute("aria-selected", String(selected));
      b.tabIndex = selected ? 0 : -1;
    });
    $("#evidence-panel").setAttribute("aria-labelledby", `tab-${state.tab}`);
    $("#evidence-panel").scrollTop = 0;
  }

  readState();
  const renderStrategySteps = (selector, steps) => {
    $(selector).replaceChildren(
      ...steps.map((step) => {
        const item = document.createElement("li");
        item.textContent = step;
        return item;
      }),
    );
  };
  renderStrategySteps("#strategy-before-plan", selection.beforePlan);
  renderStrategySteps("#strategy-after-plan", selection.afterPlan);
  $("#strategy-families").replaceChildren(
    ...selection.families.map((family) => {
      const chip = document.createElement("span");
      chip.textContent = family;
      return chip;
    }),
  );
  $("#change-evidence").addEventListener("click", () => {
    state.caseId = selection.caseId;
    state.tab = "program";
    renderEvidence();
    saveState();
  });
  // Only the pinned, locally built Lucide sprite uses HTML insertion; research text uses textContent.
  $("#icon-sprite").innerHTML = data.icons;
  renderDetailSections();
  renderStage();
  renderResults();
  renderEvidence();
  initConceptMotion();
  renderTraceAtlas();
  $("#concept-play").addEventListener("click", () => {
    const running = $("#distribution-compare").classList.contains("is-running");
    conceptUserPaused = running;
    setConceptRunning(!running);
  });
  $$("[data-step]").forEach((b) =>
    b.addEventListener("click", () => setStep(Number(b.dataset.step))),
  );
  $("#previous-step").addEventListener("click", () =>
    setStep(Math.max(0, state.step - 1)),
  );
  $("#next-step").addEventListener("click", () =>
    setStep(Math.min(3, state.step + 1)),
  );
  $("#play-replay").addEventListener("click", () => {
    if (timer) {
      stopPlayback();
      return;
    }
    if (state.step === 3) state.step = 0;
    renderStage();
    saveState();
    $("#play-replay use").setAttribute("href", "#i-pause");
    $("#play-replay").setAttribute("aria-label", "Pause continuation");
    $("#play-replay").title = "Pause continuation";
    timer = setInterval(() => {
      if (state.step >= 3) {
        stopPlayback();
        return;
      }
      state.step++;
      renderStage();
      saveState();
      if (state.step === 3) stopPlayback();
    }, 2400);
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      stopPlayback();
      stopHeroPlayback();
      setConceptRunning(false);
    } else if (!conceptUserPaused && conceptInView) {
      setConceptRunning(true);
    }
  });
  $$("[data-task]").forEach((b) =>
    b.addEventListener("click", () => {
      state.task = b.dataset.task;
      state.hidden.clear();
      renderResults();
      saveState();
    }),
  );
  $$("[data-budget]").forEach((b) =>
    b.addEventListener("click", () => {
      state.budget = b.dataset.budget;
      renderResults();
      saveState();
    }),
  );
  $$('[data-trace-task]').forEach((button) => button.addEventListener("click", () => {
    state.traceTask = button.dataset.traceTask;
    state.traceEpoch = data.traces[state.traceTask].rounds.find((item) => item.frontier.meaningful || item.frontier.changed)?.epoch ?? 0;
    renderTraceAtlas();
    saveState();
  }));
  $("#trace-epoch-select").addEventListener("change", (event) => {
    state.traceEpoch = Number(event.currentTarget.value);
    renderTraceAtlas();
    saveState();
  });
  $("#trace-all").addEventListener("change", (event) => {
    state.traceAll = event.currentTarget.checked;
    renderTraceAtlas();
  });
  $$('[data-probe-seed]').forEach((button) => button.addEventListener("click", () => {
    state.probeSeed = button.dataset.probeSeed;
    renderOpportunity();
    saveState();
  }));
  $("#probe-context").addEventListener("change", (event) => {
    state.probeContext = Number(event.currentTarget.value);
    renderOpportunity();
    saveState();
  });

  $("#detail-scale").addEventListener("change", (e) => {
    state.detail = e.currentTarget.checked;
    renderResults();
  });
  $("#evidence-case").addEventListener("change", (e) => {
    state.caseId = e.currentTarget.value;
    renderEvidence();
    saveState();
  });
  $$("[data-evidence-tab]").forEach((b) => {
    b.addEventListener("click", () => {
      state.tab = b.dataset.evidenceTab;
      renderEvidence();
      saveState();
    });
    b.addEventListener("keydown", (e) => {
      const tabs = $$("[data-evidence-tab]"),
        index = tabs.indexOf(b);
      let next;
      if (e.key === "ArrowRight") next = (index + 1) % tabs.length;
      else if (e.key === "ArrowLeft")
        next = (index + tabs.length - 1) % tabs.length;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = tabs.length - 1;
      else return;
      e.preventDefault();
      tabs[next].click();
      tabs[next].focus();
    });
  });
  $("#stage-evidence").addEventListener("click", () => {
    state.caseId = selection.caseId;
    state.tab = "verifier";
    renderEvidence();
    saveState();
  });
  $("#copy-link").addEventListener("click", () =>
    copy(stateURL("evidence").href),
  );
  $("#copy-evidence").addEventListener("click", () =>
    copy($("#evidence-text").textContent),
  );
  $("#download-evidence").addEventListener("click", () =>
    download(data.cases[state.caseId], `past-${state.caseId}.json`),
  );
  $("#download-provenance").addEventListener("click", () =>
    download(data.provenance, "past-page-provenance.json"),
  );
  $("#result-chart").addEventListener("pointermove", (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    chartTooltip(e.clientX - r.left, e.clientY - r.top);
  });
  $("#result-chart").addEventListener("pointerdown", (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    chartTooltip(e.clientX - r.left, e.clientY - r.top);
  });
  $("#result-chart").addEventListener("pointerleave", () => {
    $("#chart-tooltip").hidden = true;
  });
  $("#result-chart").addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      $("#chart-tooltip").hidden = true;
      return;
    }
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
    e.preventDefault();
    const g = chartGeometry,
      step = state.budget === "epoch" ? 1 : 64;
    keyboardX =
      e.key === "Home"
        ? 0
        : e.key === "End"
          ? g.maxX
          : Math.max(
              0,
              Math.min(
                g.maxX,
                keyboardX + (e.key === "ArrowRight" ? step : -step),
              ),
            );
    chartTooltip(g.X(keyboardX), 30);
  });
  window.addEventListener("popstate", () => {
    stopPlayback();
    stopHeroPlayback();
    readState();
    renderStage();
    renderOpportunity();
    renderResults();
    renderTraceAtlas();
    renderEvidence();
  });
  window.addEventListener("hashchange", () => {
    if (location.hash === "#geometry-note") $("#geometry-note").open = true;
  });
  if (location.hash === "#geometry-note") $("#geometry-note").open = true;
  const resize = new ResizeObserver(() => {
    drawTree($("#replay-tree"), state.step);
    drawChart();
    $("#chart-tooltip").hidden = true;
  });
  [$("#replay-tree"), $("#result-chart")].forEach((c) =>
    resize.observe(c),
  );
})();
