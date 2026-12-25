(function initVideoChapters() {
        const video = document.getElementById("overview-video");
        const pills = [...document.querySelectorAll("#video-chapters .chapter-pill")];
        if (!video || !pills.length) return;

        // Basic static servers can serve an MP4 without supporting byte ranges.
        // Only load a local seekable copy if the viewer requests a later chapter.
        let seekableCopy;
        let request = 0;
        async function jump(seconds) {
          const id = ++request;
          if (seconds > 0 && location.protocol !== 'file:' &&
              (!video.seekable.length || video.seekable.end(0) < seconds)) {
            if (!seekableCopy) {
              seekableCopy = fetch(video.querySelector('source').src, { cache: 'no-store' }).then(response => {
                if (!response.ok) throw new Error('Video unavailable');
                return response.blob();
              }).then(blob => {
                video.src = URL.createObjectURL(blob);
                return new Promise((resolve, reject) => {
                  video.addEventListener('loadedmetadata', resolve, { once: true });
                  video.addEventListener('error', reject, { once: true });
                });
              });
            }
            await seekableCopy;
          }
          if (id !== request) return;
          video.currentTime = seconds;
          await video.play();
        }
        pills.forEach(btn => btn.addEventListener('click', () => {
          jump(Number(btn.dataset.seek)).catch(() => {
            document.querySelector('.video-foot span:last-child').textContent = 'Use the video controls to play or seek.';
          });
        }));
        video.addEventListener("timeupdate", () => {
          const cur = video.currentTime;
          let activeIdx = 0;
          pills.forEach((p, idx) => {
            if (cur >= Number(p.dataset.seek) - 0.3) activeIdx = idx;
          });
          pills.forEach((p, idx) => p.classList.toggle("active", idx === activeIdx));
        });
      })();

      /* =====================================================================
         1. 60FPS INTERACTIVE DISCOVERY-LANDSCAPE + PROPOSAL CO-EVOLUTION CANVAS
         ===================================================================== */
      (function initCoEvolutionCanvas() {
        const cCur = document.getElementById("canvas-current");
        const cPast = document.getElementById("canvas-past");
        const phaseBtns = [...document.querySelectorAll("#stage-phases .phase-btn")];
        const narration = document.getElementById("stage-narration").firstElementChild;
        const toggleBtn = document.getElementById("sim-toggle");
        const replayBtn = document.getElementById("sim-replay");
        if (!cCur || !cPast) return;

        const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        const PHASE_SEC = 4.6;
        const TOTAL_SEC = PHASE_SEC * 4;
        let running = !reduced;
        let simTime = reduced ? PHASE_SEC * 3.55 : 0;
        let lastTs = performance.now();

        const phaseCopy = [
          "<strong>Phase 01 &mdash; Explore &amp; Specialize:</strong> Both methods start from the same broad base policy &pi;<sub>0</sub> and climb toward the nearest local peak while verified solutions begin entering the archive.",
          "<strong>Phase 02 &mdash; Dual Archives Grow:</strong> As &pi;<sub>1</sub> &rarr; &pi;<sub>2</sub> specialize on the local basin, Current-only&rsquo;s proposal cloud narrows. PAST pins each earlier checkpoint in the Policy Archive while solutions accumulate below.",
          "<strong>Phase 03 &mdash; Recontextualize Earlier Policy:</strong> A context arc flows from the updated Solution Archive A<sub>t</sub> back to the broader historical policy &pi;<sub>0</sub>&mdash;shifting its proposal distribution toward the unexplored global peak.",
          "<strong>Phase 04 &mdash; Cross the Valley &amp; Branch:</strong> Current-only stays trapped inside the local basin, whereas PAST&rsquo;s recontextualized proposals stream across the valley, ignite the Global Frontier &#9733;, and spawn &pi;<sub>new</sub>."
        ];

        // Deterministic PRNG for crisp reproducible candidate particles
        function mulberry32(a) {
          return function () {
            let t = (a += 0x6d2b79f5);
            t = Math.imul(t ^ (t >>> 15), t | 1);
            t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
            return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
          };
        }
        const rng = mulberry32(20261126);
        const particlesCur = Array.from({ length: 24 }, (_, i) => ({
          ang: rng() * Math.PI * 2,
          rad: 0.25 + rng() * 0.78,
          phase: rng(),
          speed: 0.42 + rng() * 0.32,
          color: i % 3 === 0 ? "#475569" : i % 3 === 1 ? "#64748b" : "#94a3b8"
        }));
        const particlesPast = Array.from({ length: 28 }, (_, i) => ({
          ang: rng() * Math.PI * 2,
          rad: 0.25 + rng() * 0.82,
          phase: rng(),
          speed: 0.45 + rng() * 0.34,
          color: i % 3 === 0 ? "#0f766e" : i % 3 === 1 ? "#c2410c" : "#2563eb"
        }));

        // Normalized coordinates (0..1 x, 0..1 y where y=0..0.76 is landscape, 0.78..0.98 is Solution Archive rail)
        const NODES = {
          p0: { x: 0.17, y: 0.54, lbl: "π₀" },
          p1: { x: 0.30, y: 0.40, lbl: "π₁" },
          p2: { x: 0.41, y: 0.30, lbl: "π₂" },
          p3Cur: { x: 0.44, y: 0.26, lbl: "π₃" },
          localPeak: { x: 0.42, y: 0.27 },
          globalPeak: { x: 0.81, y: 0.22 },
          pNew: { x: 0.76, y: 0.26, lbl: "π_new" }
        };

        const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
        const smooth = t => t * t * (3 - 2 * t);
        const lerp = (a, b, t) => a + (b - a) * t;

        function setupCanvas(canvas) {
          const rect = canvas.getBoundingClientRect();
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          const w = Math.max(300, Math.round(rect.width));
          const h = Math.max(200, Math.round(rect.height));
          if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
            canvas.width = Math.round(w * dpr);
            canvas.height = Math.round(h * dpr);
          }
          const ctx = canvas.getContext("2d");
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          return { ctx, w, h };
        }

        function drawLandscape(ctx, w, h, isPast, breakthroughGlow) {
          // Soft top-to-bottom subtle atmosphere
          const bg = ctx.createLinearGradient(0, 0, 0, h * 0.77);
          bg.addColorStop(0, isPast ? "#f4fbfa" : "#f8fafc");
          bg.addColorStop(1, "#ffffff");
          ctx.fillStyle = bg;
          ctx.fillRect(0, 0, w, h);

          // Valley shading band in middle
          const valley = ctx.createLinearGradient(w * 0.48, 0, w * 0.68, 0);
          valley.addColorStop(0, "rgba(148,163,184,0)");
          valley.addColorStop(0.5, "rgba(148,163,184,0.08)");
          valley.addColorStop(1, "rgba(148,163,184,0)");
          ctx.fillStyle = valley;
          ctx.fillRect(w * 0.46, 0, w * 0.24, h * 0.77);

          // Local peak contours (left-mid)
          const lx = NODES.localPeak.x * w, ly = NODES.localPeak.y * h;
          for (let k = 1; k <= 4; k++) {
            ctx.beginPath();
            ctx.ellipse(lx, ly, w * (0.045 * k + 0.015), h * (0.048 * k + 0.015), -0.22, 0, Math.PI * 2);
            ctx.strokeStyle = `rgba(100, 116, 139, ${0.22 - k * 0.038})`;
            ctx.lineWidth = 1.2;
            ctx.stroke();
          }

          // Global breakthrough peak contours (upper-right)
          const gx = NODES.globalPeak.x * w, gy = NODES.globalPeak.y * h;
          for (let k = 1; k <= 5; k++) {
            ctx.beginPath();
            ctx.ellipse(gx, gy, w * (0.042 * k + 0.012), h * (0.046 * k + 0.012), 0.18, 0, Math.PI * 2);
            const alpha = (0.28 - k * 0.04) + (isPast ? breakthroughGlow * 0.18 : 0);
            ctx.strokeStyle = isPast
              ? `rgba(15, 118, 110, ${alpha})`
              : `rgba(148, 163, 184, ${0.20 - k * 0.03})`;
            ctx.lineWidth = k === 1 ? 1.8 : 1.2;
            ctx.stroke();
          }

          // Labels for peaks and valley
          ctx.font = "600 11px 'JetBrains Mono', monospace";
          ctx.fillStyle = "#64748b";
          ctx.textAlign = "center";
          ctx.fillText("LOCAL BASIN", lx, ly - h * 0.175);
          ctx.fillStyle = "rgba(100,116,139,0.72)";
          ctx.fillText("VALLEY", w * 0.58, h * 0.56);

          ctx.fillStyle = isPast ? "#0f766e" : "#64748b";
          ctx.fillText("GLOBAL FRONTIER", gx, gy - h * 0.14);

          // Glowing star at global peak
          if (isPast && breakthroughGlow > 0.02) {
            const glow = ctx.createRadialGradient(gx, gy, 2, gx, gy, 34 * (0.6 + 0.6 * breakthroughGlow));
            glow.addColorStop(0, `rgba(20, 184, 166, ${0.55 * breakthroughGlow})`);
            glow.addColorStop(0.5, `rgba(217, 119, 6, ${0.22 * breakthroughGlow})`);
            glow.addColorStop(1, "rgba(20, 184, 166, 0)");
            ctx.fillStyle = glow;
            ctx.beginPath();
            ctx.arc(gx, gy, 38, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.font = "700 17px sans-serif";
          ctx.fillStyle = isPast && breakthroughGlow > 0.25 ? "#d97706" : "#94a3b8";
          ctx.fillText("★", gx, gy + 6);

          // Solution Archive rail at bottom
          const railY = h * 0.80;
          ctx.fillStyle = isPast ? "#f0fdfa" : "#f8fafc";
          ctx.fillRect(0, railY - 6, w, h - railY + 6);
          ctx.beginPath();
          ctx.moveTo(0, railY - 6);
          ctx.lineTo(w, railY - 6);
          ctx.strokeStyle = isPast ? "#99f6e4" : "#e2e8f0";
          ctx.lineWidth = 1.2;
          ctx.stroke();

          ctx.font = "700 10.5px 'JetBrains Mono', monospace";
          ctx.fillStyle = isPast ? "#0f766e" : "#64748b";
          ctx.textAlign = "left";
          ctx.fillText(w < 400 ? "ARCHIVE  A_t" : "SOLUTION ARCHIVE  A_t", 14, h * 0.915, w * 0.44 - 22);
        }

        function drawArchiveSlots(ctx, w, h, count, isPast, highlightNew) {
          const y = h * 0.845;
          const startX = w * 0.44;
          const slotW = (w * 0.52) / 6;
          for (let i = 0; i < 6; i++) {
            const x = startX + i * slotW;
            const filled = i < count;
            const isBreakthrough = isPast && i === 5 && highlightNew;
            ctx.beginPath();
            ctx.roundRect(x, y, slotW - 6, h * 0.095, 6);
            ctx.fillStyle = isBreakthrough
              ? "#fef3c7"
              : filled
              ? isPast
                ? "#ccfbf1"
                : "#e2e8f0"
              : "#ffffff";
            ctx.fill();
            ctx.strokeStyle = isBreakthrough
              ? "#d97706"
              : filled
              ? isPast
                ? "#0f766e"
                : "#94a3b8"
              : "#cbd5e1";
            ctx.lineWidth = isBreakthrough ? 1.8 : 1.2;
            ctx.stroke();

            if (filled) {
              ctx.beginPath();
              ctx.arc(x + (slotW - 6) / 2, y + h * 0.0475, isBreakthrough ? 4 : 3, 0, Math.PI * 2);
              ctx.fillStyle = isBreakthrough ? "#d97706" : isPast ? "#0f766e" : "#64748b";
              ctx.fill();
            }
          }
        }

        function drawProposalCloud(ctx, cx, cy, rx, ry, rot, colorRgb, alpha) {
          ctx.save();
          ctx.translate(cx, cy);
          ctx.rotate(rot);
          const g = ctx.createRadialGradient(0, 0, Math.min(rx, ry) * 0.12, 0, 0, Math.max(rx, ry));
          g.addColorStop(0, `rgba(${colorRgb}, ${alpha * 0.42})`);
          g.addColorStop(0.65, `rgba(${colorRgb}, ${alpha * 0.18})`);
          g.addColorStop(1, `rgba(${colorRgb}, 0)`);
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.ellipse(0, 0, rx * 1.15, ry * 1.15, 0, 0, Math.PI * 2);
          ctx.fill();

          ctx.beginPath();
          ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
          ctx.strokeStyle = `rgba(${colorRgb}, ${alpha * 0.85})`;
          ctx.lineWidth = 1.6;
          ctx.setLineDash([5, 4]);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.restore();
        }

        function drawPolicyNode(ctx, x, y, lbl, style) {
          ctx.beginPath();
          ctx.arc(x, y, style.r || 8, 0, Math.PI * 2);
          ctx.fillStyle = style.fill;
          ctx.fill();
          ctx.strokeStyle = style.stroke;
          ctx.lineWidth = style.lw || 2.2;
          ctx.stroke();
          if (style.ring) {
            ctx.beginPath();
            ctx.arc(x, y, (style.r || 8) + 5, 0, Math.PI * 2);
            ctx.strokeStyle = style.ring;
            ctx.lineWidth = 1.8;
            ctx.stroke();
          }
          ctx.font = "700 12px 'JetBrains Mono', monospace";
          ctx.fillStyle = style.textColor || "#0f172a";
          ctx.textAlign = "center";
          ctx.fillText(lbl, x, y + (style.r || 8) + 14);
        }

        function drawFrame(tSec) {
          const pFloat = tSec / PHASE_SEC;
          const phaseIdx = Math.min(3, Math.floor(pFloat));
          const pLoc = pFloat - phaseIdx;

          phaseBtns.forEach((b, i) => (b.classList.toggle("active", i === phaseIdx), b.setAttribute("aria-pressed", String(i === phaseIdx))));
          narration.innerHTML = phaseCopy[phaseIdx];

          // Shared progress along local hill: p0 -> p1 (phase 0), p1 -> p2 (phase 1)
          const t01 = phaseIdx === 0 ? smooth(clamp(pLoc * 1.15, 0, 1)) : 1;
          const t12 = phaseIdx === 0 ? 0 : phaseIdx === 1 ? smooth(clamp(pLoc * 1.15, 0, 1)) : 1;
          const t23 = phaseIdx < 2 ? 0 : phaseIdx === 2 ? smooth(clamp(pLoc * 1.35, 0, 1)) : 1;
          const t34 = phaseIdx < 3 ? 0 : smooth(clamp(pLoc * 1.75, 0, 1));

          const curCount = phaseIdx === 0 ? Math.max(1, Math.round(1 + t01 * 2)) : phaseIdx === 1 ? Math.round(3 + t12 * 1.5) : 4;
          const pastCount = phaseIdx === 0 ? Math.max(1, Math.round(1 + t01 * 2)) : phaseIdx === 1 ? Math.round(3 + t12 * 1.5) : phaseIdx === 2 ? 5 : t34 > 0.35 ? 6 : 5;

          // -------- DRAW LEFT: CURRENT-ONLY --------
          {
            const { ctx, w, h } = setupCanvas(cCur);
            drawLandscape(ctx, w, h, false, 0);
            drawArchiveSlots(ctx, w, h, curCount, false, false);

            const p0 = { x: NODES.p0.x * w, y: NODES.p0.y * h };
            const p1 = { x: NODES.p1.x * w, y: NODES.p1.y * h };
            const p2 = { x: NODES.p2.x * w, y: NODES.p2.y * h };
            const p3 = { x: NODES.p3Cur.x * w, y: NODES.p3Cur.y * h };

            // Active policy position
            let ax = p0.x, ay = p0.y;
            let cloudRx = w * 0.13, cloudRy = h * 0.145;
            if (phaseIdx === 0) {
              ax = lerp(p0.x, p1.x, t01);
              ay = lerp(p0.y, p1.y, t01);
              cloudRx = lerp(w * 0.135, w * 0.105, t01);
              cloudRy = lerp(h * 0.15, h * 0.115, t01);
            } else if (phaseIdx === 1) {
              ax = lerp(p1.x, p2.x, t12);
              ay = lerp(p1.y, p2.y, t12);
              cloudRx = lerp(w * 0.105, w * 0.068, t12);
              cloudRy = lerp(h * 0.115, h * 0.072, t12);
            } else {
              ax = lerp(p2.x, p3.x, t23);
              ay = lerp(p2.y, p3.y, t23);
              cloudRx = lerp(w * 0.068, w * 0.052, t23);
              cloudRy = lerp(h * 0.072, h * 0.056, t23);
            }

            // Faded discarded chain
            ctx.beginPath();
            ctx.moveTo(p0.x, p0.y);
            ctx.lineTo(lerp(p0.x, p1.x, t01), lerp(p0.y, p1.y, t01));
            if (t12 > 0) ctx.lineTo(lerp(p1.x, p2.x, t12), lerp(p1.y, p2.y, t12));
            if (t23 > 0) ctx.lineTo(lerp(p2.x, p3.x, t23), lerp(p2.y, p3.y, t23));
            ctx.strokeStyle = "#cbd5e1";
            ctx.lineWidth = 2.2;
            ctx.stroke();

            // Proposal cloud (shrinking / collapsing)
            const breathe = 1 + 0.04 * Math.sin(tSec * 2.8);
            drawProposalCloud(ctx, ax, ay, cloudRx * breathe, cloudRy * breathe, -0.2, "100, 116, 139", 0.95);

            // Sampled candidate particles
            particlesCur.forEach(pt => {
              const life = (pt.phase + tSec * pt.speed) % 1;
              const dist = pt.rad * smooth(clamp(life * 1.4, 0, 1));
              const px = ax + Math.cos(pt.ang) * cloudRx * dist;
              const py = ay + Math.sin(pt.ang) * cloudRy * dist;
              const alpha = Math.sin(life * Math.PI);
              ctx.beginPath();
              ctx.arc(px, py, 2.7, 0, Math.PI * 2);
              ctx.fillStyle = pt.color;
              ctx.globalAlpha = 0.85 * alpha;
              ctx.fill();
              ctx.globalAlpha = 1;
            });

            // Discarded nodes (hollow faded) + active node
            for (const [node, label, reached] of [[p0, 'π₀', true], [p1, 'π₁', t01 > 0.85], [p2, 'π₂', t12 > 0.85]]) {
              if (reached && Math.hypot(node.x - ax, node.y - ay) > 26) {
                drawPolicyNode(ctx, node.x, node.y, label, { r: 6.5, fill: '#f8fafc', stroke: '#cbd5e1', lw: 1.6, textColor: '#94a3b8' });
              }
            }

            const activeLbl = phaseIdx === 0 ? "π₁" : phaseIdx === 1 ? "π₂" : "π₃";
            drawPolicyNode(ctx, ax, ay, activeLbl, {
              r: 8,
              fill: "#334155",
              stroke: "#ffffff",
              lw: 2.2,
              ring: "rgba(71, 85, 105, 0.35)",
              textColor: "#0f172a"
            });

            // Trapped badge in phase 3 & 4
            if (phaseIdx >= 2) {
              const op = phaseIdx === 2 ? smooth(pLoc) : 1;
              ctx.globalAlpha = op;
              ctx.fillStyle = "#fff7ed";
              ctx.strokeStyle = "#fed7aa";
              ctx.lineWidth = 1.2;
              ctx.beginPath();
              ctx.roundRect(w * 0.56, h * 0.62, w * 0.38, 28, 8);
              ctx.fill();
              ctx.stroke();
              ctx.font = "700 11.5px 'JetBrains Mono', monospace";
              ctx.fillStyle = "#c2410c";
              ctx.textAlign = "center";
              ctx.fillText("TRAPPED · NO WAY BACK", w * 0.75, h * 0.62 + 18);
              ctx.globalAlpha = 1;
            }
          }

          // -------- DRAW RIGHT: PAST --------
          {
            const { ctx, w, h } = setupCanvas(cPast);
            const breakthroughGlow = phaseIdx === 3 ? smooth(clamp((pLoc - 0.15) * 1.4, 0, 1)) : 0;
            drawLandscape(ctx, w, h, true, breakthroughGlow);
            drawArchiveSlots(ctx, w, h, pastCount, true, breakthroughGlow > 0.25);

            const p0 = { x: NODES.p0.x * w, y: NODES.p0.y * h };
            const p1 = { x: NODES.p1.x * w, y: NODES.p1.y * h };
            const p2 = { x: NODES.p2.x * w, y: NODES.p2.y * h };
            const pNew = { x: NODES.pNew.x * w, y: NODES.pNew.y * h };
            const archAnchor = { x: w * 0.62, y: h * 0.80 };

            // Retained Policy Archive trail (p0 -> p1 -> p2)
            ctx.beginPath();
            ctx.moveTo(p0.x, p0.y);
            ctx.lineTo(lerp(p0.x, p1.x, t01), lerp(p0.y, p1.y, t01));
            if (t12 > 0) ctx.lineTo(lerp(p1.x, p2.x, t12), lerp(p1.y, p2.y, t12));
            ctx.strokeStyle = "#5eead4";
            ctx.lineWidth = 2.6;
            ctx.stroke();

            // Active proposal center & shape
            let cx = p0.x, cy = p0.y, rx = w * 0.135, ry = h * 0.15, rot = -0.2;
            let cloudRgb = "15, 118, 110";
            if (phaseIdx === 0) {
              cx = lerp(p0.x, p1.x, t01);
              cy = lerp(p0.y, p1.y, t01);
              rx = lerp(w * 0.135, w * 0.105, t01);
              ry = lerp(h * 0.15, h * 0.115, t01);
            } else if (phaseIdx === 1) {
              cx = lerp(p1.x, p2.x, t12);
              cy = lerp(p1.y, p2.y, t12);
              rx = lerp(w * 0.105, w * 0.072, t12);
              ry = lerp(h * 0.115, h * 0.078, t12);
            } else if (phaseIdx === 2) {
              // Recontextualization! Shift focus back to p0 and stretch proposal cloud toward Global Peak
              const shift = smooth(clamp(pLoc * 1.25, 0, 1));
              cx = lerp(p0.x, w * 0.45, shift);
              cy = lerp(p0.y, h * 0.42, shift);
              rx = lerp(w * 0.13, w * 0.24, shift);
              ry = lerp(h * 0.13, h * 0.12, shift);
              rot = lerp(-0.1, -0.34, shift);
              cloudRgb = "194, 65, 12";
            } else {
              // Phase 3: New branch crosses valley and locks onto global peak!
              cx = lerp(w * 0.45, pNew.x, t34);
              cy = lerp(h * 0.42, pNew.y, t34);
              rx = lerp(w * 0.23, w * 0.135, t34);
              ry = lerp(h * 0.12, h * 0.115, t34);
              rot = lerp(-0.34, 0.12, t34);
              cloudRgb = "15, 118, 110";
            }

            // Phase 2 & 3: Luminous Context Arc from Solution Archive A_t back to π₀!
            if (phaseIdx >= 2) {
              const arcProg = phaseIdx === 2 ? smooth(clamp(pLoc * 1.4, 0, 1)) : 1;
              ctx.save();
              ctx.beginPath();
              ctx.moveTo(archAnchor.x, archAnchor.y);
              ctx.quadraticCurveTo(w * 0.22, h * 0.78, p0.x, p0.y + 10);
              ctx.strokeStyle = `rgba(194, 65, 12, ${0.85 * arcProg})`;
              ctx.lineWidth = 2.4;
              ctx.setLineDash([6, 5]);
              ctx.lineDashOffset = -tSec * 28;
              ctx.stroke();
              ctx.setLineDash([]);

              // Clean pill label above arc (never overlaps dashed curve)
              const lbl = "new archive A_t recontextualizes π₀";
              ctx.font = "700 11px 'JetBrains Mono', monospace";
              const tw = ctx.measureText(lbl).width + 16;
              const lx = w * 0.42;
              const ly = h * 0.725;
              ctx.fillStyle = "rgba(255, 255, 255, 0.94)";
              ctx.strokeStyle = "rgba(254, 215, 170, 0.95)";
              ctx.lineWidth = 1.1;
              ctx.beginPath();
              ctx.roundRect(lx - tw / 2, ly - 13, tw, 20, 6);
              ctx.fill();
              ctx.stroke();
              ctx.fillStyle = "#c2410c";
              ctx.textAlign = "center";
              ctx.fillText(lbl, lx, ly);
              ctx.restore();
            }

            // Phase 3: New breakthrough branch curve from π₀ to π_new!
            if (phaseIdx === 3) {
              ctx.save();
              ctx.beginPath();
              ctx.moveTo(p0.x, p0.y);
              const ctrlX = w * 0.46, ctrlY = h * 0.46;
              // Draw quadratic Bezier up to t34
              const steps = 28;
              for (let s = 1; s <= steps; s++) {
                const u = (s / steps) * t34;
                const bx = (1 - u) * (1 - u) * p0.x + 2 * (1 - u) * u * ctrlX + u * u * pNew.x;
                const by = (1 - u) * (1 - u) * p0.y + 2 * (1 - u) * u * ctrlY + u * u * pNew.y;
                ctx.lineTo(bx, by);
              }
              ctx.strokeStyle = "#0f766e";
              ctx.lineWidth = 3.2;
              ctx.stroke();
              ctx.restore();
            }

            // Proposal distribution cloud
            const breathe = 1 + 0.045 * Math.sin(tSec * 3.1);
            drawProposalCloud(ctx, cx, cy, rx * breathe, ry * breathe, rot, cloudRgb, 1.0);

            // Sampled candidate particles
            const cosR = Math.cos(rot), sinR = Math.sin(rot);
            particlesPast.forEach(pt => {
              const life = (pt.phase + tSec * pt.speed) % 1;
              const dist = pt.rad * smooth(clamp(life * 1.4, 0, 1));
              const lx = Math.cos(pt.ang) * rx * dist;
              const ly = Math.sin(pt.ang) * ry * dist;
              const px = cx + lx * cosR - ly * sinR;
              const py = cy + lx * sinR + ly * cosR;
              const alpha = Math.sin(life * Math.PI);
              ctx.beginPath();
              ctx.arc(px, py, 2.9, 0, Math.PI * 2);
              ctx.fillStyle = pt.color;
              ctx.globalAlpha = 0.9 * alpha;
              ctx.fill();
              ctx.globalAlpha = 1;
            });

            // Archived policy beacons (retained, glowing teal!)
            const p0Pulse = phaseIdx >= 2 ? `rgba(194, 65, 12, ${0.45 + 0.3 * Math.sin(tSec * 5)})` : "rgba(15, 118, 110, 0.25)";
            drawPolicyNode(ctx, p0.x, p0.y, "π₀", {
              r: phaseIdx >= 2 ? 8.5 : 7.5,
              fill: phaseIdx >= 2 ? "#c2410c" : "#0f766e",
              stroke: "#ffffff",
              lw: 2.2,
              ring: p0Pulse,
              textColor: phaseIdx >= 2 ? "#c2410c" : "#0f766e"
            });
            if (t01 > 0.85) drawPolicyNode(ctx, p1.x, p1.y, "π₁", { r: 7, fill: "#ffffff", stroke: "#0f766e", lw: 2.2, textColor: "#0f766e" });
            if (t12 > 0.85) drawPolicyNode(ctx, p2.x, p2.y, "π₂", { r: 7, fill: "#ffffff", stroke: "#0f766e", lw: 2.2, textColor: "#0f766e" });

            if (phaseIdx === 3 && t34 > 0.25) {
              const nx = lerp(p0.x, pNew.x, t34);
              const ny = lerp(p0.y, pNew.y, t34);
              drawPolicyNode(ctx, nx, ny, "π_new", {
                r: 9,
                fill: "#0f766e",
                stroke: "#ffffff",
                lw: 2.4,
                ring: `rgba(20, 184, 166, ${0.45 + 0.3 * Math.sin(tSec * 5)})`,
                textColor: "#0f766e"
              });
            }

            // Breakthrough pill in phase 4
            if (phaseIdx === 3 && breakthroughGlow > 0.35) {
              ctx.globalAlpha = breakthroughGlow;
              ctx.fillStyle = "#f0fdfa";
              ctx.strokeStyle = "#5eead4";
              ctx.lineWidth = 1.4;
              ctx.beginPath();
              ctx.roundRect(w * 0.57, h * 0.62, w * 0.39, 28, 8);
              ctx.fill();
              ctx.stroke();
              ctx.font = "700 11.5px 'JetBrains Mono', monospace";
              ctx.fillStyle = "#0f766e";
              ctx.textAlign = "center";
              ctx.fillText("BREAKTHROUGH FRONTIER ★", w * 0.765, h * 0.62 + 18);
              ctx.globalAlpha = 1;
            }
          }
        }

        function tick(now) {
          const dt = Math.min(0.05, (now - lastTs) / 1000);
          lastTs = now;
          if (running) simTime = (simTime + dt) % TOTAL_SEC;
          if (running) drawFrame(simTime);
          requestAnimationFrame(tick);
        }

        phaseBtns.forEach(btn => {
          btn.addEventListener("click", () => {
            simTime = Number(btn.dataset.phase) * PHASE_SEC + 0.15;
            drawFrame(simTime);
          });
        });
        toggleBtn.addEventListener("click", () => {
          running = !running;
          toggleBtn.textContent = running ? "❚❚ Pause" : "▶ Play";
        });
        replayBtn.addEventListener("click", () => {
          simTime = 0;
          running = true;
          toggleBtn.textContent = "❚❚ Pause";
        });

        toggleBtn.textContent = running ? "❚❚ Pause" : "▶ Play";
        drawFrame(simTime);
        window.addEventListener("resize", () => drawFrame(simTime));
        requestAnimationFrame(tick);
      })();
