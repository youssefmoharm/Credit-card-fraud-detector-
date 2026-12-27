// FraudGuard web demo: fetches a trained model summary, draws PR curves,
// lets the user move the decision threshold, and scores single transactions.
(() => {
  const $ = (id) => document.getElementById(id);
  const COLORS = { "Random Forest": "#c8312b", "Logistic Regression": "#1a1a17", "K-Nearest Neighbors": "#a76a12", "XGBoost": "#2f6f4f" };
  const SHORT = { "Random Forest": "Random Forest", "Logistic Regression": "Logistic reg.", "K-Nearest Neighbors": "k-NN", "XGBoost": "XGBoost" };
  const BALANCE = { none: "no balancing", undersample: "undersampled", smote: "SMOTE" };
  const fmt = (x, d = 3) => (x == null || Number.isNaN(x) ? "–" : x.toFixed(d));
  const pct = (x) => `${(x * 100).toFixed(x < 0.01 ? 2 : 1)}%`;

  let model = null;          // latest /api/model payload
  let selected = null;       // index into model.examples
  let edited = null;         // feature values being edited
  let requestId = 0;

  const isReal = () => model.settings.data === "real";
  // The Kaggle file doesn't state a currency, so real amounts carry no symbol.
  const money = (v, d) => `${isReal() ? "" : "$"}${v.toFixed(d)}`;

  const settings = () => ({
    data: document.querySelector('input[name="data"]:checked').value,
    balancing: document.querySelector('input[name="bal"]:checked').value,
    fraud_rate: parseFloat(document.querySelector('input[name="rate"]:checked').value),
  });

  async function load() {
    const id = ++requestId;
    const s = settings();
    const status = $("trainStatus");
    const real = s.data === "real";
    $("balancing").hidden = $("fraudRate").hidden = real;
    status.textContent = real ? "Loading results…" : s.balancing === "smote" ? "Training with SMOTE (a few seconds)…" : "Training…";
    status.classList.add("busy");
    document.body.classList.add("is-busy");
    try {
      const res = await fetch(`/api/model?data=${s.data}&balancing=${s.balancing}&fraud_rate=${s.fraud_rate}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `Server returned ${res.status}`);
      if (id !== requestId) return; // a newer request superseded this one
      model = data;
      render();
      status.textContent = real
        ? `${data.models.length} models, trained offline on the Kaggle dataset of ${data.settings.rows.toLocaleString()} transactions`
        : `Trained ${data.models.length} models on ${data.settings.rows.toLocaleString()} rows in ${data.train_seconds}s`;
    } catch (err) {
      if (id === requestId) status.textContent = `Could not load: ${err.message}`;
    } finally {
      if (id === requestId) { status.classList.remove("busy"); document.body.classList.remove("is-busy"); }
    }
  }

  function render() {
    const rate = model.settings.fraud_rate;
    $("naiveAcc").textContent = pct(1 - rate);
    $("baseline").textContent = +rate.toFixed(4);
    $("dataNote").textContent = isReal()
      ? "Data: real, anonymised card payments made in Europe over two days in September 2013 (ULB Machine Learning Group, on Kaggle). V1 to V28 are PCA components, so nobody can say what each one means."
      : "Data: generated rows with the same 30 columns as the Kaggle dataset. Not real transactions.";
    $("cutoffNote").textContent = isReal()
      ? "Precision, recall and F1 use the cut-off that worked best for each model in cross-validation, before the test rows were touched."
      : "Precision, recall and F1 use a 0.5 cut-off.";
    $("impName").textContent = model.importance_model;
    $("thr").value = model.settings.threshold ?? 0.5;
    $("testMeta").textContent = `${model.test_rows.toLocaleString()} test rows, ${model.test_fraud} of them fraud`;
    $("bestName").textContent = model.best;
    renderTable();
    renderChart(true);
    updateThreshold();
    renderExamples();
    renderImportance();
  }

  function renderTable() {
    const rows = model.models.map((m) => {
      const k = m.metrics;
      return `<tr class="${m.name === model.best ? "best" : ""}">
        <td>${m.name}${m.balancing ? ` <small>${BALANCE[m.balancing]}</small>` : ""}</td>
        <td><span class="bar" style="width:${Math.round(k["PR AUC"] * 60)}px"></span>${fmt(k["PR AUC"])}</td>
        <td>${fmt(k["ROC AUC"])}</td><td>${fmt(k.Precision)}</td><td>${fmt(k.Recall)}</td><td>${fmt(k.F1)}</td>
      </tr>`;
    });
    $("modelRows").innerHTML = rows.join("");
  }

  // ---------- precision-recall chart ----------
  const W = 420, H = 320, PAD = { l: 44, r: 12, t: 12, b: 38 };
  const sx = (r) => PAD.l + r * (W - PAD.l - PAD.r);
  const sy = (p) => H - PAD.b - p * (H - PAD.t - PAD.b);

  function renderChart(animate) {
    const svg = $("prChart");
    let g = "";
    for (let i = 0; i <= 4; i++) {
      const v = i / 4;
      g += `<line class="grid" x1="${sx(0)}" x2="${sx(1)}" y1="${sy(v)}" y2="${sy(v)}"/>`;
      g += `<text x="${PAD.l - 8}" y="${sy(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`;
      g += `<text x="${sx(v)}" y="${H - PAD.b + 16}" text-anchor="middle">${v.toFixed(2)}</text>`;
    }
    g += `<line class="axis" x1="${sx(0)}" x2="${sx(1)}" y1="${sy(0)}" y2="${sy(0)}"/>`;
    g += `<line class="axis" x1="${sx(0)}" x2="${sx(0)}" y1="${sy(0)}" y2="${sy(1)}"/>`;
    g += `<text x="${sx(0.5)}" y="${H - 4}" text-anchor="middle">recall</text>`;
    g += `<text x="12" y="${sy(0.5)}" text-anchor="middle" transform="rotate(-90 12 ${sy(0.5)})">precision</text>`;
    const base = model.settings.fraud_rate;
    g += `<line class="baseline" x1="${sx(0)}" x2="${sx(1)}" y1="${sy(base)}" y2="${sy(base)}"/>`;
    g += `<text x="${sx(0) + 6}" y="${sy(base) - 6}">guessing</text>`;
    // draw best model last so it sits on top
    const order = [...model.models].sort((a) => (a.name === model.best ? 1 : -1));
    for (const m of order) {
      const d = m.pr.map(([r, p], i) => `${i ? "L" : "M"}${sx(r).toFixed(1)},${sy(p).toFixed(1)}`).join("");
      g += `<path class="curve${animate ? " draw" : ""}" d="${d}" stroke="${COLORS[m.name]}" style="--len:2000"/>`;
    }
    g += `<circle id="marker" class="marker" r="6" cx="${sx(0)}" cy="${sy(0)}"/>`;
    svg.innerHTML = g;
    $("legend").innerHTML = model.models
      .map((m) => `<span><i style="background:${COLORS[m.name]}"></i>${SHORT[m.name]} · PR AUC ${fmt(m.metrics["PR AUC"])}</span>`)
      .join("") + `<span><i style="background:repeating-linear-gradient(90deg,#6b675e 0 4px,transparent 4px 8px)"></i>no skill</span>`;
  }

  function updateThreshold() {
    const t = parseFloat($("thr").value);
    $("thrVal").textContent = t.toFixed(2);
    if (!model) return;
    const { y, p } = model.test_scores;
    let tp = 0, fp = 0, fn = 0, tn = 0;
    for (let i = 0; i < y.length; i++) {
      const flag = p[i] >= t;
      if (y[i] === 1) flag ? tp++ : fn++;
      else flag ? fp++ : tn++;
    }
    $("tp").textContent = tp; $("fp").textContent = fp.toLocaleString();
    $("fn").textContent = fn; $("tn").textContent = tn.toLocaleString();
    const recall = tp / Math.max(1, tp + fn);
    const precision = tp + fp ? tp / (tp + fp) : NaN;
    $("recall").textContent = pct(recall);
    $("precision").textContent = Number.isNaN(precision) ? "–" : pct(precision);
    $("alarmRatio").textContent = tp ? (fp / tp).toFixed(1) : "–";
    const m = $("marker");
    if (m) {
      m.setAttribute("cx", sx(recall));
      m.setAttribute("cy", sy(Number.isNaN(precision) ? 1 : precision));
    }
    document.querySelectorAll(".bar-thr").forEach((el) => { el.style.left = `${t * 100}%`; });
  }

  // ---------- examples and scoring ----------
  function topFeatures() {
    const imp = model.importance.map(([k]) => k).filter((k) => /^V\d+$/.test(k)).slice(0, 3);
    return ["Amount", ...imp];
  }

  function renderExamples() {
    const box = $("examples");
    box.innerHTML = "";
    model.examples.forEach((ex, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = `ex${ex.label ? " fraud" : ""}`;
      b.setAttribute("role", "option");
      b.setAttribute("aria-selected", "false");
      b.innerHTML = `<span class="dot" aria-hidden="true"></span>${money(ex.features.Amount, 2)}`;
      b.title = ex.label ? "A known fraud row from the test set" : "A known legitimate row from the test set";
      b.setAttribute("aria-label", `${ex.label ? "Known fraud" : "Known legitimate"} transaction of ${money(ex.features.Amount, 2)}`);
      b.addEventListener("click", () => pick(i));
      box.append(b);
    });
    selected = null; edited = null;
    $("editor").innerHTML = "";
    $("scoreBtn").disabled = true;
    $("bars").innerHTML = '<p class="meta">Pick an example to score. Red dots are known fraud, green are legitimate.</p>';
    $("stamp").hidden = true;
  }

  function pick(i) {
    selected = i;
    edited = { ...model.examples[i].features };
    document.querySelectorAll(".ex").forEach((el, j) => el.setAttribute("aria-selected", String(i === j)));
    const ed = $("editor");
    ed.innerHTML = "";
    for (const f of topFeatures()) {
      const isAmt = f === "Amount";
      const v = edited[f];
      const min = isAmt ? 0 : Math.min(-8, Math.floor(v - 1));
      const max = isAmt ? Math.max(2500, Math.ceil(v * 1.5)) : Math.max(8, Math.ceil(v + 1));
      const id = `f-${f}`;
      ed.insertAdjacentHTML("beforeend",
        `<label for="${id}">${f}</label><input id="${id}" type="range" min="${min}" max="${max}" step="${isAmt ? 1 : 0.05}" value="${v}"><output for="${id}">${isAmt ? money(v, 0) : v.toFixed(2)}</output>`);
      const input = $(id), out = input.nextElementSibling;
      input.addEventListener("input", () => {
        edited[f] = parseFloat(input.value);
        out.textContent = isAmt ? money(edited[f], 0) : edited[f].toFixed(2);
      });
      input.addEventListener("change", score);
    }
    $("scoreBtn").disabled = false;
    score();
  }

  async function score() {
    if (!edited) return;
    const btn = $("scoreBtn");
    btn.disabled = true;
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ features: edited, ...settings() }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `Server returned ${res.status}`);
      const t = parseFloat($("thr").value);
      const probs = data.probabilities;
      const bestP = probs[model.best];
      const stamp = $("stamp");
      stamp.hidden = false;
      stamp.className = `stamp ${bestP >= t ? "flag" : "clear"}`;
      stamp.textContent = bestP >= t ? "Flagged" : "Cleared";
      // restart the stamp animation
      stamp.style.animation = "none"; void stamp.offsetWidth; stamp.style.animation = "";
      const truth = model.examples[selected].label ? "fraud" : "legitimate";
      const scored = model.models.filter((m) => m.name in probs);
      $("bars").innerHTML = scored.map((m) => {
        const p = probs[m.name];
        return `<div class="bar-row"><span>${SHORT[m.name]}${m.name === model.best ? " ★" : ""}</span>
          <div class="bar-track"><div class="bar-fill${p >= t ? " hot" : ""}" style="width:0"></div><div class="bar-thr" style="left:${t * 100}%"></div></div>
          <output>${(p * 100).toFixed(1)}%</output></div>`;
      }).join("") + `<p class="truth">The original row is ${truth}. The red tick is your threshold (${t.toFixed(2)}); the verdict uses the best model.</p>`;
      requestAnimationFrame(() => {
        document.querySelectorAll(".bar-fill").forEach((el, i) => {
          el.style.width = `${probs[scored[i].name] * 100}%`;
        });
      });
    } catch (err) {
      $("bars").innerHTML = `<p class="meta">Could not score: ${err.message}</p>`;
    } finally {
      btn.disabled = false;
    }
  }

  function renderImportance() {
    const max = Math.max(...model.importance.map(([, v]) => v), 0.0001);
    $("importance").innerHTML = model.importance
      .map(([k, v], i) => `<div class="imp-row"><span>${k}</span><div class="imp-bar" style="width:${(v / max) * 100}%;animation-delay:${i * 40}ms"></div><output>${v.toFixed(3)}</output></div>`)
      .join("");
  }

  $("thr").addEventListener("input", updateThreshold);
  $("thr").addEventListener("change", () => { if (edited) score(); });
  $("scoreBtn").addEventListener("click", score);
  document.querySelectorAll('input[name="data"], input[name="bal"], input[name="rate"]').forEach((el) => el.addEventListener("change", load));
  load();
})();
