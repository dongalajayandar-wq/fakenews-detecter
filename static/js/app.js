(() => {
  const form = document.querySelector("#analysisForm");
  const titleField = document.querySelector("#headline");
  const textField = document.querySelector("#articleText");
  const count = document.querySelector("#characterCount");
  const message = document.querySelector("#formMessage");
  const submitButton = document.querySelector("#analyzeButton");
  const resultPanel = document.querySelector("#resultPanel");
  const resultTitle = document.querySelector("#resultTitle");
  const explanation = document.querySelector("#resultExplanation");
  const signalList = document.querySelector("#signalList");
  let lastSummary = "";

  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[char]));
  const setMessage = (text, kind = "") => { message.textContent = text; message.className = `form-message ${kind}`.trim(); };
  const headline = () => titleField.value.trim() || textField.value.trim().split(/\n/)[0].slice(0, 100);
  const searchUrl = (base, query) => `${base}${encodeURIComponent(query || "news coverage")}`;

  function updateSearchLinks() {
    const query = headline();
    document.querySelector("#googleNewsLink").href = searchUrl("https://news.google.com/search?q=", query);
    document.querySelector("#reutersLink").href = searchUrl("https://www.google.com/search?q=site%3Areuters.com+", query);
    document.querySelector("#bbcLink").href = searchUrl("https://www.google.com/search?q=site%3Abbc.com%2Fnews+", query);
  }

  async function api(url, options = {}) {
    const response = await fetch(url, {headers: {"Content-Type":"application/json", ...(options.headers || {})}, ...options});
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || "Something went wrong. Please try again.");
    return data;
  }

  async function loadModelStatus() {
    const indicator = document.querySelector(".model-indicator");
    try {
      const status = await api("/api/model-status");
      document.querySelector("#modelStatusText").textContent = status.ready ? "Model ready" : "Model not trained";
      indicator.classList.toggle("ready", Boolean(status.ready));
    } catch {
      document.querySelector("#modelStatusText").textContent = "Model status unavailable";
    }
  }

  function updateCount() {
    count.textContent = `${textField.value.length.toLocaleString()} / 30,000`;
    updateSearchLinks();
  }

  function showResult(data) {
    const fake = data.prediction === "FAKE";
    const label = fake ? "LIKELY UNTRUE" : "LIKELY TRUE";
    const score = Number(data.confidence || 0);
    document.querySelector("#scoreValue").textContent = (score / 10).toFixed(1);
    document.querySelector("#predictionLabel").textContent = label;
    document.querySelector("#scoreSubtext").textContent = `Model preference: ${score.toFixed(1)}% for the ${fake ? "fake" : "real"} class.`;
    document.querySelector("#gaugeNeedle").style.transform = `rotate(${(score * 1.8 - 90).toFixed(1)}deg)`;
    const chip = document.querySelector("#resultChip");
    chip.hidden = false;
    chip.textContent = fake ? "LIKELY FAKE" : "LIKELY REAL";
    chip.classList.toggle("is-fake", fake);
    resultPanel.hidden = false;
    resultTitle.textContent = `${fake ? "Likely fake" : "Likely real"} · ${score.toFixed(1)}% model preference`;
    const articleFlag = document.querySelector("#articleFlag");
    const articleHighlight = document.querySelector("#articleHighlight");
    articleHighlight.textContent = data.original_text ?? `${data.title}\n\n${textField.value}`;
    articleHighlight.classList.toggle("is-flagged", fake);
    articleHighlight.tabIndex = fake ? 0 : -1;
    if (fake) {
      articleHighlight.dataset.tooltip = "Potentially misleading content";
      articleHighlight.setAttribute("title", "Potentially misleading content");
      articleHighlight.setAttribute("aria-describedby", "articleFlag");
    } else {
      delete articleHighlight.dataset.tooltip;
      articleHighlight.removeAttribute("title");
      articleHighlight.removeAttribute("aria-describedby");
    }
    articleFlag.hidden = !fake;
    const signals = Array.isArray(data.signals) ? data.signals : [];
    explanation.textContent = signals.length
      ? `The text patterns most aligned with this class include ${signals.join(", ")}. These are model signals, not evidence that the underlying claims are true.`
      : `The text patterns were closer to examples labeled ${fake ? "fake" : "real"} in the training data. This result does not check the article’s claims against sources.`;
    signalList.replaceChildren(...signals.map((term) => {
      const tag = document.createElement("span"); tag.className = "signal-tag"; tag.textContent = term; return tag;
    }));
    lastSummary = `${data.title}\nPrediction: ${data.prediction}\nModel preference: ${score.toFixed(1)}%\n${explanation.textContent}\n${data.disclaimer}`;
    setMessage("Analysis saved to your history.", "is-success");
    loadStats();
    loadHistoryCount();
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const payload = {title: titleField.value, text: textField.value};
    if (!payload.title.trim() && !payload.text.trim()) { setMessage("Add a headline or article text first.", "is-error"); return; }
    resultPanel.hidden = true;
    document.querySelector("#resultChip").hidden = true;
    document.querySelector("#scoreValue").textContent = "—";
    document.querySelector("#predictionLabel").textContent = "AWAITING ARTICLE";
    document.querySelector("#scoreSubtext").textContent = "Your model assessment will appear here.";
    document.querySelector("#gaugeNeedle").style.transform = "rotate(0deg)";
    submitButton.disabled = true;
    submitButton.classList.add("is-loading");
    submitButton.querySelector(".button-label").textContent = "Reading patterns";
    setMessage("Comparing the text with patterns learned from the training data…");
    try { showResult(await api("/api/predict", {method:"POST", body:JSON.stringify(payload)})); }
    catch (error) { setMessage(error.message, "is-error"); }
    finally { submitButton.disabled = false; submitButton.classList.remove("is-loading"); submitButton.querySelector(".button-label").textContent = "Analyze article"; }
  });

  textField.addEventListener("input", updateCount);
  titleField.addEventListener("input", updateSearchLinks);
  document.querySelector("#clearButton").addEventListener("click", () => {
    form.reset(); updateCount(); resultPanel.hidden = true; document.querySelector("#resultChip").hidden = true;
    document.querySelector("#scoreValue").textContent = "—"; document.querySelector("#predictionLabel").textContent = "AWAITING ARTICLE";
    document.querySelector("#scoreSubtext").textContent = "Your model assessment will appear here.";
    document.querySelector("#gaugeNeedle").style.transform = "rotate(0deg)"; setMessage(""); titleField.focus();
  });
  document.querySelector("#pasteButton").addEventListener("click", async () => {
    try { textField.value = await navigator.clipboard.readText(); updateCount(); setMessage("Text pasted from your clipboard.", "is-success"); textField.focus(); }
    catch { setMessage("Clipboard access is unavailable. Paste directly into the article field.", "is-error"); textField.focus(); }
  });
  document.querySelector("#copyResultButton").addEventListener("click", async (event) => {
    if (!lastSummary) return;
    try { await navigator.clipboard.writeText(lastSummary); event.currentTarget.textContent = "Copied"; setTimeout(() => { event.currentTarget.textContent = "Copy summary"; }, 1500); }
    catch { setMessage("Clipboard access is unavailable. Select and copy the result text instead.", "is-error"); }
  });

  function setView(view) {
    const history = view === "history";
    document.querySelector("#analyzeView").hidden = history;
    document.querySelector("#historyView").hidden = !history;
    document.querySelectorAll("[data-view-target]").forEach((button) => {
      button.classList.toggle("is-active", button.dataset.viewTarget === view && button.classList.contains("nav-link"));
      button.classList.toggle("is-current", button.dataset.viewTarget === view && button.classList.contains("rail-nav"));
    });
    if (history) { loadStats(); loadHistory(); }
  }
  document.querySelectorAll("[data-view-target]").forEach((button) => button.addEventListener("click", () => setView(button.dataset.viewTarget)));

  async function loadStats() {
    try {
      const stats = await api("/api/stats");
      document.querySelector("#totalStat").textContent = stats.total.toLocaleString();
      document.querySelector("#realStat").textContent = stats.real.toLocaleString();
      document.querySelector("#fakeStat").textContent = stats.fake.toLocaleString();
    } catch { /* history remains usable if stats cannot refresh */ }
  }
  async function loadHistoryCount() {
    try { const data = await api("/api/stats"); document.querySelector("#historyCount").textContent = data.total; }
    catch { /* leave the last known count in place */ }
  }
  async function loadHistory() {
    const list = document.querySelector("#historyList");
    list.innerHTML = '<p class="history-empty">Loading your analyses…</p>';
    try {
      const data = await api("/api/history?limit=50");
      if (!data.items.length) { list.innerHTML = '<p class="history-empty">Nothing here yet. Your analyzed articles will appear here.</p>'; return; }
      list.innerHTML = data.items.map((item) => {
        const fake = item.prediction === "FAKE";
        const date = new Date(item.created_at).toLocaleString(undefined, {dateStyle:"medium", timeStyle:"short"});
        return `<article class="history-row"><div><button class="history-open" type="button" data-id="${item.id}"><span class="history-row-title">${esc(item.title || item.news_text.slice(0, 90))}</span></button><div class="history-row-meta">${esc(date)}</div></div><span class="history-tag ${fake ? "is-fake" : ""}">${fake ? "LIKELY FAKE" : "LIKELY REAL"}</span><span class="history-score">${Number(item.confidence).toFixed(1)}% model score</span><button class="delete-row" type="button" data-delete="${item.id}" aria-label="Delete analysis" title="Delete analysis">×</button></article>`;
      }).join("");
      list.querySelectorAll(".history-open").forEach((button) => button.addEventListener("click", () => {
        const item = data.items.find((row) => row.id === Number(button.dataset.id)); if (!item) return;
        titleField.value = ""; textField.value = item.news_text; updateCount();
        resultPanel.hidden = true; document.querySelector("#resultChip").hidden = true;
        document.querySelector("#scoreValue").textContent = "—";
        document.querySelector("#predictionLabel").textContent = "AWAITING ARTICLE";
        document.querySelector("#scoreSubtext").textContent = "Your model assessment will appear here.";
        document.querySelector("#gaugeNeedle").style.transform = "rotate(0deg)";
        setView("analyze"); setMessage("Previous article loaded. Analyze it again to refresh its assessment.");
      }));
      list.querySelectorAll("[data-delete]").forEach((button) => button.addEventListener("click", async () => {
        try { await api(`/api/history/${button.dataset.delete}`, {method:"DELETE"}); await Promise.all([loadHistory(),loadStats(),loadHistoryCount()]); }
        catch (error) { list.insertAdjacentHTML("afterbegin", `<p class="history-empty">${esc(error.message)}</p>`); }
      }));
    } catch (error) { list.innerHTML = `<p class="history-empty">${esc(error.message)}</p>`; }
  }
  document.querySelector("#clearHistoryButton").addEventListener("click", async () => {
    if (!window.confirm("Clear every saved analysis from this device?")) return;
    try { await api("/api/history", {method:"DELETE"}); await Promise.all([loadHistory(),loadStats(),loadHistoryCount()]); }
    catch (error) { document.querySelector("#historyList").innerHTML = `<p class="history-empty">${esc(error.message)}</p>`; }
  });

  updateCount(); loadModelStatus(); loadHistoryCount();
})();

