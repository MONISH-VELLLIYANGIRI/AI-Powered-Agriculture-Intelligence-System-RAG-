const API_BASE = "http://127.0.0.1:8000";

const queryForm = document.getElementById("query-form");
const queryInput = document.getElementById("query-input");
const queryButton = document.getElementById("query-btn");

const queryLoading = document.getElementById("query-loading");
const queryError = document.getElementById("query-error");
const queryResult = document.getElementById("query-result");

const answerText = document.getElementById("answer-text");
const confidenceText = document.getElementById("confidence-text");
const reasoningList = document.getElementById("reasoning-list");
const sourcesList = document.getElementById("sources-list");

const insightsButton = document.getElementById("insights-btn");
const analyticsLoading = document.getElementById("analytics-loading");
const analyticsError = document.getElementById("analytics-error");
const analyticsResult = document.getElementById("analytics-result");

const soilCropContent = document.getElementById("soil-crop-content");
const seasonalContent = document.getElementById("seasonal-content");

async function parseErrorMessage(response, fallbackMessage) {
  try {
    const payload = await response.json();
    if (payload && typeof payload.detail === "string" && payload.detail.trim()) {
      return payload.detail;
    }
  } catch (_) {
    // Ignore parse errors and use fallback.
  }
  return fallbackMessage;
}

function show(el) {
  el.classList.remove("hidden");
}

function hide(el) {
  el.classList.add("hidden");
}

function setError(el, message) {
  el.textContent = message;
  show(el);
}

function clearList(ul) {
  while (ul.firstChild) {
    ul.removeChild(ul.firstChild);
  }
}

function appendListItems(container, items) {
  container.innerHTML = "";

  if (!items || items.length === 0) {
    container.innerHTML = "<p>No data available.</p>";
    return;
  }

  const list = document.createElement("ul");
  list.className = "clean-list";

  items.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    list.appendChild(li);
  });

  container.appendChild(list);
}

function renderSources(sources) {
  clearList(sourcesList);

  if (!sources || sources.length === 0) {
    const li = document.createElement("li");
    li.textContent = "No sources returned by API.";
    sourcesList.appendChild(li);
    return;
  }

  sources.forEach((src) => {
    const li = document.createElement("li");
    const sourceName = src.source || "unknown";
    const score = typeof src.score === "number" ? src.score.toFixed(3) : "-";
    const preview = src.preview || "No preview";
    li.textContent = `${sourceName} | score: ${score} | ${preview}`;
    sourcesList.appendChild(li);
  });
}

function renderReasoning(reasoning) {
  clearList(reasoningList);

  if (!reasoning || reasoning.length === 0) {
    const li = document.createElement("li");
    li.textContent = "No reasoning details provided.";
    reasoningList.appendChild(li);
    return;
  }

  reasoning.forEach((step) => {
    const li = document.createElement("li");
    li.textContent = step;
    reasoningList.appendChild(li);
  });
}

queryForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const question = queryInput.value.trim();
  if (!question) {
    setError(queryError, "Please enter a question before submitting.");
    return;
  }

  hide(queryError);
  hide(queryResult);
  show(queryLoading);
  queryButton.disabled = true;

  try {
    const response = await fetch(`${API_BASE}/query`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ question }),
    });

    if (!response.ok) {
      const message = await parseErrorMessage(
        response,
        `API error ${response.status}. Please verify backend configuration.`
      );
      throw new Error(message);
    }

    const data = await response.json();
    answerText.textContent = data.answer || "No answer returned.";

    const confidence =
      typeof data.confidence === "number"
        ? `${(data.confidence * 100).toFixed(1)}%`
        : "N/A";
    confidenceText.textContent = confidence;

    renderReasoning(data.reasoning);
    renderSources(data.sources);
    show(queryResult);
  } catch (error) {
    setError(
      queryError,
      `Unable to fetch recommendation right now. ${error.message}`
    );
  } finally {
    hide(queryLoading);
    queryButton.disabled = false;
  }
});

insightsButton.addEventListener("click", async () => {
  hide(analyticsError);
  hide(analyticsResult);
  show(analyticsLoading);
  insightsButton.disabled = true;

  try {
    const response = await fetch(`${API_BASE}/analytics/crop-insights`);
    if (!response.ok) {
      const message = await parseErrorMessage(
        response,
        `API error ${response.status}. Please verify backend configuration.`
      );
      throw new Error(message);
    }

    const data = await response.json();

    const soilItems = (data.best_crops_by_soil || []).map((row) => {
      const keys = Object.keys(row);
      const soilKey = keys.find((k) => k.toLowerCase().includes("soil"));
      const cropKey = keys.find((k) => k.toLowerCase().includes("crop"));
      const count = row.count ?? row.record_count ?? "-";
      return `${row[soilKey] ?? "Unknown soil"} -> ${row[cropKey] ?? "Unknown crop"} (${count})`;
    });

    const seasonalItems = (data.seasonal_patterns || []).map((row) => {
      const keys = Object.keys(row);
      const seasonKey = keys.find((k) => k.toLowerCase().includes("season"));
      const cropKey = keys.find((k) => k.toLowerCase().includes("crop"));
      const count = row.count ?? row.record_count ?? "-";
      return `${row[seasonKey] ?? "Unknown season"} -> ${row[cropKey] ?? "Unknown crop"} (${count})`;
    });

    appendListItems(soilCropContent, soilItems);
    appendListItems(seasonalContent, seasonalItems);
    show(analyticsResult);
  } catch (error) {
    setError(
      analyticsError,
      `Unable to fetch analytics right now. ${error.message}`
    );
  } finally {
    hide(analyticsLoading);
    insightsButton.disabled = false;
  }
});
