const DATA_FILE = "dashboard_data.json";

const statusBadge = document.getElementById("statusBadge");
const refreshBtn = document.getElementById("refreshBtn");
const datasetGrid = document.getElementById("datasetGrid");
const metricsTableBody = document.getElementById("metricsTableBody");
const winnerCard = document.getElementById("winnerCard");
const cvCards = document.getElementById("cvCards");
const graphGrid = document.getElementById("graphGrid");
const statCardTemplate = document.getElementById("statCardTemplate");
const graphCardTemplate = document.getElementById("graphCardTemplate");

function fmt(value, digits = 4) {
  return Number(value).toFixed(digits);
}

function betterForMetric(metric, lr, ann) {
  if (metric === "R2") {
    return ann > lr ? "ANN" : "Linear Regression";
  }
  return lr < ann ? "Linear Regression" : "ANN";
}

function clearNode(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function addStatCard(label, value) {
  const frag = statCardTemplate.content.cloneNode(true);
  frag.querySelector(".card-label").textContent = label;
  frag.querySelector(".card-value").textContent = value;
  datasetGrid.appendChild(frag);
}

function addGraphCard(title, src) {
  const frag = graphCardTemplate.content.cloneNode(true);
  const h3 = frag.querySelector("h3");
  const img = frag.querySelector("img");
  h3.textContent = title;
  img.src = src;
  img.alt = title;
  graphGrid.appendChild(frag);
}

function render(data) {
  clearNode(datasetGrid);
  clearNode(metricsTableBody);
  clearNode(cvCards);
  clearNode(graphGrid);

  addStatCard("Rows", String(data.dataset.rows));
  addStatCard("Columns", String(data.dataset.columns));
  addStatCard("Features", String(data.dataset.features));
  addStatCard("Train Size", String(data.dataset.train_size));
  addStatCard("Test Size", String(data.dataset.test_size));

  const rows = [
    { name: "MSE", lr: data.linear_regression.test.mse, ann: data.ann.test.mse },
    { name: "RMSE", lr: data.linear_regression.test.rmse, ann: data.ann.test.rmse },
    { name: "MAE", lr: data.linear_regression.test.mae, ann: data.ann.test.mae },
    { name: "R2", lr: data.linear_regression.test.r2, ann: data.ann.test.r2 },
  ];

  for (const row of rows) {
    const tr = document.createElement("tr");
    const winner = betterForMetric(row.name, row.lr, row.ann);
    tr.innerHTML = `
      <td>${row.name}</td>
      <td>${fmt(row.lr)}</td>
      <td>${fmt(row.ann)}</td>
      <td>${winner}</td>
    `;
    metricsTableBody.appendChild(tr);
  }

  winnerCard.textContent = `Best by Test RMSE: ${data.comparison.winner_test_rmse}`;

  const cvCardsData = [
    ["LR CV Mean RMSE", fmt(data.linear_regression.cv.mean_rmse)],
    ["ANN CV Mean RMSE", fmt(data.ann.cv.mean_rmse)],
    ["LR CV Std RMSE", fmt(data.linear_regression.cv.std_rmse)],
    ["ANN CV Std RMSE", fmt(data.ann.cv.std_rmse)],
    ["Stable Model", data.comparison.winner_cv_stability],
    ["Lower Overfitting Gap", data.comparison.winner_overfitting_gap],
  ];

  for (const [label, value] of cvCardsData) {
    const card = document.createElement("article");
    card.className = "card";
    card.innerHTML = `<p class="card-label">${label}</p><p class="card-value">${value}</p>`;
    cvCards.appendChild(card);
  }

  addGraphCard("Actual vs Predicted + Residuals", data.plots.predictions);
  addGraphCard("Cross-Validation Comparison", data.plots.cv);
  addGraphCard("Metrics Comparison", data.plots.metrics);
  addGraphCard("ANN Training History", data.plots.training_history);
}

async function loadData() {
  statusBadge.textContent = "Loading...";
  statusBadge.style.color = "#fff";

  try {
    const response = await fetch(`${DATA_FILE}?t=${Date.now()}`);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const data = await response.json();
    render(data);
    statusBadge.textContent = "Loaded";
    statusBadge.style.color = "#d3f9d8";
  } catch (error) {
    statusBadge.textContent = "Data not found. Run Python script first.";
    statusBadge.style.color = "#ffd8a8";
    clearNode(datasetGrid);
    clearNode(metricsTableBody);
    clearNode(cvCards);
    clearNode(graphGrid);
  }
}

refreshBtn.addEventListener("click", loadData);
loadData();
