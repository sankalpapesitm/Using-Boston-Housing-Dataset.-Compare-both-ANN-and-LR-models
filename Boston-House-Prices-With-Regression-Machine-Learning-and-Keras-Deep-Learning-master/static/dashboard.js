const DATA_FILE = "/api/data";
const RUN_API = "/api/run";
const STATUS_API = "/api/status";

const statusBadge = document.getElementById("statusBadge");
const runBtn = document.getElementById("runBtn");
const refreshBtn = document.getElementById("refreshBtn");
const datasetGrid = document.getElementById("datasetGrid");
const metricsTableBody = document.getElementById("metricsTableBody");
const winnerCard = document.getElementById("winnerCard");
const cvCards = document.getElementById("cvCards");
const graphGrid = document.getElementById("graphGrid");
const progressContainer = document.getElementById("progressContainer");
const progressBar = document.getElementById("progressBar");
const progressText = document.getElementById("progressText");
const statCardTemplate = document.getElementById("statCardTemplate");
const graphCardTemplate = document.getElementById("graphCardTemplate");
const graphModal = document.getElementById("graphModal");
const modalTitle = document.getElementById("modalTitle");
const modalImage = document.getElementById("modalImage");
const modalDescription = document.getElementById("modalDescription");
const modalClose = document.querySelector(".modal-close");

let statusTimer = null;
let hasLoadedAfterRun = false;
let awaitingRunCompletion = false;
let renderVersion = Date.now();
let cacheBuster = Math.random().toString(36).substring(2, 9);

// Graph descriptions database
const graphDescriptions = {
  "model_comparison_predictions.png": {
    title: "Actual vs Predicted + Residuals",
    description: `
      <h4>Overview</h4>
      <p>This graph shows how well each model predicts housing prices compared to actual values.</p>
      
      <h4>Key Components</h4>
      <ul>
        <li><strong>Left Plot:</strong> Actual vs Predicted prices - points close to the diagonal line indicate accurate predictions</li>
        <li><strong>Right Plot:</strong> Residuals (prediction errors) - shows how far off predictions are from actual values</li>
      </ul>
      
      <h4>What to Look For</h4>
      <ul>
        <li>Points clustered near the diagonal = good model performance</li>
        <li>Random residuals = model is not biased</li>
        <li>Residuals increasing with price = potential heteroscedasticity</li>
      </ul>
      
      <h4>Model Comparison</h4>
      <p>Compare the scatter patterns: Linear Regression typically shows linear trends while ANN may capture more complex patterns.</p>
    `
  },
  "cv_comparison.png": {
    title: "Cross-Validation Comparison",
    description: `
      <h4>Overview</h4>
      <p>Cross-validation evaluates model stability by testing on different data splits. This graph compares the performance across folds.</p>
      
      <h4>What It Shows</h4>
      <ul>
        <li><strong>Error bars:</strong> Represent standard deviation across CV folds (lower = more stable)</li>
        <li><strong>Bars height:</strong> Average RMSE value (lower = better performance)</li>
      </ul>
      
      <h4>Interpretation</h4>
      <ul>
        <li>Shorter error bars = more consistent performance</li>
        <li>Lower average RMSE = better predictive accuracy</li>
        <li>Wide error bars indicate model variance between folds</li>
      </ul>
      
      <h4>Stability Analysis</h4>
      <p>Linear Regression typically shows more consistent results, while ANN may vary more depending on random initialization.</p>
    `
  },
  "metrics_comparison.png": {
    title: "Metrics Comparison",
    description: `
      <h4>Overview</h4>
      <p>Direct comparison of key performance metrics between Linear Regression and ANN models.</p>
      
      <h4>Metrics Explained</h4>
      <ul>
        <li><strong>MSE (Mean Squared Error):</strong> Average squared difference - penalizes large errors more</li>
        <li><strong>RMSE (Root MSE):</strong> Square root of MSE - same units as target (prices)</li>
        <li><strong>MAE (Mean Absolute Error):</strong> Average absolute difference - more interpretable</li>
        <li><strong>R² Score:</strong> Coefficient of determination (0-1) - higher is better</li>
      </ul>
      
      <h4>How to Read</h4>
      <ul>
        <li>Lower MSE, RMSE, MAE = better predictions</li>
        <li>Higher R² = model explains more variance</li>
      </ul>
      
      <h4>Winner Analysis</h4>
      <p>The model with shorter bars and higher R² score is the best performer on test data.</p>
    `
  },
  "ann_training_history.png": {
    title: "ANN Training History",
    description: `
      <h4>Overview</h4>
      <p>Shows how the Artificial Neural Network's performance improves during training (epochs).</p>
      
      <h4>What Each Line Shows</h4>
      <ul>
        <li><strong>Training Loss:</strong> Error on training data - should decrease steadily</li>
        <li><strong>Validation Loss:</strong> Error on validation data - indicates generalization</li>
      </ul>
      
      <h4>Interpretation</h4>
      <ul>
        <li>Both lines decreasing = good training</li>
        <li>Training decreases but validation increases = overfitting</li>
        <li>Plateau = network stopped learning effectively</li>
      </ul>
      
      <h4>Early Stopping</h4>
      <p>Training stops when validation loss stops improving, preventing overfitting and saving time.</p>
    `
  }
};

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

function showProgress(stage, percent) {
  progressContainer.style.display = "flex";
  progressBar.style.width = percent + "%";
  progressText.textContent = stage;
}

function hideProgress() {
  progressContainer.style.display = "none";
}

function addStatCard(label, value) {
  const frag = statCardTemplate.content.cloneNode(true);
  frag.querySelector(".card-label").textContent = label;
  frag.querySelector(".card-value").textContent = value;
  const card = frag.querySelector(".card");
  card.style.animation = "fadeInUp 0.5s ease forwards";
  datasetGrid.appendChild(frag);
}

function addGraphCard(title, src) {
  const frag = graphCardTemplate.content.cloneNode(true);
  const h3 = frag.querySelector("h3");
  const img = frag.querySelector("img");
  const card = frag.querySelector(".card");
  h3.textContent = title;
  // Use both timestamp and random cache buster to force fresh image loads
  img.src = `/plots/${src}?v=${renderVersion}&r=${cacheBuster}`;
  img.alt = title;
  card.style.animation = "fadeInUp 0.5s ease forwards";
  
  // Add click handler to open modal
  card.addEventListener("click", () => openGraphModal(title, img.src, src));
  
  graphGrid.appendChild(frag);
}

function openGraphModal(title, imageSrc, filename) {
  // Batch DOM updates for better performance
  requestAnimationFrame(() => {
    // Get description or use default
    const desc = graphDescriptions[filename] || {
      title: title,
      description: "<p>Graph analysis details not available. Please check the visualization above.</p>"
    };
    
    modalTitle.textContent = title;
    modalDescription.innerHTML = desc.description;
    modalImage.src = imageSrc;
    graphModal.style.display = "flex";
    document.body.style.overflow = "hidden";
  });
}

function closeGraphModal() {
  requestAnimationFrame(() => {
    graphModal.style.display = "none";
    document.body.style.overflow = "auto";
  });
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

  rows.forEach((row, index) => {
    const tr = document.createElement("tr");
    const winner = betterForMetric(row.name, row.lr, row.ann);
    tr.innerHTML = `
      <td class="metric-cell">${row.name}</td>
      <td class="metric-cell"><strong>${fmt(row.lr)}</strong></td>
      <td class="metric-cell"><strong>${fmt(row.ann)}</strong></td>
      <td class="metric-cell winner-text">${winner}</td>
    `;
    tr.style.animation = `fadeInLeft 0.4s ease ${index * 0.08}s forwards`;
    tr.style.opacity = "0";
    metricsTableBody.appendChild(tr);
  });

  winnerCard.innerHTML = `<span class="trophy-icon">🏆</span> Best by Test RMSE: <strong>${data.comparison.winner_test_rmse}</strong>`;
  winnerCard.style.animation = "slideIn 0.5s ease";

  const cvCardsData = [
    ["LR CV Mean RMSE", fmt(data.linear_regression.cv.mean_rmse)],
    ["ANN CV Mean RMSE", fmt(data.ann.cv.mean_rmse)],
    ["LR CV Std RMSE", fmt(data.linear_regression.cv.std_rmse)],
    ["ANN CV Std RMSE", fmt(data.ann.cv.std_rmse)],
    ["Stable Model", data.comparison.winner_cv_stability],
    ["Lower Overfitting Gap", data.comparison.winner_overfitting_gap],
  ];

  cvCardsData.forEach((item, index) => {
    const card = document.createElement("article");
    card.className = "card cv-card";
    card.innerHTML = `<p class="card-label">${item[0]}</p><p class="card-value">${item[1]}</p>`;
    card.style.animation = `fadeInUp 0.5s ease ${index * 0.08}s forwards`;
    card.style.opacity = "0";
    cvCards.appendChild(card);
  });

  addGraphCard("Actual vs Predicted + Residuals", data.plots.predictions);
  addGraphCard("Cross-Validation Comparison", data.plots.cv);
  addGraphCard("Metrics Comparison", data.plots.metrics);
  addGraphCard("ANN Training History", data.plots.training_history);
}

async function loadData() {
  showProgress("Loading latest results...", 20);
  statusBadge.textContent = "Loading...";
  statusBadge.style.color = "#fff";

  try {
    // Generate new unique identifiers to force fresh loads
    renderVersion = Date.now();
    cacheBuster = Math.random().toString(36).substring(2, 9);
    
    const cacheKey = Date.now();
    const response = await fetch(`${DATA_FILE}?t=${cacheKey}`);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    showProgress("Rendering charts...", 60);
    const data = await response.json();
    
    render(data);
    
    showProgress("Complete!", 100);
    setTimeout(() => hideProgress(), 800);
    
    statusBadge.textContent = "Loaded";
    statusBadge.style.color = "#d3f9d8";
  } catch (error) {
    hideProgress();
    statusBadge.textContent = "Data not found. Run Python script first.";
    statusBadge.style.color = "#ffd8a8";
    clearNode(datasetGrid);
    clearNode(metricsTableBody);
    clearNode(cvCards);
    clearNode(graphGrid);
  }
}

async function pollStatus() {
  try {
    const response = await fetch(`${STATUS_API}?t=${Date.now()}`);
    if (!response.ok) return;

    const status = await response.json();

    if (status.running) {
      runBtn.disabled = true;
      refreshBtn.disabled = true;
      hasLoadedAfterRun = false;
      awaitingRunCompletion = true;
      
      // Show dynamic progress based on run time
      const logCount = (status.logs || []).length;
      let progressPercent = Math.min(85, 20 + (logCount * 0.5));
      let stage = `Running ${status.mode || "fast"} mode... (${logCount} steps)`;
      
      showProgress(stage, progressPercent);
      statusBadge.textContent = `Running (${status.mode || "fast"})...`;
      statusBadge.style.color = "#ffe066";
      return;
    }

    runBtn.disabled = false;
    refreshBtn.disabled = false;
    hideProgress();

    if (awaitingRunCompletion && status.return_code === 0) {
      if (status.has_data) {
        statusBadge.textContent = "Run complete";
        statusBadge.style.color = "#d3f9d8";
        await loadData();
        hasLoadedAfterRun = true;
      } else {
        statusBadge.textContent = "Run complete, but data file missing";
        statusBadge.style.color = "#ffd8a8";
      }
      awaitingRunCompletion = false;
    } else if (status.return_code !== null) {
      if (awaitingRunCompletion) {
        statusBadge.textContent = "Run failed. Try again.";
        statusBadge.style.color = "#ffa8a8";
      }
      awaitingRunCompletion = false;
    }
  } catch (_error) {
    statusBadge.textContent = "Status unavailable";
    statusBadge.style.color = "#ffd8a8";
  }
}

async function startRun() {
  runBtn.disabled = true;
  refreshBtn.disabled = true;
  
  // Clear old data and graphics
  clearNode(datasetGrid);
  clearNode(metricsTableBody);
  clearNode(winnerCard);
  clearNode(cvCards);
  clearNode(graphGrid);
  
  // Force new cache identifiers for this run
  renderVersion = Date.now();
  cacheBuster = Math.random().toString(36).substring(2, 9);
  
  awaitingRunCompletion = true;
  hasLoadedAfterRun = false;
  
  showProgress("Initializing analysis...", 5);
  statusBadge.textContent = "Starting analysis...";
  statusBadge.style.color = "#ffe066";

  try {
    const response = await fetch(RUN_API, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "full" }),
    });

    if (!response.ok) {
      const details = await response.json().catch(() => ({}));
      throw new Error(details.error || `HTTP ${response.status}`);
    }

    statusBadge.textContent = "Started";
    statusBadge.style.color = "#ffe066";
  } catch (error) {
    hideProgress();
    runBtn.disabled = false;
    refreshBtn.disabled = false;
    awaitingRunCompletion = false;
    statusBadge.textContent = "Start failed";
    statusBadge.style.color = "#ffa8a8";
  }
}

refreshBtn.addEventListener("click", async () => {
  // Force clear all cached data and regenerate cache busters
  renderVersion = Date.now();
  cacheBuster = Math.random().toString(36).substring(2, 9);
  await loadData();
});
runBtn.addEventListener("click", startRun);

// Modal event listeners
modalClose.addEventListener("click", closeGraphModal);
graphModal.querySelector(".modal-overlay").addEventListener("click", closeGraphModal);

// Close modal on Escape key
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && graphModal.style.display !== "none") {
    closeGraphModal();
  }
});

if (statusTimer) {
  clearInterval(statusTimer);
}
statusTimer = setInterval(pollStatus, 2000);

pollStatus();
loadData();
