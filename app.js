const canvas = document.getElementById("drawingCanvas");
const ctx = canvas.getContext("2d");
const clearBtn = document.getElementById("clearBtn");
const predictBtn = document.getElementById("predictBtn");
const resetBtn = document.getElementById("resetBtn");
const statusText = document.getElementById("statusText");
const predictionText = document.getElementById("predictionText");
const summaryList = document.getElementById("summaryList");
const suggestions = document.getElementById("suggestions");
const trainButtons = Array.from(document.querySelectorAll(".train-btn"));

let isDrawing = false;
let currentStroke = [];
let trainingExamples = [];
let activeHint = null;
let completedChallenges = new Set();

const prompts = [
  {
    title: "Train the AI on circles only.",
    body: "Draw one good circle, train it as circle, then draw a triangle and ask for a prediction.",
    label: "circle",
  },
  {
    title: "Teach the AI what squares look like.",
    body: "Reset the AI, then draw one good square with clear corners and train it as square before testing a circle.",
    label: "square",
  },
  {
    title: "Fool the AI with a rounded square.",
    body: "Train the AI on both circles and squares, then draw a square with rounded corners and ask the AI for a prediction. Then train the AI to recognize squares with rounded corners.",
    label: "rounded square",
  },
  {
    title: "Challenge it with a triangle.",
    body: "Make a three-sided shape and label it as triangle so the model can compare it to the others.",
    label: "triangle",
  },
  {
    title: "Test all shapes.",
    body: "Draw a different shape, and see whether it predicts correctly.",
    label: "circle",
  },
  {
    title: "Give the AI more examples.",
    body: "Add two or three examples for each label so the predictor has more than one thing to compare.",
    label: "square",
  },
  {
    title: "Make the model guess a tricky rounded shape.",
    body: "Draw a very soft, rounded square and ask the AI what it is.",
    label: "rounded square",
  },
  {
    title: "Are sides more important than corners?",
    body: "Rest the AI, then train it on a square and a circle (10 examples each), then draw a square with straight sides but rounded corners and ask the AI what it is. \nThen draw a square with curved sides but sharp corners and ask the AI what it is. \nWhat does the AI think is more important for a square: straight sides or sharp corners?",
    label: "square",
  },
  {
    title: "Try a triangle with an obtuse angle.",
    body: "Train it on all shapes. Draw a triangle with an obtuse angle and see if it still recognizes it as a triangle.",
    label: "triangle",
  },
  {
    title: "Draw untrained shapes and see what the AI predicts.",
    body: "Draw a shape that is not in the training set, like a star or a heart, and see what the AI predicts.",
    label: "square",
  },
  {
    title: "See whether it overfits to one style.",
    body: "Train the same label in one style, then draw it in a very different style and make a prediction. \nFor example, train the AI on square with using straight lines and then test using squiggly lines. \nTrain the AI on triangle with solid edges then test with dotted edges.",
    label: "circle",
  },
  {
    title: "Make a very small shape challenge.",
    body: "Draw tiny shapes, then ask the AI to classify it.",
    label: "triangle",
  },
  {
    title: "TRAIN THE MODEL ON CONFUSING DATA.",
    body: "GIVE THE AI CONFLICTING EXAMPLES TO SEE HOW IT HANDLES CONFUSING INFORMATION.",
    label: "triangle",
  },
  {
    title: "TRAIN THE MODEL ON FALSE DATA.",
    body: "GIVE THE AI FALSE EXAMPLES, DRAW A SQUARE AN TRAIN IT AS A CIRCLE. THE INTEGRITY OF THE AI DEPENDS ON THE INTEGRITY OF THE DEVELOPERS.",
    label: "triangle",
  },
];

function setStatus(message, tone = "neutral") {
  statusText.textContent = message;
  statusText.style.color =
    tone === "good" ? "#34d399" : tone === "warn" ? "#fbbf24" : "#f8fafc";
}

function drawPoint(point) {
  ctx.beginPath();
  ctx.arc(point.x, point.y, 2.2, 0, Math.PI * 2);
  ctx.fillStyle = "#0f172a";
  ctx.fill();
}

function drawStroke(from, to) {
  ctx.beginPath();
  ctx.moveTo(from.x, from.y);
  ctx.lineTo(to.x, to.y);
  ctx.strokeStyle = "#0f172a";
  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.stroke();
}

function clearCanvas() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  currentStroke = [];
  predictionText.textContent = "No prediction yet.";
  setStatus("Canvas cleared. Draw a new shape and teach it.");
}

function getPoint(event) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  return {
    x: (event.clientX - rect.left) * scaleX,
    y: (event.clientY - rect.top) * scaleY,
  };
}

function startDrawing(event) {
  isDrawing = true;
  currentStroke = [];
  const point = getPoint(event);
  currentStroke.push(point);
  drawPoint(point);
}

function continueDrawing(event) {
  if (!isDrawing) return;
  const point = getPoint(event);
  if (!currentStroke.length) {
    currentStroke.push(point);
  } else {
    drawStroke(currentStroke[currentStroke.length - 1], point);
    currentStroke.push(point);
  }
}

function endDrawing() {
  isDrawing = false;
  if (currentStroke.length < 2) {
    setStatus("That stroke was too short. Try a fuller shape.");
    return;
  }
  setStatus("Shape captured. Train it or make a prediction.");
}

function normalizePoints(points) {
  if (!points.length) return [];
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const width = Math.max(1, maxX - minX);
  const height = Math.max(1, maxY - minY);

  return points.map((point) => ({
    x: (point.x - minX) / width,
    y: (point.y - minY) / height,
  }));
}

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function computePathLength(points) {
  let total = 0;
  for (let i = 1; i < points.length; i += 1) {
    total += distance(points[i - 1], points[i]);
  }
  return total;
}

function computeShoelaceArea(points) {
  let area = 0;
  for (let i = 0; i < points.length; i += 1) {
    const next = points[(i + 1) % points.length];
    area += points[i].x * next.y - next.x * points[i].y;
  }
  return Math.abs(area) / 2;
}

function countCorners(points) {
  if (points.length < 3) return 0;
  let corners = 0;
  const sample = [];
  const step = Math.max(1, Math.floor(points.length / 10));

  for (let i = 0; i < points.length; i += step) {
    sample.push(points[i]);
  }

  if (sample.length < 3) return 0;
  for (let i = 1; i < sample.length - 1; i += 1) {
    const prev = sample[i - 1];
    const curr = sample[i];
    const next = sample[i + 1];
    const vectorA = { x: prev.x - curr.x, y: prev.y - curr.y };
    const vectorB = { x: next.x - curr.x, y: next.y - curr.y };
    const angle = Math.abs(
      Math.atan2(
        vectorA.x * vectorB.y - vectorA.y * vectorB.x,
        vectorA.x * vectorB.x + vectorA.y * vectorB.y,
      ),
    );
    if (angle > 0.8) corners += 1;
  }
  return corners;
}

function extractFeatures(points) {
  if (!points.length) return null;
  const normalized = normalizePoints(points);
  const pathLength = computePathLength(normalized);
  const area = computeShoelaceArea(normalized);
  const bboxArea = Math.max(
    1e-6,
    (Math.max(...normalized.map((p) => p.x)) -
      Math.min(...normalized.map((p) => p.x))) *
      (Math.max(...normalized.map((p) => p.y)) -
        Math.min(...normalized.map((p) => p.y))),
  );
  const center = { x: 0.5, y: 0.5 };
  const radialValues = normalized.map((point) => distance(point, center));
  const avgRadius =
    radialValues.reduce((sum, value) => sum + value, 0) / radialValues.length;
  const radialVariance =
    radialValues.reduce(
      (sum, value) => sum + Math.pow(value - avgRadius, 2),
      0,
    ) / radialValues.length;
  const aspect =
    (Math.max(...normalized.map((p) => p.x)) -
      Math.min(...normalized.map((p) => p.x))) /
    Math.max(
      1e-6,
      Math.max(...normalized.map((p) => p.y)) -
        Math.min(...normalized.map((p) => p.y)),
    );
  const circularity =
    pathLength > 0 ? (4 * Math.PI * area) / (pathLength * pathLength) : 0;
  const corners = countCorners(normalized);
  const density = pathLength / (bboxArea + 1e-6);

  return [aspect, circularity, corners, radialVariance, density];
}

function euclideanDistance(a, b) {
  return Math.sqrt(
    a.reduce((sum, value, index) => sum + Math.pow(value - b[index], 2), 0),
  );
}

function makePrediction(points) {
  if (!trainingExamples.length) {
    return { label: "none", confidence: 0 };
  }

  const features = extractFeatures(points);
  if (!features) return { label: "none", confidence: 0 };

  const neighbors = trainingExamples
    .map((example) => ({
      ...example,
      distance: euclideanDistance(features, example.features),
    }))
    .sort((a, b) => a.distance - b.distance)
    .slice(0, 3);

  const voteMap = {};
  let totalWeight = 0;

  neighbors.forEach((neighbor) => {
    const weight = 1 / (neighbor.distance + 0.01);
    voteMap[neighbor.label] = (voteMap[neighbor.label] || 0) + weight;
    totalWeight += weight;
  });

  const winner = Object.entries(voteMap).sort((a, b) => b[1] - a[1])[0];
  return {
    label: winner ? winner[0] : "none",
    confidence: winner ? Math.round((winner[1] / totalWeight) * 100) : 0,
  };
}

function trainCurrentShape(label) {
  if (!currentStroke.length) {
    setStatus("Draw a shape before training the AI.", "warn");
    return;
  }

  const features = extractFeatures(currentStroke);
  if (!features) {
    setStatus("The drawing is too small to learn from.", "warn");
    return;
  }

  trainingExamples.push({ label, features });
  updateSummary();
  setStatus(`Added ${label} to the training set.`, "good");
  clearCanvas();
}

function updateSummary() {
  const counts = trainingExamples.reduce((acc, example) => {
    acc[example.label] = (acc[example.label] || 0) + 1;
    return acc;
  }, {});

  summaryList.innerHTML = "";
  Object.entries(counts).forEach(([label, count]) => {
    const pill = document.createElement("span");
    pill.className = "summary-pill";
    pill.textContent = `${label}: ${count}`;
    summaryList.appendChild(pill);
  });

  if (!summaryList.children.length) {
    summaryList.innerHTML = '<span class="summary-pill">No examples yet</span>';
  }
}

function renderSuggestions() {
  suggestions.innerHTML = "";
  const sortedPrompts = prompts
    .map((prompt, index) => ({ ...prompt, index }))
    .sort((a, b) => {
      const aDone = completedChallenges.has(a.index);
      const bDone = completedChallenges.has(b.index);
      if (aDone === bDone) return a.index - b.index;
      return aDone ? 1 : -1;
    });

  sortedPrompts.forEach((prompt) => {
    const card = document.createElement("article");
    const isCompleted = completedChallenges.has(prompt.index);
    card.className = "suggestion-card";
    if (isCompleted) {
      card.classList.add("completed");
    }
    card.innerHTML = `
      <div class="suggestion-top">
        <label class="task-check">
          <input type="checkbox" ${isCompleted ? "checked" : ""} />
          <span class="checkmark"></span>
          <span>Done</span>
        </label>
        <h3>${prompt.title}</h3>
      </div>
      <p>${prompt.body}</p>
      <button data-label="${prompt.label}">Try this</button>
    `;

    const checkbox = card.querySelector('input[type="checkbox"]');
    checkbox.addEventListener("change", (event) => {
      if (event.target.checked) {
        completedChallenges.add(prompt.index);
      } else {
        completedChallenges.delete(prompt.index);
      }
      renderSuggestions();
    });

    card.querySelector("button").addEventListener("click", () => {
      activeHint = prompt.label;
      trainButtons.forEach((button) => {
        button.classList.toggle("active", button.dataset.label === activeHint);
      });
      setStatus(`Try drawing a ${prompt.label} and train it.`, "good");
    });
    suggestions.appendChild(card);
  });
}

canvas.addEventListener("pointerdown", (event) => {
  event.preventDefault();
  startDrawing(event);
});

canvas.addEventListener("pointermove", (event) => {
  event.preventDefault();
  continueDrawing(event);
});

canvas.addEventListener("pointerup", endDrawing);
canvas.addEventListener("pointerleave", endDrawing);
canvas.addEventListener("pointercancel", endDrawing);

clearBtn.addEventListener("click", clearCanvas);
predictBtn.addEventListener("click", () => {
  const prediction = makePrediction(currentStroke);
  if (prediction.label === "none") {
    setStatus("Train at least one example before predicting.", "warn");
    predictionText.textContent = "Train one example first.";
    return;
  }
  predictionText.textContent = `I think this is a ${prediction.label} (${prediction.confidence}% confidence).`;
  setStatus(`Prediction: ${prediction.label}.`, "good");
});

resetBtn.addEventListener("click", () => {
  trainingExamples = [];
  updateSummary();
  predictionText.textContent = "No prediction yet.";
  setStatus("The AI memory was reset. Train a few examples again.", "warn");
});

trainButtons.forEach((button) => {
  button.addEventListener("click", () => {
    trainCurrentShape(button.dataset.label);
    trainButtons.forEach((candidate) => {
      candidate.classList.toggle("active", candidate === button);
    });
  });
});

updateSummary();
renderSuggestions();
clearCanvas();
