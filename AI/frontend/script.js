const API_URL =
    window.location.port === "5000"
        ? "/compare"
        : "http://127.0.0.1:5000/compare";

const analyzeButton = document.getElementById("analyzeButton");
const inputText = document.getElementById("inputText");
const resultsGrid = document.getElementById("resultsGrid");
const tfidfBar = document.getElementById("tfidfBar");
const transformerBar = document.getElementById("transformerBar");
const tfidfAccuracy = document.getElementById("tfidfAccuracy");
const transformerAccuracy = document.getElementById("transformerAccuracy");

function normalizeConfidence(confidence) {
    if (confidence == null) {
        return null;
    }

    let value = confidence;
    if (typeof value === "string") {
        value = value.trim().replace(/%$/, "");
        value = parseFloat(value);
    }
    if (typeof value !== "number" || Number.isNaN(value)) {
        return null;
    }

    if (value > 1) {
        value = value / 100;
    }

    return Math.max(0, Math.min(1, value));
}

function formatConfidence(confidence) {
    const normalized = normalizeConfidence(confidence);
    if (normalized === null) {
        return "N/A";
    }

    return `${(normalized * 100).toFixed(2)}%`;
}

function formatWords(words, emptyText = "None detected") {
    if (!words || words.length === 0) {
        return `<span class="empty-state">${emptyText}</span>`;
    }

    return words.map((word) => `<span class="word-pill">${word}</span>`).join("");
}

function confidenceToPercent(confidence) {
    const normalized = normalizeConfidence(confidence);
    if (normalized === null) {
        return 0;
    }

    return Math.max(0, Math.min(100, normalized * 100));
}

function updateConfidenceChart(item) {
    const tfidfScore = confidenceToPercent(item.tfidf?.confidence);
    const transformerAvailable = item.transformer?.prediction !== "unavailable";
    const transformerScore = transformerAvailable
        ? confidenceToPercent(item.transformer?.confidence)
        : 0;

    console.log("updateConfidenceChart", {
        tfidfScore,
        transformerScore,
        tfidfConfidence: item.tfidf?.confidence,
        transformerConfidence: item.transformer?.confidence,
    });

    tfidfBar.style.height = `${tfidfScore}%`;
    transformerBar.style.height = `${transformerScore}%`;
    tfidfAccuracy.textContent = formatConfidence(item.tfidf?.confidence);
    transformerAccuracy.textContent = transformerAvailable
        ? formatConfidence(item.transformer?.confidence)
        : "N/A";
}

function modelResultTemplate(title, result, words, architectureClass) {
    return `
        <div class="model-result ${architectureClass}">
            <div class="model-header">
                <p class="model-name">${title}</p>
                <span class="prediction-badge ${result.prediction}">${result.prediction}</span>
            </div>
            <div class="metric-row">
                <span>Confidence</span>
                <strong>${formatConfidence(result.confidence)}</strong>
            </div>
            <div class="word-section">
                <p>Abusive Word List</p>
                <div class="word-list">${formatWords(words)}</div>
            </div>
        </div>
    `;
}

function logApiCall(message, data) {
    console.log(`[Frontend] ${message}`, data);
}

function renderResults(results) {
    const item = results[0];
    const tfidfWords = item.tfidf_abusive_words_found || item.abusive_words_found || [];
    const transformerWords = item.transformer_abusive_words_found || [];
    const transformerCard =
        item.transformer?.prediction === "unavailable"
            ? ""
            : modelResultTemplate(
                  "Transformer / BERT",
                  item.transformer,
                  transformerWords,
                  "transformer-result"
              );

    resultsGrid.innerHTML = `
        <article class="result-card">
            <h3>Input Analysis</h3>
            <p class="source-text">${item.processed_by || "Backend response"}</p>
            <p class="source-text">${item.text}</p>
            <div class="model-grid">
                ${modelResultTemplate(
                    "TF-IDF + Logistic Regression",
                    item.tfidf,
                    tfidfWords,
                    "tfidf-result"
                )}
                ${transformerCard}
            </div>
            <div class="highlight-section">
                <p>Highlighted Output</p>
                <div class="highlighted-box">${item.highlighted_text}</div>
            </div>
        </article>
    `;
}

analyzeButton.addEventListener("click", async () => {
    const text = inputText.value.trim();

    if (!text) {
        resultsGrid.innerHTML = '<div class="highlighted-box">Please enter text to analyze.</div>';
        return;
    }

    analyzeButton.disabled = true;
    analyzeButton.textContent = "Analyzing...";
    resultsGrid.innerHTML = '<div class="highlighted-box">Analyzing text...</div>';

    const payload = { inputs: [text] };
    logApiCall("Sending request to backend", { url: API_URL, payload });

    try {
        const response = await fetch(API_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify(payload),
        });
       // alert(JSON.stringify(response))
        logApiCall("Received HTTP response from backend", {
            url: API_URL,
            status: response.status,
            ok: response.ok,
        });

        const contentType = response.headers.get("content-type") || "";
        if (!contentType.includes("application/json")) {
            throw new Error("Backend did not return JSON. Start Flask on port 5000.");
        }

        const result = await response.json();
        logApiCall("Backend JSON payload", result);

        if (!response.ok) {
            throw new Error(result.error || "Request failed");
        }

        updateConfidenceChart(result.results[0]);
        renderResults(result.results);
    } catch (error) {
        const isOfflineError = error instanceof TypeError && /failed to fetch|network|fetch/i.test(error.message);
        const errorMessage = isOfflineError
            ? "Unable to connect to the backend. Make sure the Flask server is running on http://127.0.0.1:5000."
            : error.message;

        logApiCall("API call failed", { message: errorMessage, original: error.message });
        resultsGrid.innerHTML = `<div class="highlighted-box error-text">${errorMessage}</div>`;
    } finally {
        analyzeButton.disabled = false;
        analyzeButton.textContent = "Analyze Text";
    }
});
