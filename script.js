
const CONFIG = {
    API_BASE_URL: "https://fake-news-detector-qj3u.onrender.com",

    ENDPOINTS: {
        health: "/health",
        analyze: "/analyze",
        progress: null         
    },

    FILE_FIELD_NAME: "file",
    INPUT_TYPE_FIELD_NAME: "input_type",

    SEARCH_WEB: true,

    MIN_TEXT_LENGTH: 30,            
    REQUEST_TIMEOUT_MS: 90000,      
    MAX_FILE_SIZE_MB: 10,           

    ALLOWED_FILE_TYPES: {
        document: [".pdf"],     
        image: [".jpg", ".jpeg", ".png", ".webp"]
    },

    TRUTH_SCORE_SCALE: 100
};


/*  DOM SELECTION */

const $ = (id) => document.getElementById(id);

const themeToggle = $("themeToggle");
const downloadBtn = $("downloadBtn");
const shareBtn = $("shareBtn");

const inputType = $("inputType");
const newsInput = $("newsInput");
const fileInput = $("fileInput");
const fileName = $("fileName");
const verifyBtn = $("verifyBtn");

const loadingSection = $("loadingSection");
const resultsSection = $("resultsSection");
const progressBar = $("progressBar");
const progressText = $("progressText");

const trustedStatus = $("trustedStatus");
const trustedResults = $("trustedResults");
const otherStatus = $("otherStatus");
const otherResults = $("otherResults");

const verdictLabel = $("verdictLabel");
const verdictExplanation = $("verdictExplanation");
const percentageText = $("percentageText");
const percentageFill = $("percentageFill");

const finalSourcesList = $("finalSourcesList");


/*  STATE + HELPERS*/

let isProcessing = false;
let lastReport = null;      
let messageBox = null;      

function isHttpUrl(value) {
    try {
        const u = new URL(value);
        return u.protocol === "http:" || u.protocol === "https:";
    } catch {
        return false;
    }
}

function fileExtension(name) {
    const i = name.lastIndexOf(".");
    return i === -1 ? "" : name.slice(i).toLowerCase();
}

function makeEl(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined && text !== null) el.textContent = text;
    return el;
}

function showMessage(text, type = "error") {
    if (!messageBox) {
        messageBox = makeEl("p", "form-message");
        messageBox.id = "formMessage";
        messageBox.setAttribute("role", "alert");
        verifyBtn.insertAdjacentElement("afterend", messageBox);
    }
    messageBox.textContent = text;
    messageBox.dataset.type = type;
    messageBox.hidden = false;
}

function clearMessage() {
    if (messageBox) {
        messageBox.textContent = "";
        messageBox.hidden = true;
    }
}


/*DARK MODE*/

themeToggle.addEventListener("click", function () {
    document.body.classList.toggle("dark-theme");
    const isDarkMode = document.body.classList.contains("dark-theme");
    themeToggle.classList.toggle("active", isDarkMode);
    themeToggle.setAttribute("aria-pressed", isDarkMode);
});


/* BACKEND COMMUNICATION */

function apiUrl(path) {
    return CONFIG.API_BASE_URL.replace(/\/+$/, "") + path;
}


function readableApiError(status, body) {
    if (body && Array.isArray(body.detail) && body.detail.length) {
        return body.detail.map((d) => d.msg).join(" ");
    }
    if (body && typeof body.detail === "string") return body.detail;
    return `The server returned an error (${status}).`;
}

async function postToBackend(path, payload) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), CONFIG.REQUEST_TIMEOUT_MS);

    const isForm = payload instanceof FormData;
    const options = {
        method: "POST",
        signal: controller.signal,
        body: isForm ? payload : JSON.stringify(payload)
    };
    if (!isForm) options.headers = { "Content-Type": "application/json" };

    let response;
    try {
        response = await fetch(apiUrl(path), options);
    } catch (err) {
        if (err.name === "AbortError") {
            throw new Error("The server took too long to respond. It may be waking up, so please try again in a minute.");
        }
        throw new Error("Could not reach the server. Check your internet connection and try again.");
    } finally {
        clearTimeout(timer);
    }

    let body = null;
    try { body = await response.json(); } catch { /* non-JSON body */ }

    if (!response.ok) throw new Error(readableApiError(response.status, body));
    if (!body || typeof body !== "object") throw new Error("The server sent an unreadable response.");
    return body;
}


function wakeBackend() {
    if (!CONFIG.ENDPOINTS.health) return;
    fetch(apiUrl(CONFIG.ENDPOINTS.health)).catch(() => { /* silent */ });
}


function subscribeToProgress(onProgress) {
    if (CONFIG.ENDPOINTS.progress) {
    
        return () => {};
    }
    return startSimulatedProgress(onProgress);
}

function startSimulatedProgress(onProgress) {
    const CEILING = 90;       
    const EASE = 0.04;        
    const TICK_MS = 300;
    let value = 0;
    onProgress(value);
    const timer = setInterval(() => {
        value += (CEILING - value) * EASE;
        onProgress(value);
    }, TICK_MS);
    return () => clearInterval(timer);
}

function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}


/*RESPONSE ADAPTER*/

function hostOf(url) {
    try { return new URL(url).hostname.replace(/^www\./, ""); } catch { return ""; }
}

function adaptSource(s) {
    const score = Number(s.trust_score);
    return {
        source: s.domain || hostOf(s.url) || "Unknown source",
        headline: s.title || "",
        summary: s.snippet || "",
        url: s.url || "",
        date: null,                                   
        relation: null,                               
        trustLevel: s.trust_level || null,
        trustScore: Number.isFinite(score) ? score : null,
        trustReason: s.trust_reason || null
    };
}

function adaptList(list) {
    return Array.isArray(list) ? list.map(adaptSource) : [];
}

function adaptResponse(raw) {
    const score = Number(raw.truth_score);
    const confidence = Number(raw.confidence);

    return {
        verdict: raw.verdict ?? null,
        label: raw.label ?? null,
        meter: raw.meter ?? null,
        truthScorePct: Number.isFinite(score) ? clampPct(score * CONFIG.TRUTH_SCORE_SCALE) : null,
        confidencePct: Number.isFinite(confidence) ? clampPct(confidence * CONFIG.TRUTH_SCORE_SCALE) : null,
        probabilities: raw.probabilities ?? null,

        language: raw.detected_language ?? null,
        translated: raw.translated === true,
        searchedWeb: raw.searched_web === true,
        trustSummary: raw.trust_summary ?? null,      

        explanation: null,                            
        trusted: adaptList(raw.most_trusted_sources), 
        other: adaptList(raw.least_trusted_sources),  
        all: adaptList(raw.sources)
    };
}

function clampPct(n) {
    return Math.max(0, Math.min(100, n));
}


function buildExplanation(r) {
    if (r.explanation) return r.explanation;
    const parts = [];
    if (r.label) parts.push(`Model label: ${r.label}.`);
    if (r.confidencePct !== null) parts.push(`Model confidence: ${Math.round(r.confidencePct)}%.`);
    // if (r.language) parts.push(`Detected language: ${r.language}${r.translated ? " (translated to English for analysis)" : ""}.`);
    if (r.language) {
    const langName = new Intl.DisplayNames(['en'], { type: 'language' }).of(r.language);
    parts.push(`Detected language: ${langName}${r.translated ? " (translated to English for analysis)" : ""}.`);
}

    return parts.length ? parts.join(" ") : "No explanation was returned by the backend.";
}


/* RENDERING  */

function setProgress(percent) {
    const p = clampPct(percent);
    progressBar.style.width = p + "%";
    progressText.textContent = Math.round(p) + "%";
}

function resetProgress() {
    progressBar.style.width = "0%";
    progressText.textContent = "0%";
}

function resetResults() {
    trustedResults.replaceChildren();
    otherResults.replaceChildren();
    finalSourcesList.replaceChildren();

    trustedStatus.textContent = "Awaiting results";
    otherStatus.textContent = "Awaiting results";

    verdictLabel.textContent = "Awaiting Analysis";
    verdictLabel.removeAttribute("data-meter");
    verdictExplanation.textContent = "Your verification result will appear here.";
    percentageText.textContent = "--";
    percentageFill.style.width = "0%";
}

function createSourceCard(item) {
    const card = makeEl("div", "source-card");
    card.appendChild(makeEl("p", "source-name", item.source || "Unknown source"));
    card.appendChild(makeEl("h4", "", item.headline || "Untitled article"));
    if (item.summary) card.appendChild(makeEl("p", "", item.summary));
    if (item.relation) card.appendChild(makeEl("p", "source-relation", "Relation to claim: " + item.relation));
    if (item.trustLevel) {
        const score = item.trustScore !== null ? ` (${item.trustScore}/100)` : "";
        card.appendChild(makeEl("p", "source-trust", "Source trust: " + item.trustLevel + score));
    }
    if (item.trustReason) card.appendChild(makeEl("p", "source-trust-reason", item.trustReason));
    if (item.date) card.appendChild(makeEl("p", "source-date", item.date));

    if (item.url && isHttpUrl(item.url)) {
        const link = makeEl("a", "", "Read original article →");
        link.href = item.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        card.appendChild(link);
    }
    return card;
}

function renderSourceGroup(container, statusEl, items, emptyMessage) {
    container.replaceChildren();
    if (!items.length) {
        statusEl.textContent = "No relevant results found";
        container.appendChild(makeEl("p", "no-results", emptyMessage));
        return;
    }
    items.forEach((item) => container.appendChild(createSourceCard(item)));
    statusEl.textContent = items.length === 1 ? "1 result found" : items.length + " results found";
}

function renderVerdict(r) {
    verdictLabel.textContent = r.verdict || r.label || "Unavailable";
    if (r.meter) verdictLabel.dataset.meter = r.meter;     
    verdictExplanation.textContent = buildExplanation(r);

    if (r.truthScorePct === null) {
        percentageText.textContent = "--";
        percentageFill.style.width = "0%";
    } else {
        percentageText.textContent = Math.round(r.truthScorePct) + "% truth score";
        percentageFill.style.width = r.truthScorePct + "%";
    }
}

function renderReferences(r) {
    finalSourcesList.replaceChildren();
    const seen = new Set();
    const refs = [
        ...r.trusted.map((s) => ({ ...s, category: "Trusted" })),
        ...r.other.map((s) => ({ ...s, category: "Additional" })),
        ...r.all.map((s) => ({ ...s, category: "Additional" }))   
    ].filter((s) => {
        if (!s.url || !isHttpUrl(s.url) || seen.has(s.url)) return false;
        seen.add(s.url);
        return true;
    });

    if (!refs.length) {
        finalSourcesList.appendChild(makeEl("p", "no-results", "No source references were returned for this verification."));
        return;
    }

    const list = makeEl("ul", "reference-list");
    refs.forEach((s) => {
        const li = makeEl("li");
        const link = makeEl("a", "", s.headline || s.url);
        link.href = s.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        li.appendChild(link);

        const meta = [s.source, s.date, s.category].filter(Boolean).join(" · ");
        if (meta) li.appendChild(makeEl("span", "reference-meta", " — " + meta));
        list.appendChild(li);
    });
    finalSourcesList.appendChild(list);
}

function renderResults(r) {
    renderSourceGroup(trustedResults, trustedStatus, r.trusted,
        "No articles from the trusted-source list matched this claim.");
    renderSourceGroup(otherResults, otherStatus, r.other,
        r.searchedWeb
            ? "No additional online sources matched this claim."
            : "Web search was not run for this verification.");
    if (!r.other.length && !r.searchedWeb) otherStatus.textContent = "Web search not run";
    renderVerdict(r);
    renderReferences(r);
}


/* VERIFY FLOW  */

function buildRequest() {
    const type = inputType.value;                  // "text" | "document" | "image"
    const text = newsInput.value.trim();
    const file = fileInput.files[0];

    if (type === "text") {
        if (!text) {
            return { error: file
                ? "You attached a file but 'Text / Claim' is selected. Change the input type or paste some text."
                : "Please paste a headline, article or claim to verify." };
        }
        const form = newAnalyzeForm();
        if (isHttpUrl(text)) {
            form.append(CONFIG.INPUT_TYPE_FIELD_NAME, "url");
            form.append("url", text);
            return { path: CONFIG.ENDPOINTS.analyze, payload: form, summary: text };
        }
        if (text.length < CONFIG.MIN_TEXT_LENGTH) {
            return { error: `Please enter at least ${CONFIG.MIN_TEXT_LENGTH} characters so there is enough to verify (currently ${text.length}).` };
        }
        form.append(CONFIG.INPUT_TYPE_FIELD_NAME, "text");
        form.append("text", text);
        return { path: CONFIG.ENDPOINTS.analyze, payload: form, summary: text };
    }

    // document / image
    if (!file) return { error: `Please attach a ${type} to verify.` };

    const allowed = CONFIG.ALLOWED_FILE_TYPES[type];
    if (!allowed.includes(fileExtension(file.name))) {
        return { error: `Unsupported ${type} type. Allowed: ${allowed.join(", ")}.` };
    }
    if (file.size > CONFIG.MAX_FILE_SIZE_MB * 1024 * 1024) {
        return { error: `File is too large. Maximum size is ${CONFIG.MAX_FILE_SIZE_MB} MB.` };
    }

    const form = newAnalyzeForm();
    form.append(CONFIG.INPUT_TYPE_FIELD_NAME, type === "document" ? "pdf" : "image");
    form.append(CONFIG.FILE_FIELD_NAME, file);
    return { path: CONFIG.ENDPOINTS.analyze, payload: form, summary: "File: " + file.name };
}

function newAnalyzeForm() {
    const form = new FormData();
    form.append("search_web", String(CONFIG.SEARCH_WEB));
    return form;
}

async function handleVerify() {
    if (isProcessing) return;                       
    clearMessage();

    const request = buildRequest();
    if (request.error) {
        showMessage(request.error);
        return;
    }

  
    isProcessing = true;
    verifyBtn.disabled = true;
    lastReport = null;
    resultsSection.hidden = true;
    resetResults();
    resetProgress();
    trustedStatus.textContent = "Searching";
    otherStatus.textContent = "Searching";
    loadingSection.hidden = false;
    loadingSection.scrollIntoView({ behavior: "smooth", block: "center" });

    const stopProgress = subscribeToProgress(setProgress);

    try {
        const raw = await postToBackend(request.path, request.payload);
        const result = adaptResponse(raw);

        stopProgress();
        setProgress(100);                           
        renderResults(result);
        lastReport = { submitted: request.summary, result, createdAt: new Date() };
        await sleep(700);                           

        loadingSection.hidden = true;
        resultsSection.hidden = false;
        resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
        stopProgress();
        loadingSection.hidden = true;
        resultsSection.hidden = true;
        resetResults();
        showMessage(err.message || "Something went wrong. Please try again.");
    } finally {
        isProcessing = false;
        verifyBtn.disabled = false;
    }
}


/*DOWNLOAD + SHARE  */

function buildReportText(report) {
    const r = report.result;
    const lines = [
        "TRUTHLENS VERIFICATION REPORT",
        "Generated: " + report.createdAt.toLocaleString(),
        "",
        "SUBMITTED",
        report.submitted,
        "",
        "VERDICT: " + (r.verdict || r.label || "Unavailable"),
        "Truth score: " + (r.truthScorePct === null ? "n/a" : Math.round(r.truthScorePct) + "%"),
        "Model confidence: " + (r.confidencePct === null ? "n/a" : Math.round(r.confidencePct) + "%"),
        buildExplanation(r)
    ];

    const addGroup = (title, items) => {
        lines.push("", title);
        if (!items.length) { lines.push("None returned."); return; }
        items.forEach((s, i) => {
            lines.push(`${i + 1}. ${s.source || "Unknown source"} - ${s.headline || "Untitled"}`);
            if (s.url) lines.push("   " + s.url);
        });
    };
    addGroup("TRUSTED SOURCES", r.trusted);
    addGroup("OTHER ONLINE SOURCES", r.other);

    return lines.join("\n");
}

function handleDownload() {
    if (!lastReport) {
        showMessage("Run a verification first, then you can download the report.", "info");
        return;
    }
    const blob = new Blob([buildReportText(lastReport)], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "truthlens-report.txt";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
}

async function handleShare() {
    if (!lastReport) {
        showMessage("Run a verification first, then you can share the result.", "info");
        return;
    }
    const r = lastReport.result;
    const score = r.truthScorePct === null ? "" : ` (truth score ${Math.round(r.truthScorePct)}%)`;
    const text = `TruthLens verdict: ${r.verdict || r.label || "Unavailable"}${score}`;


    if (navigator.share) {
        try {
            await navigator.share({ title: "TruthLens result", text });
        } catch { /* user cancelled */ }
        return;
    }
    try {
        await navigator.clipboard.writeText(text);
        showMessage("Result summary copied to clipboard.", "info");
    } catch {
        showMessage("Sharing isn't supported in this browser.", "error");
    }
}


/* INIT */

fileInput.addEventListener("change", () => {
    fileName.textContent = fileInput.files[0] ? fileInput.files[0].name : "No file selected";
    clearMessage();
});
inputType.addEventListener("change", clearMessage);

verifyBtn.addEventListener("click", handleVerify);
downloadBtn.addEventListener("click", handleDownload);
shareBtn.addEventListener("click", handleShare);

newsInput.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") handleVerify();
});


loadingSection.hidden = true;
resultsSection.hidden = true;
resetResults();
wakeBackend();