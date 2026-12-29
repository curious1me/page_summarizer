
const BACKEND_URL = "http://127.0.0.1:8000";

// ------------------------------------
// COMMON FUNCTION: GET ACTIVE TAB
// ------------------------------------

async function getActiveTab() {
    const tabs = await chrome.tabs.query({
        active: true,
        currentWindow: true
    });

    return tabs[0];
}


// ------------------------------------
// TEXT ANALYZER
// ------------------------------------

document.getElementById("analyzeBtn").addEventListener(
    "click",
    async () => {

        const resultDiv = document.getElementById("result");

        try {
            const tab = await getActiveTab();

            const execution = await chrome.scripting.executeScript({
                target: { tabId: tab.id },
                func: () => document.body.innerText
            });

            const pageText = execution[0].result;

            const words = pageText.trim().split(/\s+/).filter(Boolean);
            const wordCount = words.length;

            const readingTime = Math.ceil(wordCount / 200);

            resultDiv.textContent =
                `Word Count: ${wordCount}\n` +
                `Estimated Reading Time: ${readingTime} minutes`;

        } catch (error) {
            resultDiv.textContent =
                "Could not analyze this page: " + error.message;
        }
    }
);


// ------------------------------------
// AI PAGE SUMMARIZER
// ------------------------------------

const summarizeBtn = document.getElementById("summarizeBtn");
const summaryStatus = document.getElementById("summaryStatus");
const streamPreview = document.getElementById("streamPreview");
const summaryResult = document.getElementById("summaryResult");


summarizeBtn.addEventListener("click", summarizePage);


async function summarizePage() {

    summarizeBtn.disabled = true;
    summarizeBtn.textContent = "Summarizing...";

    summaryStatus.textContent = "Extracting webpage text...";
    streamPreview.hidden = true;
    streamPreview.textContent = "";
    summaryResult.textContent = "";

    try {

        // 1. Extract webpage text

        const tab = await getActiveTab();

        const execution = await chrome.scripting.executeScript({
            target: { tabId: tab.id },
            func: () => document.body.innerText
        });

        const pageText = execution[0].result.trim();

        if (!pageText || pageText.length < 100) {
            throw new Error(
                "Not enough webpage text to summarize."
            );
        }

        // Avoid sending excessively large pages for now.
        const articleText = pageText.slice(0, 20000);

        summaryStatus.textContent =
            "Connecting to Gemini...";

        // 2. Send request to FastAPI

        const response = await fetch(
            `${BACKEND_URL}/summarize-stream`,
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
                    article_text: articleText
                })
            }
        );

        if (!response.ok) {
            throw new Error(
                `Backend returned HTTP ${response.status}`
            );
        }

        if (!response.body) {
            throw new Error(
                "Streaming response is not supported."
            );
        }

        // 3. Read streaming response

        const reader = response.body.getReader();

        const decoder = new TextDecoder();

        let buffer = "";
        let rawOutput = "";
        let completed = false;

        streamPreview.hidden = false;

        summaryStatus.textContent =
            "Gemini is generating your summary...";

        // 4. Process each SSE event

        function processEvent(eventBlock) {

            let eventName = "message";
            const dataLines = [];

            for (const line of eventBlock.split(/\r?\n/)) {

                if (line.startsWith("event:")) {
                    eventName = line.slice(6).trim();
                }

                if (line.startsWith("data:")) {
                    dataLines.push(line.slice(5).trimStart());
                }
            }

            if (dataLines.length === 0) {
                return;
            }

            const eventData = JSON.parse(dataLines.join("\n"));

            // Generation started

            if (eventName === "start") {

                summaryStatus.textContent =
                    `Generation attempt ${eventData.attempt} started.`;
            }

            // Incoming text fragments

            else if (eventName === "token") {

                rawOutput += eventData.text;

                streamPreview.textContent = rawOutput;

                // Automatically scroll to the latest fragment
                streamPreview.scrollTop =
                    streamPreview.scrollHeight;

            }

            // First attempt failed, retry started

            else if (eventName === "retry") {

                rawOutput = "";

                streamPreview.textContent = "";

                summaryStatus.textContent =
                    eventData.message;
            }

            // Final validated response

            else if (eventName === "complete") {

                completed = true;

                summaryStatus.textContent =
                    "Summary generated successfully!";

                renderSummary(eventData.summary);

                streamPreview.hidden = true;
            }

            // Backend error

            else if (eventName === "error") {

                throw new Error(eventData.message);
            }
        }

        // 5. Continue reading until stream finishes

        while (true) {

            const { value, done } = await reader.read();

            if (done) {
                break;
            }

            buffer += decoder.decode(value, {
                stream: true
            });

            // SSE events are separated by blank lines.
            const events = buffer.split(/\r?\n\r?\n/);

            // Keep incomplete event in buffer
            buffer = events.pop();

            for (const eventBlock of events) {

                if (eventBlock.trim()) {
                    processEvent(eventBlock);
                }
            }
        }

        // Process any remaining buffered event
        buffer += decoder.decode();

        if (buffer.trim()) {
            processEvent(buffer);
        }

        if (!completed) {
            throw new Error(
                "Stream ended without a validated summary."
            );
        }

    } catch (error) {

        console.error("Summarizer error:", error);

        summaryStatus.textContent = "Summarization failed.";

        summaryResult.textContent = error.message;

        streamPreview.hidden = true;

    } finally {

        summarizeBtn.disabled = false;
        summarizeBtn.textContent = "Summarize This Page";
    }
}


// ------------------------------------
// RENDER FINAL STRUCTURED SUMMARY
// ------------------------------------

function renderSummary(summary) {

    summaryResult.replaceChildren();

    // Title

    const title = document.createElement("h3");
    title.textContent = summary.title;

    summaryResult.appendChild(title);

    // Summary

    addSection(
        summaryResult,
        "Overview",
        summary.summary
    );

    // Key points

    addListSection(
        summaryResult,
        "Key Points",
        summary.key_points
    );

    // Main arguments

    addListSection(
        summaryResult,
        "Main Arguments",
        summary.main_arguments
    );

    // Conclusion

    addSection(
        summaryResult,
        "Conclusion",
        summary.conclusion
    );

    // Reading time

    const meta = document.createElement("div");

    meta.className = "summary-meta";

    meta.textContent =
        `Estimated reading time: ${summary.reading_time_minutes} min`;

    summaryResult.appendChild(meta);
}


function addSection(parent, heading, content) {

    const title = document.createElement("div");

    title.className = "summary-heading";
    title.textContent = heading;

    const paragraph = document.createElement("p");

    paragraph.textContent = content;

    parent.appendChild(title);
    parent.appendChild(paragraph);
}


function addListSection(parent, heading, items) {

    const title = document.createElement("div");

    title.className = "summary-heading";
    title.textContent = heading;

    const list = document.createElement("ul");

    list.className = "summary-list";

    for (const item of items) {

        const li = document.createElement("li");

        li.textContent = item;

        list.appendChild(li);
    }

    parent.appendChild(title);
    parent.appendChild(list);
}


// ------------------------------------
// THEME MANAGER
// ------------------------------------

async function applyTheme(selectedTheme) {

    const tab = await getActiveTab();

    await chrome.scripting.executeScript({
        target: { tabId: tab.id },

        func: (theme) => {

            const existingStyle =
                document.getElementById("my-extension-theme");

            if (existingStyle) {
                existingStyle.remove();
            }

            if (theme === "normal") {
                return;
            }

            const style = document.createElement("style");

            style.id = "my-extension-theme";

            style.dataset.theme = theme;

            if (theme === "reading") {

                style.textContent = `
                    body {
                        background: #f4ecd8 !important;
                        color: #333 !important;
                        font-family: Georgia, serif !important;
                        line-height: 1.8 !important;
                    }

                    p, article, main {
                        line-height: 1.8 !important;
                    }
                `;

            } else if (theme === "dark") {

                style.textContent = `
                    html, body {
                        background: #181818 !important;
                        color: #e5e5e5 !important;
                    }

                    p, div, article, main, section {
                        color: #e5e5e5 !important;
                    }

                    a {
                        color: #8ab4f8 !important;
                    }
                `;
            }

            document.head.appendChild(style);
        },

        args: [selectedTheme]
    });

    updateThemeButtons(selectedTheme);
}


function updateThemeButtons(theme) {

    document.getElementById("normalBtn")
        .classList.toggle("active", theme === "normal");

    document.getElementById("readingBtn")
        .classList.toggle("active", theme === "reading");

    document.getElementById("darkBtn")
        .classList.toggle("active", theme === "dark");
}


document.getElementById("normalBtn").addEventListener(
    "click",
    () => applyTheme("normal")
);

document.getElementById("readingBtn").addEventListener(
    "click",
    () => applyTheme("reading")
);

document.getElementById("darkBtn").addEventListener(
    "click",
    () => applyTheme("dark")
);


async function loadCurrentTheme() {

    try {

        const tab = await getActiveTab();

        const execution = await chrome.scripting.executeScript({

            target: { tabId: tab.id },

            func: () => {

                const style =
                    document.getElementById("my-extension-theme");

                return style
                    ? style.dataset.theme
                    : "normal";
            }
        });

        updateThemeButtons(execution[0].result);

    } catch (error) {

        updateThemeButtons("normal");
    }
}


loadCurrentTheme();
