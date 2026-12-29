/*
 * TinyLLM Chatbot - safe markdown rendering
 *
 * LLM output is untrusted: it can echo text from web pages, RAG documents,
 * news feeds or search results (prompt injection). marked.js passes raw HTML
 * and javascript: links straight through, so rendering its output with
 * innerHTML would execute attacker-controlled script in the chat page.
 *
 * This module renders markdown and sanitizes the resulting HTML with
 * DOMPurify. It must be loaded after marked.js and purify.min.js.
 */
(function (root) {
    function escapeHtml(unsafe) {
        return String(unsafe)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }

    // Allow http(s), mailto, and scheme-less (relative / anchor) URLs only.
    function isSafeUrl(url) {
        // Browsers ignore ASCII whitespace and control chars inside a scheme
        // (e.g. "java\tscript:"), so strip them before checking.
        const normalized = String(url || "").replace(/[\u0000- \u007f]/g, "").toLowerCase();
        const scheme = normalized.match(/^([a-z][a-z0-9+.\-]*):/);
        if (!scheme) {
            return true;
        }
        return ["http", "https", "mailto"].indexOf(scheme[1]) !== -1;
    }

    function safeUrl(url) {
        return isSafeUrl(url) ? url : "#";
    }

    function renderMarkdownSafe(text) {
        // Without a working sanitizer, throw so the caller falls back to plain text
        if (!root.DOMPurify || !root.DOMPurify.isSupported) {
            throw new Error("DOMPurify is not available");
        }
        const html = root.marked.parse(String(text || ""), {
            breaks: true,
            gfm: true,
            pedantic: false
        });
        return root.DOMPurify.sanitize(html);
    }

    root.escapeHtml = escapeHtml;
    root.safeUrl = safeUrl;
    root.renderMarkdownSafe = renderMarkdownSafe;
})(typeof window !== "undefined" ? window : this);
