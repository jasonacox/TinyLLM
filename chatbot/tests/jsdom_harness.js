/*
 * jsdom harness for test_safe_markdown.py
 *
 * Loads the chatbot's static scripts (named on the command line) into a jsdom
 * window, then answers one JSON request per line on stdin:
 *     {"fn": "renderMarkdownSafe", "arg": "..."}  ->  {"result": "...", "unsafe": []}
 * "unsafe" lists what could run script once the result is assigned to
 * innerHTML, which is what index.html does with it. Attributes are read back
 * from the parsed DOM, so entity-encoded values are seen as the browser sees them.
 */
const fs = require("fs");
const path = require("path");
const readline = require("readline");
const { JSDOM } = require("jsdom");

const STATIC = path.join(__dirname, "..", "app", "static");
const dom = new JSDOM("<!DOCTYPE html><body></body>", { runScripts: "outside-only" });
const window = dom.window;

process.argv.slice(2).forEach(function (name) {
    window.eval(fs.readFileSync(path.join(STATIC, name), "utf8"));
});

function unsafe(html) {
    const found = [];
    const box = window.document.createElement("div");
    box.innerHTML = html;
    box.querySelectorAll("*").forEach(function (el) {
        if (["script", "iframe", "object", "embed"].indexOf(el.localName) !== -1) {
            found.push("<" + el.localName + ">");
        }
        Array.from(el.attributes).forEach(function (attr) {
            // Browsers ignore whitespace and control chars inside a scheme
            const value = attr.value.replace(/[\u0000- ]/g, "").toLowerCase();
            if (/^on/i.test(attr.name) || /^(javascript|vbscript):|^data:(?!image\/)/.test(value)) {
                found.push(el.localName + " " + attr.name + "=" + attr.value);
            }
        });
    });
    return found;
}

readline.createInterface({ input: process.stdin }).on("line", function (line) {
    let reply;
    try {
        const request = JSON.parse(line);
        const result = window[request.fn](request.arg);
        reply = { result: result, unsafe: unsafe(String(result)) };
    } catch (e) {
        reply = { error: String(e) };
    }
    process.stdout.write(JSON.stringify(reply) + "\n");
});
