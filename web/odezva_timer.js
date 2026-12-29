import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const CSS = `
#odz-timer{position:fixed;left:50%;top:96px;transform:translateX(-50%);z-index:1000;padding:10px 20px;border:1px solid #555;border-radius:12px;background:#000;color:#fff;font:600 17px system-ui,sans-serif;font-variant-numeric:tabular-nums;white-space:nowrap;pointer-events:none;box-shadow:0 4px 24px rgba(0,0,0,.5)}
`;

let box;
let startedAt = null;
let ticker;

const time = () => {
    const s = Math.round((performance.now() - startedAt) / 1000);
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};

function start() {
    clearInterval(ticker);
    startedAt = performance.now();
    const tick = () => (box.textContent = `Generuju: ${time()}`);
    tick();
    ticker = setInterval(tick, 250);
}

function stop(label) {
    if (startedAt === null) return;
    clearInterval(ticker);
    box.textContent = `${label} ${time()}`;
    startedAt = null;
}

function setup() {
    const style = document.createElement("style");
    style.textContent = CSS;
    box = document.createElement("div");
    box.id = "odz-timer";
    box.textContent = "Čas: 0:00";
    document.head.append(style);
    document.body.append(box);

    api.addEventListener("execution_start", start);
    api.addEventListener("execution_success", () => stop("Hotovo za"));
    api.addEventListener("execution_error", () => stop("Chyba po"));
    api.addEventListener("execution_interrupted", () => stop("Zastaveno po"));
}

app.registerExtension({ name: "OdezvaStudio.Timer", setup });
