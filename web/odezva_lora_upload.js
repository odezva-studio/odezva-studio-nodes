import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const CHUNK = 16 * 1024 * 1024;
const REALISM = "smrl_social_media_krea2_e6.safetensors";
const REALISM_URL = "https://civitai.com/models/3076933";
const HELPERS = [REALISM, "fedor_bypass.safetensors", "snofs_krea_v1_3D.safetensors"];

const CSS = `
#odz-open{position:fixed;left:50%;bottom:88px;transform:translateX(-50%);z-index:1000;padding:14px 24px;border:0;border-radius:12px;background:#fff;color:#000;font:600 17px system-ui,sans-serif;cursor:pointer;box-shadow:0 4px 24px rgba(0,0,0,.5)}
#odz-dlg{width:min(520px,92vw);box-sizing:border-box;padding:28px;border:1px solid #333;border-radius:16px;background:#000;color:#fff;font:16px/1.5 system-ui,sans-serif}
#odz-dlg::backdrop{background:rgba(0,0,0,.7)}
#odz-dlg h2{margin:0 0 16px;font-size:24px;font-weight:600}
#odz-dlg a{color:#fff}
#odz-drop{display:block;padding:44px 16px;border:2px dashed #777;border-radius:12px;text-align:center;font-size:18px;cursor:pointer}
#odz-drop.over,#odz-drop:focus-within{border-color:#fff;background:#1a1a1a}
#odz-drop input{position:absolute;opacity:0;width:1px;height:1px}
#odz-bar{height:10px;margin:18px 0 8px;border-radius:5px;background:#333;overflow:hidden}
#odz-bar div{height:100%;width:0;background:#fff}
#odz-msg,#odz-hint{margin:12px 0 0;overflow-wrap:anywhere}
#odz-hint{color:#bbb}
#odz-close{margin-top:20px;padding:11px 22px;border:1px solid #777;border-radius:10px;background:transparent;color:#fff;font:inherit;cursor:pointer}
#odz-dlg [hidden]{display:none}
`;

let busy = false;
let el;

async function sendChunk(file, id, offset) {
    const q = new URLSearchParams({ name: file.name, id, offset, total: file.size });
    for (let attempt = 1; ; attempt++) {
        let problem;
        try {
            const res = await api.fetchApi(`/odezva/lora?${q}`, {
                method: "POST",
                headers: { "Content-Type": "application/octet-stream" },
                body: file.slice(offset, offset + CHUNK),
            });
            const out = await res.json().catch(() => null);
            if (res.ok && out) return out;
            problem = out?.error;
            if (res.status === 400) attempt = 4;
        } catch {
            problem = null;
        }
        if (attempt >= 4) throw new Error(problem || "Vypadlo spojení. Zkus to znovu.");
        await new Promise((r) => setTimeout(r, attempt * 2000));
    }
}

async function uploadFile(file) {
    if (!file.name.toLowerCase().endsWith(".safetensors")) {
        throw new Error(`„${file.name}“ není LoRA. Soubor musí končit na .safetensors.`);
    }
    const id = [...crypto.getRandomValues(new Uint8Array(16))].map((b) => b.toString(16).padStart(2, "0")).join("");
    let out;
    for (let offset = 0; offset < file.size; offset += CHUNK) {
        const pct = Math.floor((offset / file.size) * 100);
        el.fill.style.width = `${pct}%`;
        el.msg.textContent = `Nahrávám ${file.name}: ${pct} %. Nezavírej tohle okno.`;
        out = await sendChunk(file, id, offset);
    }
    if (!out?.done) throw new Error("Soubor je prázdný.");
    el.fill.style.width = "100%";
    return out.name;
}

/** Pick the character LoRA in box 3 of the Odezva workflow. */
function selectLora(name) {
    let picked = false;
    for (const node of app.graph?.nodes ?? []) {
        // ComfyUI replaces the subgraph type with a new id on load, so go by the box title.
        if (!node.isSubgraphNode?.() || !String(node.title).includes("Odezva")) continue;
        const widget = node.widgets?.find((w) => w.name === "lora_name");
        if (!widget) continue;
        widget.value = name;
        widget.callback?.(name);
        picked = widget.value === name || picked;
    }
    app.graph?.setDirtyCanvas(true, true);
    return picked;
}

async function showHint() {
    let list = [];
    try {
        list = await (await api.fetchApi("/models/loras")).json();
    } catch {
        return;
    }
    el.hint.hidden = list.some((n) => n.split(/[\\/]/).pop() === REALISM);
}

async function handleFiles(files) {
    if (busy || !files.length) return;
    busy = true;
    el.bar.hidden = false;
    el.close.disabled = true;
    const lines = [];
    try {
        for (const file of files) {
            const name = await uploadFile(file);
            await app.refreshComboInNodes();
            if (HELPERS.includes(name)) lines.push(`✓ ${name} je nahraná.`);
            else if (selectLora(name)) lines.push(`✓ ${name} je nahraná a vybraná v boxu 3.`);
            else lines.push(`✓ ${name} je nahraná. Teď ji vyber v boxu 3.`);
        }
    } catch (e) {
        lines.push(`✕ ${e.message}`);
        el.bar.hidden = true;
    }
    el.msg.textContent = lines.join(" ");
    busy = false;
    el.close.disabled = false;
    await showHint();
}

function build() {
    const style = document.createElement("style");
    style.textContent = CSS;
    document.head.append(style);

    const open = document.createElement("button");
    open.id = "odz-open";
    open.type = "button";
    open.textContent = "Nahrát LoRu";

    const dlg = document.createElement("dialog");
    dlg.id = "odz-dlg";
    dlg.setAttribute("aria-labelledby", "odz-title");
    dlg.innerHTML = `
        <h2 id="odz-title">Nahraj sem svoji LoRu</h2>
        <label id="odz-drop">Přetáhni sem soubor<br>nebo klikni a vyber ho<input type="file" accept=".safetensors" multiple></label>
        <div id="odz-bar" hidden><div></div></div>
        <p id="odz-msg" role="status"></p>
        <p id="odz-hint" hidden>Ještě ti chybí realism LoRA. <a href="${REALISM_URL}" target="_blank" rel="noopener">Stáhni ji tady</a> a nahraj ji sem taky.</p>
        <button id="odz-close" type="button">Zavřít</button>`;
    document.body.append(open, dlg);

    const $ = (s) => dlg.querySelector(s);
    el = { bar: $("#odz-bar"), fill: $("#odz-bar div"), msg: $("#odz-msg"), hint: $("#odz-hint"), close: $("#odz-close") };
    const drop = $("#odz-drop");
    const input = $("input");

    open.onclick = () => {
        el.msg.textContent = "";
        el.bar.hidden = true;
        dlg.showModal();
        showHint();
    };
    el.close.onclick = () => dlg.close();
    dlg.addEventListener("cancel", (e) => busy && e.preventDefault());
    input.onchange = () => {
        const files = [...input.files];
        input.value = "";
        handleFiles(files);
    };
    // Keep dropped files and key presses away from the ComfyUI canvas behind the dialog.
    for (const type of ["dragenter", "dragover", "dragleave", "drop"]) {
        dlg.addEventListener(type, (e) => {
            e.preventDefault();
            e.stopPropagation();
            drop.classList.toggle("over", type === "dragenter" || type === "dragover");
            if (type === "drop") handleFiles([...e.dataTransfer.files]);
        });
    }
    dlg.addEventListener("keydown", (e) => e.stopPropagation());
}

app.registerExtension({ name: "OdezvaStudio.LoraUpload", setup: build });
