import { app } from "../../scripts/app.js";

const QUALITIES = ["Low", "Medium", "High", "Max"];
const DEFAULT_QUALITY = "High";

// Same sizes as in __init__.py, in the order Low, Medium, High, Max.
const SIZES = {
    "9:16 (Reelsko / Story)": [[768, 1360], [912, 1616], [1088, 1920], [1152, 2048]],
    "4:5 (Instagram post)": [[896, 1120], [1088, 1360], [1296, 1616], [1600, 2000]],
    "3:4 (Portret)": [[864, 1152], [1056, 1408], [1248, 1664], [1536, 2048]],
    "1:1 (Ctverec)": [[1024, 1024], [1216, 1216], [1440, 1440], [2048, 2048]],
    "5:4 (Na sirku)": [[1120, 896], [1360, 1088], [1616, 1296], [2000, 1600]],
    "4:3 (Na sirku)": [[1152, 864], [1408, 1056], [1664, 1248], [2048, 1536]],
    "16:9 (Selfie na siroko)": [[1360, 768], [1616, 912], [1920, 1088], [2048, 1152]],
};

function sync(node) {
    const get = (name) => node.widgets?.find((w) => w.name === name);
    const ratio = get("pomer_stran");
    const quality = get("kvalita");
    const width = get("vlastni_sirka");
    const height = get("vlastni_vyska");
    if (!ratio || !quality || !width || !height) return;

    // Workflows saved before the quality switch existed carry no value for it.
    if (!QUALITIES.includes(quality.value)) quality.value = DEFAULT_QUALITY;

    const size = SIZES[ratio.value]?.[QUALITIES.indexOf(quality.value)];
    if (size) {
        width.value = size[0];
        height.value = size[1];
    }
    width.disabled = height.disabled = Boolean(size);
    quality.disabled = !size;
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "OdezvaStudio.ResolutionSync",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "OdezvaResolution") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const res = onNodeCreated?.apply(this, arguments);
            for (const name of ["pomer_stran", "kvalita"]) {
                const widget = this.widgets?.find((w) => w.name === name);
                if (!widget) continue;
                const origCallback = widget.callback;
                widget.callback = (value, ...rest) => {
                    const out = origCallback?.call(widget, value, ...rest);
                    sync(this);
                    return out;
                };
            }
            sync(this);
            return res;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const res = onConfigure?.apply(this, arguments);
            sync(this);
            return res;
        };
    },
});
