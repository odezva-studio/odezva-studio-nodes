import { app } from "../../scripts/app.js";

const PRESETS = {
    "IG Reels / TikTok (9:16)": [1088, 1920],
    "IG Story (9:16)": [1088, 1920],
    "IG Post (4:5)": [1024, 1280],
    "IG Karusel / Portret (3:4)": [1088, 1440],
    "Selfie na vysku (9:16)": [1088, 1920],
    "Selfie na sirku (16:9)": [1920, 1088],
    "Ctverec (1:1)": [1024, 1024],
};

function syncDimensions(node) {
    const presetWidget = node.widgets?.find((w) => w.name === "pomer_stran");
    const widthWidget = node.widgets?.find((w) => w.name === "vlastni_sirka");
    const heightWidget = node.widgets?.find((w) => w.name === "vlastni_vyska");
    if (!presetWidget || !widthWidget || !heightWidget) return;

    const dims = PRESETS[presetWidget.value];
    if (dims) {
        widthWidget.value = dims[0];
        heightWidget.value = dims[1];
        widthWidget.disabled = true;
        heightWidget.disabled = true;
    } else {
        widthWidget.disabled = false;
        heightWidget.disabled = false;
    }
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "OdezvaStudio.ResolutionSync",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "OdezvaResolution") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const res = onNodeCreated?.apply(this, arguments);
            const presetWidget = this.widgets?.find((w) => w.name === "pomer_stran");
            if (presetWidget) {
                const origCallback = presetWidget.callback;
                presetWidget.callback = (value, ...rest) => {
                    const out = origCallback?.call(presetWidget, value, ...rest);
                    syncDimensions(this);
                    return out;
                };
            }
            syncDimensions(this);
            return res;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const res = onConfigure?.apply(this, arguments);
            syncDimensions(this);
            return res;
        };
    },
});
