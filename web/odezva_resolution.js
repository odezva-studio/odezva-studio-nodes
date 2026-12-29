import { app } from "../../scripts/app.js";

const RES_PRESETS = {
    "9:16 (Reelsko / Story)": [1088, 1920],
    "4:5 (Instagram post)": [1024, 1280],
    "3:4 (Portret)": [1088, 1440],
    "1:1 (Ctverec)": [1024, 1024],
    "5:4 (Na sirku)": [1280, 1024],
    "4:3 (Na sirku)": [1440, 1088],
    "16:9 (Selfie na siroko)": [1920, 1088],
};

function syncPair(node, selectorName, firstName, secondName, map, disableValue) {
    const sel = node.widgets?.find((w) => w.name === selectorName);
    const w1 = node.widgets?.find((w) => w.name === firstName);
    const w2 = node.widgets?.find((w) => w.name === secondName);
    if (!sel || !w1 || !w2) return;

    const vals = map[sel.value];
    if (vals) {
        w1.value = vals[0];
        w2.value = vals[1];
        w1.disabled = true;
        w2.disabled = true;
    } else if (disableValue && sel.value === disableValue) {
        w1.disabled = true;
        w2.disabled = true;
    } else {
        w1.disabled = false;
        w2.disabled = false;
    }
    node.setDirtyCanvas?.(true, true);
}

function attachSync(nodeType, selectorName, firstName, secondName, map, disableValue) {
    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
        const res = onNodeCreated?.apply(this, arguments);
        const sel = this.widgets?.find((w) => w.name === selectorName);
        if (sel) {
            const origCallback = sel.callback;
            sel.callback = (value, ...rest) => {
                const out = origCallback?.call(sel, value, ...rest);
                syncPair(this, selectorName, firstName, secondName, map, disableValue);
                return out;
            };
        }
        syncPair(this, selectorName, firstName, secondName, map, disableValue);
        return res;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
        const res = onConfigure?.apply(this, arguments);
        syncPair(this, selectorName, firstName, secondName, map, disableValue);
        return res;
    };
}

app.registerExtension({
    name: "OdezvaStudio.ResolutionSync",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name === "OdezvaResolution") {
            attachSync(nodeType, "pomer_stran", "vlastni_sirka", "vlastni_vyska", RES_PRESETS, null);
        }
    },
});
