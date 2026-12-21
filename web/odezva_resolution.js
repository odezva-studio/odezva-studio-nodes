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

const GPS_PRESETS = {
    "Nemecko (Berlin)": [52.5200, 13.4050],
    "Nemecko (Mnichov)": [48.1351, 11.5820],
    "Cesko (Praha)": [50.0755, 14.4378],
    "Slovensko (Bratislava)": [48.1486, 17.1077],
    "Rakousko (Viden)": [48.2082, 16.3738],
    "Svycarsko (Curych)": [47.3769, 8.5417],
    "Polsko (Varsava)": [52.2297, 21.0122],
    "USA (New York)": [40.7128, -74.0060],
    "USA (Los Angeles)": [34.0522, -118.2437],
    "USA (Miami)": [25.7617, -80.1918],
    "Velka Britanie (Londyn)": [51.5072, -0.1276],
    "Francie (Pariz)": [48.8566, 2.3522],
    "Spanelsko (Madrid)": [40.4168, -3.7038],
    "Spanelsko (Barcelona)": [41.3874, 2.1686],
    "Italie (Milan)": [45.4642, 9.1900],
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
        } else if (nodeData.name === "CleanEXIFSaver") {
            attachSync(nodeType, "gps_zeme", "gps_lat", "gps_lon", GPS_PRESETS, "Bez GPS");
        }
    },
});
