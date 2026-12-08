import { app } from "../../scripts/app.js";

const MODE_BUTTONS = [
    {
        label: "1. Fast Preview",
        sub: "Draft Roll (Skip Save)",
        activeBg: "#1d6fd6",
        border: "#66b2ff",
        nodeColor: "#1a5fb4",
        nodeBg: "#102845",
    },
    {
        label: "2. Instant Save",
        sub: "0s Skip & Save Draft",
        activeBg: "#1a9c5b",
        border: "#5ce09e",
        nodeColor: "#1b7a4a",
        nodeBg: "#0f3321",
    },
    {
        label: "3. Polish & Save",
        sub: "Run Enabled Zones Only",
        activeBg: "#d48806",
        border: "#ffd666",
        nodeColor: "#b57600",
        nodeBg: "#3b2800",
    },
    {
        label: "4. External Image",
        sub: "Polish LoadImage Input",
        activeBg: "#8842c8",
        border: "#d3adf7",
        nodeColor: "#6e32a8",
        nodeBg: "#28143d",
    },
];

const RESOLUTION_CARDS = [
    { title: "3:4 Portrait", dim: "896x1152", w: 896, h: 1152, match: "896 x 1152" },
    { title: "2:3 Full-Body", dim: "896x1344", w: 896, h: 1344, match: "896 x 1344" },
    { title: "9:16 Vertical", dim: "768x1344", w: 768, h: 1344, match: "768 x 1344" },
    { title: "1:1 Square", dim: "1024x1024", w: 1024, h: 1024, match: "1024 x 1024" },
    { title: "4:3 Classic", dim: "1152x896", w: 1152, h: 896, match: "1152 x 896" },
    { title: "3:2 Wide", dim: "1216x832", w: 1216, h: 832, match: "1216 x 832" },
    { title: "16:9 Cinema", dim: "1344x768", w: 1344, h: 768, match: "1344 x 768" },
    { title: "Custom", dim: "Manual Size", w: 0, h: 0, match: "Custom", isCustom: true },
];

const ASPECT_MAP = {
    "896x1152": "3:4",
    "832x1216": "9:16",
    "896x1344": "2:3",
    "960x1440": "2:3",
    "768x1344": "9:16",
    "1024x1344": "3:4",
    "1024x1024": "1:1",
    "1152x896": "4:3",
    "1216x832": "3:2",
    "1344x1024": "4:3",
    "1344x768": "16:9",
    "1536x640": "21:9",
    "1600x400": "4:1",
};

const AIO_BUTTONS = [
    { label: "T2I New", sub: "Empty Latent", activeBg: "#1d6fd6", border: "#66b2ff" },
    { label: "I2I Remix", sub: "From LoadImage", activeBg: "#1a9c5b", border: "#5ce09e" },
    { label: "Inpaint", sub: "Mask Edit", activeBg: "#8842c8", border: "#d3adf7" },
];

function drawRoundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
        ctx.roundRect(x, y, w, h, r);
    } else {
        ctx.moveTo(x + r, y);
        ctx.lineTo(x + w - r, y);
        ctx.quadraticCurveTo(x + w, y, x + w, y + r);
        ctx.lineTo(x + w, y + h - r);
        ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
        ctx.lineTo(x + r, y + h);
        ctx.quadraticCurveTo(x, y + h, x, y + h - r);
        ctx.lineTo(x, y + r);
        ctx.quadraticCurveTo(x, y, x + r, y);
    }
    ctx.closePath();
}

function getModeIndex(modeWidget) {
    if (!modeWidget) return 0;
    const values = modeWidget.options?.values || [];
    const idx = values.indexOf(modeWidget.value);
    if (idx >= 0) return idx;
    const str = String(modeWidget.value || "");
    const m = str.match(/^([1-4])\s*:/);
    return m ? Number(m[1]) - 1 : 0;
}

function syncNodeColors(node, modeWidget) {
    const idx = getModeIndex(modeWidget);
    const cfg = MODE_BUTTONS[idx] || MODE_BUTTONS[0];
    node.color = cfg.nodeColor;
    node.bgcolor = cfg.nodeBg;
}

function getLinkedOriginNode(node, inputName) {
    const g = node?.graph || app.graph;
    if (!g || !node?.inputs) return null;
    const inp = node.inputs.find((i) => i?.name === inputName);
    if (!inp || inp.link == null) return null;
    const link = g.links?.[inp.link];
    if (!link) return null;
    return g.getNodeById?.(link.origin_id) || null;
}

function unbypassNodeChain(node, inputName, followPixels = false) {
    const target = getLinkedOriginNode(node, inputName);
    if (!target) return;
    if (target.mode && target.mode !== 0) {
        target.mode = 0;
        target.setDirtyCanvas?.(true, true);
    }
    if (followPixels) {
        const srcImg = getLinkedOriginNode(target, "pixels");
        if (srcImg && srcImg.mode && srcImg.mode !== 0) {
            srcImg.mode = 0;
            srcImg.setDirtyCanvas?.(true, true);
        }
    }
}

function isCustomPresetValue(val) {
    const str = String(val || "");
    return str.includes("Custom") || !/(\d+)\s*x\s*(\d+)/i.test(str);
}

function parsePresetDims(val, wWidget, hWidget) {
    const str = String(val || "");
    if (!str.includes("Custom")) {
        const m = str.match(/(\d+)\s*x\s*(\d+)/i);
        if (m) return [Number(m[1]), Number(m[2])];
    }
    return [Number(wWidget?.value) || 896, Number(hWidget?.value) || 1152];
}

function gcd(a, b) {
    let x = Math.abs(Math.round(a));
    let y = Math.abs(Math.round(b));
    while (y) {
        [x, y] = [y, x % y];
    }
    return x || 1;
}

function formatAspect(w, h) {
    const key = `${w}x${h}`;
    if (ASPECT_MAP[key]) return ASPECT_MAP[key];
    const g = gcd(w, h);
    const rw = Math.round(w / g);
    const rh = Math.round(h / g);
    if (rw <= 24 && rh <= 24) return `${rw}:${rh}`;
    return w >= h ? `${(w / h).toFixed(2)}:1` : `1:${(h / w).toFixed(2)}`;
}

function findPresetOption(presetWidget, needle) {
    const values = presetWidget?.options?.values || [];
    return values.find((v) => String(v).includes(needle));
}

function insertWidgetAfter(node, anchorWidget, newWidget) {
    const idx = node.widgets.indexOf(anchorWidget);
    if (idx >= 0 && idx < node.widgets.length - 1) {
        node.widgets.splice(idx + 1, 0, newWidget);
    } else {
        node.widgets.push(newWidget);
    }
}

function injectScrollbookSupport() {
    if (!document.getElementById("krea2-studio-scrollbook-style")) {
        const style = document.createElement("style");
        style.id = "krea2-studio-scrollbook-style";
        style.textContent = `
            .comfy-markdown-content,
            .comfy-markdown .tiptap,
            .comfy-markdown > textarea,
            .widget-markdown textarea {
                font-size: 16px !important;
                line-height: 1.55 !important;
                padding: 10px 14px !important;
                overflow-y: auto !important;
                color: #f5f2e6 !important;
            }
            .comfy-markdown-content h1,
            .comfy-markdown .tiptap h1 {
                font-size: 20px !important;
                font-weight: 800 !important;
                color: #ffe066 !important;
                margin: 4px 0 8px 0 !important;
            }
            .comfy-markdown-content h2,
            .comfy-markdown .tiptap h2 {
                font-size: 18px !important;
                font-weight: 800 !important;
                color: #ffe066 !important;
                margin: 6px 0 8px 0 !important;
                border-bottom: 1px solid rgba(255, 224, 102, 0.3) !important;
                padding-bottom: 4px !important;
            }
            .comfy-markdown-content h3,
            .comfy-markdown .tiptap h3 {
                font-size: 16px !important;
                font-weight: 700 !important;
                color: #ffd166 !important;
                margin: 10px 0 4px 0 !important;
            }
            .comfy-markdown-content strong,
            .comfy-markdown .tiptap strong {
                color: #fff3b0 !important;
                font-weight: 700 !important;
            }
            .comfy-markdown-content ul,
            .comfy-markdown-content ol,
            .comfy-markdown .tiptap ul,
            .comfy-markdown .tiptap ol {
                padding-left: 20px !important;
                margin: 4px 0 8px 0 !important;
            }
            .comfy-markdown-content li,
            .comfy-markdown .tiptap li {
                margin: 4px 0 !important;
            }
            .comfy-markdown-content code,
            .comfy-markdown .tiptap code {
                background: rgba(255, 224, 102, 0.16) !important;
                color: #ffe680 !important;
                padding: 1px 5px !important;
                border-radius: 4px !important;
                font-size: 14px !important;
            }
            .comfy-markdown > textarea,
            .widget-markdown textarea {
                background: #2b2305 !important;
                color: #fff8dc !important;
                font-family: inherit !important;
                font-size: 15px !important;
                line-height: 1.55 !important;
            }
            .comfy-markdown-content::-webkit-scrollbar,
            .comfy-markdown .tiptap::-webkit-scrollbar,
            .comfy-markdown > textarea::-webkit-scrollbar,
            .widget-markdown textarea::-webkit-scrollbar {
                width: 8px;
            }
            .comfy-markdown-content::-webkit-scrollbar-thumb,
            .comfy-markdown .tiptap::-webkit-scrollbar-thumb,
            .comfy-markdown > textarea::-webkit-scrollbar-thumb,
            .widget-markdown textarea::-webkit-scrollbar-thumb {
                background: rgba(255, 214, 102, 0.55);
                border-radius: 4px;
            }
        `;
        document.head.appendChild(style);
    }

    if (!window.__krea2StudioScrollbookWheelAttached) {
        window.__krea2StudioScrollbookWheelAttached = true;
        document.addEventListener(
            "wheel",
            (e) => {
                const container = e.target?.closest?.(
                    ".comfy-markdown-content, .comfy-markdown > textarea, .widget-markdown textarea, .comfy-markdown, .widget-markdown"
                );
                if (!container) return;
                const scrollable =
                    container.scrollHeight > container.clientHeight
                        ? container
                        : container.querySelector?.(".comfy-markdown-content, textarea");
                if (scrollable && scrollable.scrollHeight > scrollable.clientHeight) {
                    e.stopPropagation();
                }
            },
            { capture: true, passive: true }
        );
    }
}

app.registerExtension({
    name: "Krea2Studio.CockpitUI",
    setup() {
        injectScrollbookSupport();
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name === "Krea2StudioPreviewPolishSwitch") {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
                const node = this;
                const modeWidget = node.widgets?.find((w) => w.name === "mode");
                if (!modeWidget) return res;

                const origCallback = modeWidget.callback;
                modeWidget.callback = function () {
                    const r = origCallback ? origCallback.apply(this, arguments) : undefined;
                    if (String(modeWidget.value || "").startsWith("4:")) {
                        unbypassNodeChain(node, "external_image", false);
                    }
                    syncNodeColors(node, modeWidget);
                    node.setDirtyCanvas(true, true);
                    return r;
                };

                const origConfigure = node.onConfigure;
                node.onConfigure = function () {
                    const r = origConfigure ? origConfigure.apply(this, arguments) : undefined;
                    syncNodeColors(node, modeWidget);
                    return r;
                };

                const btnWidget = {
                    type: "custom_cockpit_led",
                    name: "cockpit_led_buttons",
                    serialize: false,
                    _rects: [],
                    computeSize(width) {
                        return [width, 108];
                    },
                    draw(ctx, targetNode, widgetWidth, y) {
                        if (y > 5 && this.width !== undefined) {
                            this.width = undefined;
                        }
                        const effWidth = y > 5 && targetNode?.size?.[0] ? targetNode.size[0] : widgetWidth;
                        const padX = 12;
                        const gapX = 8;
                        const gapY = 8;
                        const btnW = Math.max(80, (effWidth - padX * 2 - gapX) / 2);
                        const btnH = 46;
                        const activeIdx = getModeIndex(modeWidget);

                        this._rects = [];
                        ctx.save();

                        for (let i = 0; i < 4; i++) {
                            const col = i % 2;
                            const row = Math.floor(i / 2);
                            const bx = padX + col * (btnW + gapX);
                            const by = y + 4 + row * (btnH + gapY);
                            const cfg = MODE_BUTTONS[i];
                            const isActive = i === activeIdx;

                            this._rects.push({ idx: i, x: bx, y: by, w: btnW, h: btnH });

                            drawRoundRect(ctx, bx, by, btnW, btnH, 7);
                            ctx.fillStyle = isActive ? cfg.activeBg : "#1d232b";
                            ctx.fill();

                            ctx.lineWidth = isActive ? 2.5 : 1;
                            ctx.strokeStyle = isActive ? cfg.border : "#3a4452";
                            ctx.stroke();

                            const ledX = bx + 12;
                            const ledY = by + 15;
                            ctx.beginPath();
                            ctx.arc(ledX, ledY, isActive ? 4.5 : 3.5, 0, Math.PI * 2);
                            ctx.fillStyle = isActive ? "#ffffff" : "#556070";
                            ctx.fill();
                            if (isActive) {
                                ctx.beginPath();
                                ctx.arc(ledX, ledY, 7, 0, Math.PI * 2);
                                ctx.strokeStyle = cfg.border;
                                ctx.lineWidth = 1.5;
                                ctx.stroke();
                            }

                            ctx.textBaseline = "middle";
                            ctx.textAlign = "left";
                            ctx.font = isActive ? "bold 12.5px sans-serif" : "600 11.5px sans-serif";
                            ctx.fillStyle = isActive ? "#ffffff" : "#9aa5b4";
                            ctx.fillText(cfg.label, bx + 23, by + 16);

                            ctx.font = "10px sans-serif";
                            ctx.fillStyle = isActive ? "rgba(255,255,255,0.9)" : "#6e7a8a";
                            ctx.fillText(cfg.sub, bx + 10, by + 35);
                        }

                        ctx.restore();
                    },
                    mouse(event, pos, targetNode) {
                        if (event.type !== "pointerdown" && event.type !== "mousedown") {
                            return false;
                        }
                        const [mx, my] = pos;
                        for (const rect of this._rects) {
                            if (mx >= rect.x && mx <= rect.x + rect.w && my >= rect.y && my <= rect.y + rect.h) {
                                const values = modeWidget.options?.values || [];
                                if (values[rect.idx] !== undefined) {
                                    modeWidget.value = values[rect.idx];
                                    modeWidget.callback?.(modeWidget.value);
                                    syncNodeColors(targetNode, modeWidget);
                                    targetNode.setDirtyCanvas(true, true);
                                    return true;
                                }
                            }
                        }
                        return false;
                    },
                };

                insertWidgetAfter(node, modeWidget, btnWidget);
                syncNodeColors(node, modeWidget);
                return res;
            };
            return;
        }

        if (nodeData?.name === "Krea2StudioResolutionSelector") {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
                const node = this;
                const presetWidget = node.widgets?.find((w) => w.name === "preset");
                const wWidget = node.widgets?.find((w) => w.name === "custom_width");
                const hWidget = node.widgets?.find((w) => w.name === "custom_height");
                if (!presetWidget || !wWidget || !hWidget) return res;

                const syncDimsFromPreset = () => {
                    const str = String(presetWidget.value || "");
                    if (!isCustomPresetValue(str)) {
                        const [pw, ph] = parsePresetDims(str, wWidget, hWidget);
                        wWidget.value = pw;
                        hWidget.value = ph;
                    }
                };

                const origPresetCb = presetWidget.callback;
                presetWidget.callback = function () {
                    syncDimsFromPreset();
                    const r = origPresetCb ? origPresetCb.apply(this, arguments) : undefined;
                    node.setDirtyCanvas(true, true);
                    return r;
                };

                const origConfigure = node.onConfigure;
                node.onConfigure = function () {
                    const r = origConfigure ? origConfigure.apply(this, arguments) : undefined;
                    syncDimsFromPreset();
                    return r;
                };

                const pickerWidget = {
                    type: "custom_cockpit_canvas",
                    name: "cockpit_canvas_picker",
                    serialize: false,
                    _cardRects: [],
                    _swapRect: null,
                    computeSize(width) {
                        return [width, 134];
                    },
                    draw(ctx, targetNode, widgetWidth, y) {
                        if (y > 5 && this.width !== undefined) {
                            this.width = undefined;
                        }
                        const effWidth = y > 5 && targetNode?.size?.[0] ? targetNode.size[0] : widgetWidth;
                        const padX = 12;
                        const prevX = padX;
                        const prevW = 120;
                        const boxY = y + 4;
                        const boxH = 92;

                        const [curW, curH] = parsePresetDims(presetWidget.value, wWidget, hWidget);
                        const aspectLabel = formatAspect(curW, curH);
                        const curPresetStr = String(presetWidget.value || "");
                        const isCustomMode = isCustomPresetValue(curPresetStr);

                        this._cardRects = [];
                        ctx.save();

                        drawRoundRect(ctx, prevX, boxY, prevW, boxH, 7);
                        ctx.fillStyle = "#121820";
                        ctx.fill();
                        ctx.lineWidth = 1;
                        ctx.strokeStyle = "#364659";
                        ctx.stroke();

                        const maxRW = 86;
                        const maxRH = 54;
                        const ratio = Math.max(0.2, Math.min(5.0, curW / Math.max(1, curH)));
                        let drawW = maxRW;
                        let drawH = drawW / ratio;
                        if (drawH > maxRH) {
                            drawH = maxRH;
                            drawW = drawH * ratio;
                        }
                        const rx = prevX + (prevW - drawW) / 2;
                        const ry = boxY + 8 + (maxRH - drawH) / 2;

                        drawRoundRect(ctx, rx, ry, drawW, drawH, 3);
                        ctx.fillStyle = "rgba(45, 140, 240, 0.28)";
                        ctx.fill();
                        ctx.lineWidth = 2;
                        ctx.strokeStyle = "#58b4ff";
                        ctx.stroke();

                        ctx.textAlign = "center";
                        ctx.textBaseline = "middle";
                        ctx.font = "bold 11px sans-serif";
                        ctx.fillStyle = "#e6f2ff";
                        ctx.fillText(`${curW}x${curH}`, prevX + prevW / 2, boxY + 72);
                        ctx.font = "10px sans-serif";
                        ctx.fillStyle = "#7ab8f5";
                        ctx.fillText(`Ratio ${aspectLabel}`, prevX + prevW / 2, boxY + 84);

                        const swapY = y + 100;
                        const swapH = 26;
                        this._swapRect = { x: prevX, y: swapY, w: prevW, h: swapH };
                        drawRoundRect(ctx, prevX, swapY, prevW, swapH, 6);
                        ctx.fillStyle = "#243548";
                        ctx.fill();
                        ctx.lineWidth = 1.2;
                        ctx.strokeStyle = "#4f7da8";
                        ctx.stroke();

                        ctx.font = "bold 11px sans-serif";
                        ctx.fillStyle = "#dceeff";
                        ctx.fillText("Swap W <-> H", prevX + prevW / 2, swapY + swapH / 2 + 0.5);

                        const gridX = 140;
                        const gapX = 6;
                        const gapY = 6;
                        const availW = Math.max(200, effWidth - gridX - padX);
                        const cardW = (availW - gapX * 3) / 4;
                        const cardH = 58;

                        for (let i = 0; i < RESOLUTION_CARDS.length; i++) {
                            const card = RESOLUTION_CARDS[i];
                            const col = i % 4;
                            const row = Math.floor(i / 4);
                            const cx = gridX + col * (cardW + gapX);
                            const cy = y + 4 + row * (cardH + gapY);

                            const isSelected = card.isCustom
                                ? isCustomMode
                                : !isCustomMode && curPresetStr.includes(card.match);

                            this._cardRects.push({ card, x: cx, y: cy, w: cardW, h: cardH });

                            drawRoundRect(ctx, cx, cy, cardW, cardH, 6);
                            ctx.fillStyle = isSelected ? "#1b6ec2" : "#1c222b";
                            ctx.fill();
                            ctx.lineWidth = isSelected ? 2.5 : 1;
                            ctx.strokeStyle = isSelected ? "#6cc3ff" : "#384352";
                            ctx.stroke();

                            if (!card.isCustom) {
                                const mMaxW = 18;
                                const mMaxH = 12;
                                const mr = card.w / card.h;
                                let mw = mMaxW;
                                let mh = mw / mr;
                                if (mh > mMaxH) {
                                    mh = mMaxH;
                                    mw = mh * mr;
                                }
                                const mx = cx + (cardW - mw) / 2;
                                const my = cy + 6 + (mMaxH - mh) / 2;
                                ctx.fillStyle = isSelected ? "rgba(255,255,255,0.3)" : "rgba(120,165,220,0.2)";
                                ctx.fillRect(mx, my, mw, mh);
                                ctx.lineWidth = 1;
                                ctx.strokeStyle = isSelected ? "#ffffff" : "#6f8fb5";
                                ctx.strokeRect(mx, my, mw, mh);
                            }

                            ctx.textAlign = "center";
                            ctx.textBaseline = "middle";
                            ctx.font = isSelected ? "bold 10.5px sans-serif" : "600 10.5px sans-serif";
                            ctx.fillStyle = isSelected ? "#ffffff" : "#cfd8e3";
                            ctx.fillText(card.title, cx + cardW / 2, card.isCustom ? cy + 23 : cy + 31);

                            ctx.font = "10px sans-serif";
                            ctx.fillStyle = isSelected ? "rgba(255,255,255,0.88)" : "#7e8a9a";
                            ctx.fillText(card.dim, cx + cardW / 2, card.isCustom ? cy + 41 : cy + 47);
                        }

                        ctx.restore();
                    },
                    mouse(event, pos, targetNode) {
                        if (event.type !== "pointerdown" && event.type !== "mousedown") {
                            return false;
                        }
                        const [mx, my] = pos;

                        const sr = this._swapRect;
                        if (sr && mx >= sr.x && mx <= sr.x + sr.w && my >= sr.y && my <= sr.y + sr.h) {
                            const [curW, curH] = parsePresetDims(presetWidget.value, wWidget, hWidget);
                            const newW = curH;
                            const newH = curW;
                            const found = findPresetOption(presetWidget, `${newW} x ${newH}`);
                            if (found) {
                                presetWidget.value = found;
                            } else {
                                const customOpt = findPresetOption(presetWidget, "Custom");
                                if (customOpt) presetWidget.value = customOpt;
                            }
                            wWidget.value = newW;
                            hWidget.value = newH;
                            wWidget.callback?.(wWidget.value);
                            hWidget.callback?.(hWidget.value);
                            presetWidget.callback?.(presetWidget.value);
                            targetNode.setDirtyCanvas(true, true);
                            return true;
                        }

                        for (const item of this._cardRects) {
                            if (mx >= item.x && mx <= item.x + item.w && my >= item.y && my <= item.y + item.h) {
                                const opt = findPresetOption(presetWidget, item.card.match);
                                if (opt) {
                                    presetWidget.value = opt;
                                    if (!item.card.isCustom) {
                                        wWidget.value = item.card.w;
                                        hWidget.value = item.card.h;
                                        wWidget.callback?.(wWidget.value);
                                        hWidget.callback?.(hWidget.value);
                                    }
                                    presetWidget.callback?.(presetWidget.value);
                                    targetNode.setDirtyCanvas(true, true);
                                    return true;
                                }
                            }
                        }
                        return false;
                    },
                };

                insertWidgetAfter(node, presetWidget, pickerWidget);
                return res;
            };
            return;
        }

        if (nodeData?.name === "Krea2StudioModeSwitch") {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
                const node = this;
                const modeWidget = node.widgets?.find((w) => w.name === "mode");
                if (!modeWidget) return res;

                const origCallback = modeWidget.callback;
                modeWidget.callback = function () {
                    const r = origCallback ? origCallback.apply(this, arguments) : undefined;
                    const mv = String(modeWidget.value || "");
                    if (mv.startsWith("2:")) {
                        unbypassNodeChain(node, "i2i_latent", true);
                    } else if (mv.startsWith("3:")) {
                        unbypassNodeChain(node, "inpaint_latent", true);
                    }
                    node.setDirtyCanvas(true, true);
                    return r;
                };

                const aioWidget = {
                    type: "custom_cockpit_aio",
                    name: "cockpit_aio_buttons",
                    serialize: false,
                    _rects: [],
                    computeSize(width) {
                        return [width, 54];
                    },
                    draw(ctx, targetNode, widgetWidth, y) {
                        if (y > 5 && this.width !== undefined) {
                            this.width = undefined;
                        }
                        const effWidth = y > 5 && targetNode?.size?.[0] ? targetNode.size[0] : widgetWidth;
                        const padX = 12;
                        const gapX = 8;
                        const btnW = Math.max(70, (effWidth - padX * 2 - gapX * 2) / 3);
                        const btnH = 44;
                        const activeIdx = getModeIndex(modeWidget);

                        this._rects = [];
                        ctx.save();

                        for (let i = 0; i < AIO_BUTTONS.length; i++) {
                            const cfg = AIO_BUTTONS[i];
                            const bx = padX + i * (btnW + gapX);
                            const by = y + 4;
                            const isActive = i === activeIdx;

                            this._rects.push({ idx: i, x: bx, y: by, w: btnW, h: btnH });

                            drawRoundRect(ctx, bx, by, btnW, btnH, 7);
                            ctx.fillStyle = isActive ? cfg.activeBg : "#1d232b";
                            ctx.fill();
                            ctx.lineWidth = isActive ? 2.5 : 1;
                            ctx.strokeStyle = isActive ? cfg.border : "#3a4452";
                            ctx.stroke();

                            const ledX = bx + 11;
                            const ledY = by + 15;
                            ctx.beginPath();
                            ctx.arc(ledX, ledY, isActive ? 4 : 3, 0, Math.PI * 2);
                            ctx.fillStyle = isActive ? "#ffffff" : "#556070";
                            ctx.fill();

                            ctx.textBaseline = "middle";
                            ctx.textAlign = "left";
                            ctx.font = isActive ? "bold 12px sans-serif" : "600 11px sans-serif";
                            ctx.fillStyle = isActive ? "#ffffff" : "#9aa5b4";
                            ctx.fillText(cfg.label, bx + 20, by + 16);

                            ctx.font = "10px sans-serif";
                            ctx.fillStyle = isActive ? "rgba(255,255,255,0.88)" : "#6e7a8a";
                            ctx.fillText(cfg.sub, bx + 10, by + 34);
                        }

                        ctx.restore();
                    },
                    mouse(event, pos, targetNode) {
                        if (event.type !== "pointerdown" && event.type !== "mousedown") {
                            return false;
                        }
                        const [mx, my] = pos;
                        for (const rect of this._rects) {
                            if (mx >= rect.x && mx <= rect.x + rect.w && my >= rect.y && my <= rect.y + rect.h) {
                                const values = modeWidget.options?.values || [];
                                if (values[rect.idx] !== undefined) {
                                    modeWidget.value = values[rect.idx];
                                    modeWidget.callback?.(modeWidget.value);
                                    targetNode.setDirtyCanvas(true, true);
                                    return true;
                                }
                            }
                        }
                        return false;
                    },
                };

                insertWidgetAfter(node, modeWidget, aioWidget);
                return res;
            };
        }
    },
});
