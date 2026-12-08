import { app } from "../../scripts/app.js";

const FRAMING_TO_RESOLUTION = {
  "Full Body Front (Head to Toe - Sheet Recommended)": {
    preset: "Master Full-Body 2:3 (960 x 1440)",
    w: 960,
    h: 1440,
  },
  "Full Body Rear / Over-Shoulder": {
    preset: "Master Full-Body 2:3 (960 x 1440)",
    w: 960,
    h: 1440,
  },
  "3/4 Shot Knees-Up (Outfit Check)": {
    preset: "Large Portrait 3:4 (1024 x 1344)",
    w: 1024,
    h: 1344,
  },
  "Upper Body Waist-Up (Face & Top Focus)": {
    preset: "Portrait 3:4 (896 x 1152)",
    w: 896,
    h: 1152,
  },
  "Close-Up Headshot (Master Face Sheet)": {
    preset: "Square 1:1 (1024 x 1024)",
    w: 1024,
    h: 1024,
  },
  "3-View Character Turnaround Sheet (Front / Side / Back)": {
    preset: "Cinematic 16:9 (1344 x 768)",
    w: 1344,
    h: 768,
  },
};

function isResolutionNode(node) {
  return node?.type === "Krea2StudioResolutionSelector" || node?.type === "ZImageResolutionSelector";
}

function syncResolutionNodes(framingValue) {
  const target = FRAMING_TO_RESOLUTION[framingValue];
  if (!target || !app.graph?._nodes) return;

  for (const node of app.graph._nodes) {
    if (!isResolutionNode(node) || !node.widgets) continue;
    const presetW = node.widgets.find((w) => w.name === "preset");
    const cw = node.widgets.find((w) => w.name === "custom_width");
    const ch = node.widgets.find((w) => w.name === "custom_height");
    if (presetW) {
      const choices = presetW.options?.values;
      if (!Array.isArray(choices) || choices.includes(target.preset)) {
        presetW.value = target.preset;
      } else {
        presetW.value = choices.find((c) => String(c).includes("Custom")) || presetW.value;
      }
      if (typeof presetW.callback === "function") {
        presetW.callback(presetW.value, app.canvas, node);
      }
    }
    if (cw) cw.value = target.w;
    if (ch) ch.value = target.h;
    node.setDirtyCanvas?.(true, true);
  }
}

app.registerExtension({
  name: "Krea2.FactoryAutoSync",
  async nodeCreated(node) {
    if (node.comfyClass !== "Krea2CharacterFactoryEncode") return;
    const framingW = node.widgets?.find((w) => w.name === "framing_preset");
    if (!framingW) return;
    const origCb = framingW.callback;
    framingW.callback = function (value, ...rest) {
      if (origCb) origCb.call(this, value, ...rest);
      syncResolutionNodes(value);
    };
  },
});
