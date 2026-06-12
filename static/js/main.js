const state = {
    mode: "image",
    imageModel: "RF",
    labModel: "RF",
    labTime: 0,
    selectedFile: null,
};

const qs = (s) => document.querySelector(s);
const qsa = (s) => Array.from(document.querySelectorAll(s));

const iconMap = {
    cpu: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 15h3M1 9h3M1 15h3"/></svg>`,
    scan: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2M7 12h10"/></svg>`,
    flask: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 3h6M10 3v6l-5.5 8.5A2.2 2.2 0 0 0 6.4 21h11.2a2.2 2.2 0 0 0 1.9-3.5L14 9V3"/><path d="M7.5 16h9"/></svg>`,
    image: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8" cy="9" r="2"/><path d="M21 16l-5-5L5 20"/></svg>`,
    palette: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22a10 10 0 1 1 10-10c0 2.2-1.4 3-3 3h-1.5a2 2 0 0 0-2 2c0 .6.2 1 .2 1.5 0 1.8-1.5 3.5-3.7 3.5Z"/><circle cx="7.5" cy="10.5" r="1"/><circle cx="10.5" cy="7.5" r="1"/><circle cx="14.5" cy="7.5" r="1"/><circle cx="16.5" cy="11" r="1"/></svg>`,
    tree: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22V8"/><path d="M7 8l5-6 5 6"/><path d="M5 14l7-8 7 8"/><path d="M4 19l8-9 8 9"/></svg>`,
    spark: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3Z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8L19 15Z"/></svg>`,
    sliders: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3"/><path d="M2 14h4M10 8h4M18 16h4"/></svg>`,
    gauge: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 14a8 8 0 1 1 16 0"/><path d="M12 14l4-5"/><path d="M4 18h16"/></svg>`,
    play: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M8 5v14l11-7-11-7Z"/></svg>`,
    droplet: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22a7 7 0 0 0 7-7c0-4-7-13-7-13S5 11 5 15a7 7 0 0 0 7 7Z"/></svg>`,
};

const modelDescriptions = {
    auto: {
        icon: "spark",
        title: "当前模型：自动推荐",
        desc: "系统会根据输入模式选择默认推荐模型，图像与 Lab 模式默认优先使用 RF。",
    },
    PLSR: {
        icon: "sliders",
        title: "当前模型：PLSR",
        desc: "解释性较强，适合线性相关的光谱或颜色特征建模。",
    },
    SVR: {
        icon: "gauge",
        title: "当前模型：SVR",
        desc: "适合小样本非线性回归，对特征标准化较敏感。",
    },
    RF: {
        icon: "tree",
        title: "当前模型：RF",
        desc: "鲁棒性较强，适合小样本与非线性关系，推荐作为工程默认模型。",
    },
    NN: {
        icon: "cpu",
        title: "当前模型：NN",
        desc: "适合非线性拟合，但对样本量、标准化和训练参数更敏感。",
    },
    CNN: {
        icon: "scan",
        title: "当前模型：CNN",
        desc: "适合图像深层特征学习，如使用真实 CNN 模型可进一步增强图像表达能力。",
    },
    Linear: {
        icon: "sliders",
        title: "当前模型：Linear",
        desc: "线性基线模型，结果更易解释，适合与非线性模型对比。",
    },
};

function injectIcons(root = document) {
    root.querySelectorAll("i[data-icon]").forEach((el) => {
        const name = el.dataset.icon;
        el.innerHTML = iconMap[name] || iconMap.cpu;
    });
}

const modeCards = qsa(".mode-card");
const imageModelOptions = qs("#imageModelOptions");
const labModelOptions = qs("#labModelOptions");
const imageExtra = qs("#imageExtra");
const labExtra = qs("#labExtra");
const imageInputPanel = qs("#imageInputPanel");
const labInputPanel = qs("#labInputPanel");
const inputSubtitle = qs("#inputSubtitle");
const compareAll = qs("#compareAll");
const useTime = qs("#useTime");
const imageTime = qs("#imageTime");
const modelInfo = qs("#modelInfo");

const dropZone = qs("#dropZone");
const fileInput = qs("#fileInput");
const selectBtn = qs("#selectBtn");
const previewBox = qs("#previewBox");
const previewImage = qs("#previewImage");
const resetImageBtn = qs("#resetImageBtn");

const maturityRange = qs("#maturityRange");
const maturityValue = qs("#maturityValue");
const lValue = qs("#lValue");
const aValue = qs("#aValue");
const bValue = qs("#bValue");
const cValue = qs("#cValue");

const predictBtn = qs("#predictBtn");
const messageBox = qs("#messageBox");
const loadingPanel = qs("#loadingPanel");
const resultPanel = qs("#resultPanel");
const clearResultBtn = qs("#clearResultBtn");

const tssValue = qs("#tssValue");
const taValue = qs("#taValue");
const modelValue = qs("#modelValue");
const modeValue = qs("#modeValue");
const resultSubtitle = qs("#resultSubtitle");
const metaGrid = qs("#metaGrid");
const compareBody = qs("#compareBody");

function showMessage(msg) {
    messageBox.textContent = msg;
    messageBox.style.display = "block";
}

function hideMessage() {
    messageBox.textContent = "";
    messageBox.style.display = "none";
}

function updateModelInfo(modelName) {
    const info = modelDescriptions[modelName] || modelDescriptions.RF;
    modelInfo.innerHTML = `
        <span class="model-info-icon"><i data-icon="${info.icon}"></i></span>
        <div>
            <strong>${info.title}</strong>
            <small>${info.desc}</small>
        </div>
    `;
    injectIcons(modelInfo);
}

function setMode(mode) {
    state.mode = mode;

    modeCards.forEach((card) => {
        card.classList.toggle("active", card.dataset.mode === mode);
    });

    const isImage = mode === "image";

    imageModelOptions.classList.toggle("hidden", !isImage);
    labModelOptions.classList.toggle("hidden", isImage);
    imageExtra.classList.toggle("hidden", !isImage);
    labExtra.classList.toggle("hidden", isImage);
    imageInputPanel.classList.toggle("hidden", !isImage);
    labInputPanel.classList.toggle("hidden", isImage);

    inputSubtitle.textContent = isImage
        ? "上传果粒图片，系统将进行图像检测与特征提取。"
        : "输入 maturity 1-7 与 L*a*b* 数值，系统将调用 Lab 预测模型。";

    updateModelInfo(isImage ? state.imageModel : state.labModel);
    hideMessage();
}

modeCards.forEach((card) => {
    card.addEventListener("click", () => setMode(card.dataset.mode));
});

function bindModelChips(container, stateKey) {
    container.querySelectorAll(".chip").forEach((chip) => {
        chip.addEventListener("click", () => {
            container.querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
            chip.classList.add("active");
            state[stateKey] = chip.dataset.model;
            updateModelInfo(chip.dataset.model);
        });
    });
}

bindModelChips(imageModelOptions, "imageModel");
bindModelChips(labModelOptions, "labModel");

qs("#labTimeOptions").querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
        qs("#labTimeOptions").querySelectorAll("button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.labTime = Number(btn.dataset.time);
    });
});

maturityRange.addEventListener("input", () => {
    maturityValue.textContent = maturityRange.value;
});

function updateCValue() {
    const a = Number(aValue.value);
    const b = Number(bValue.value);

    if (Number.isFinite(a) && Number.isFinite(b) && aValue.value !== "" && bValue.value !== "") {
        cValue.value = Math.sqrt(a * a + b * b).toFixed(4);
    } else {
        cValue.value = "--";
    }
}

[aValue, bValue].forEach((input) => {
    input.addEventListener("input", updateCValue);
});

selectBtn.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", (e) => {
    handleFile(e.target.files[0]);
});

["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.add("dragover");
    });
});

["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
    });
});

dropZone.addEventListener("drop", (e) => {
    handleFile(e.dataTransfer.files[0]);
});

function handleFile(file) {
    hideMessage();

    if (!file) return;

    if (!file.type.startsWith("image/")) {
        showMessage("请选择有效图片文件。");
        return;
    }

    state.selectedFile = file;

    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        previewBox.classList.remove("hidden");
        dropZone.classList.add("hidden");
    };

    reader.readAsDataURL(file);
}

resetImageBtn.addEventListener("click", () => {
    state.selectedFile = null;
    fileInput.value = "";
    previewImage.src = "";
    previewBox.classList.add("hidden");
    dropZone.classList.remove("hidden");
});

function setLoading(isLoading) {
    loadingPanel.classList.toggle("hidden", !isLoading);
    predictBtn.disabled = isLoading;
    predictBtn.innerHTML = isLoading
        ? `<i data-icon="scan"></i>预测中...`
        : `<i data-icon="play"></i>开始智能预测`;
    injectIcons(predictBtn);
}

function fmt(v, digits = 4) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
    return Number(v).toFixed(digits).replace(/\.0+$/, "");
}

function renderMeta(items) {
    metaGrid.innerHTML = items.map((item) => `
        <div class="meta-item">
            <span>${item.label}</span>
            <strong>${item.value}</strong>
        </div>
    `).join("");
}

function renderCompare(predictions) {
    compareBody.innerHTML = predictions.map((row) => {
        const ok = row.available;
        return `
            <tr>
                <td><strong>${row.model}</strong></td>
                <td>${ok ? fmt(row.tss, 3) : "--"}</td>
                <td>${ok ? fmt(row.ta, 4) : "--"}</td>
                <td class="${ok ? "status-ok" : "status-miss"}">
                    ${ok ? "可用" : (row.message || "缺少模型")}
                </td>
            </tr>
        `;
    }).join("");
}

function renderResult(data) {
    const primary = data.primary || {};

    tssValue.textContent = fmt(primary.tss, 3);
    taValue.textContent = fmt(primary.ta, 4);
    modelValue.textContent = primary.model || data.selected_model || "--";
    modeValue.textContent = data.mode === "image" ? "图像特征预测" : "Lab 色彩预测";
    resultSubtitle.textContent = data.compare_all ? "已开启多模型对比输出。" : "当前为单模型预测输出。";

    if (data.mode === "image") {
        renderMeta([
            { label: "输入模式", value: "图像特征预测" },
            { label: "选择模型", value: data.selected_model },
            { label: "时间特征", value: data.use_time ? "已加入" : "未加入" },
            { label: "最终特征维度", value: data.meta?.final_feature_dim ?? "--" },
        ]);
    } else {
        renderMeta([
            { label: "输入模式", value: "Lab 色彩预测" },
            { label: "时间点", value: `${data.time} d` },
            { label: "成熟度等级", value: data.maturity },
            { label: "c* 色度", value: data.c_value },
        ]);
    }

    renderCompare(data.predictions || []);
    resultPanel.classList.remove("hidden");
    resultPanel.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function predictImage() {
    if (!state.selectedFile) {
        showMessage("请先上传一张图片。");
        return null;
    }

    const form = new FormData();
    form.append("image", state.selectedFile);
    form.append("model", state.imageModel);
    form.append("compare_all", compareAll.checked ? "true" : "false");
    form.append("use_time", useTime.checked ? "true" : "false");
    form.append("time", imageTime.value || "");

    const res = await fetch("/api/predict/image", {
        method: "POST",
        body: form,
    });

    return await res.json();
}

async function predictLab() {
    if (!lValue.value || !aValue.value || !bValue.value) {
        showMessage("请完整输入 L*、a*、b* 数值。");
        return null;
    }

    const body = {
        model: state.labModel,
        compare_all: compareAll.checked,
        time: state.labTime,
        maturity: Number(maturityRange.value),
        L_value: Number(lValue.value),
        a_value: Number(aValue.value),
        b_value: Number(bValue.value),
    };

    const res = await fetch("/api/predict/lab", {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
        },
        body: JSON.stringify(body),
    });

    return await res.json();
}

predictBtn.addEventListener("click", async () => {
    hideMessage();
    setLoading(true);

    try {
        const json = state.mode === "image" ? await predictImage() : await predictLab();

        if (!json) return;

        if (!json.success) {
            showMessage(json.message || "预测失败，请检查模型文件或输入参数。");
            return;
        }

        renderResult(json.data);
    } catch (err) {
        showMessage("请求失败，请确认 Flask 服务已正常启动。错误：" + err.message);
    } finally {
        setLoading(false);
    }
});

clearResultBtn.addEventListener("click", () => {
    resultPanel.classList.add("hidden");
});

injectIcons();
updateModelInfo("RF");