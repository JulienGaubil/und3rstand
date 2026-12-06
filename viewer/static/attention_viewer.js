/**
 * Attention Viewer - canvas frontend of viewer/attention_viewer.py.
 *
 * Shows the selected query token on the query image and, for the selected layer and
 * head, its attention over the target view(s) as a heatmap with a colorbar.
 */

// Matplotlib's managua colormap (the paper's colormap), as 64 evenly spaced stops.
const MANAGUA = [
    'ffcf67', 'fac764', 'f5bf62', 'f0b75f', 'ebb05d', 'e6a85a', 'e1a158', 'dd9a55',
    'd89353', 'd38c51', 'ce864f', 'c97f4c', 'c5794a', 'c07348', 'bb6d46', 'b66745',
    'af6042', 'aa5b41', 'a4553f', '9e503e', '984b3c', '92463b', '8c413a', '863c39',
    '7f3839', '793439', '733039', '6d2d3a', '672b3c', '62293f', '5e2942', '5a2846',
    '552a4c', '522b51', '502e58', '4e315e', '4d3566', '4c3a6d', '4c3f75', '4c447d',
    '4c4a85', '4d4f8c', '4e5593', '4f5b9a', '5161a1', '5367a7', '556eac', '5774b2',
    '597bb8', '5c81bd', '5e88c2', '608ec7', '6395cc', '669cd0', '68a3d5', '6baada',
    '6db1de', '70b8e3', '73c0e7', '76c7ec', '78cff1', '7bd7f5', '7edffa', '81e7ff',
].map((hex) => [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16)));

const state = {
    ws: null,
    connected: false,
    pendingBinaryQueue: [],
    numLayers: 0,
    layerIds: [],
    layersMeta: [],
    numBatches: 1,
    currentLayer: 0,
    currentBatch: 0,
    tokenH: 0,
    tokenW: 0,
    imgH: 0,
    imgW: 0,
    views: [],
    viewLabels: [],
    srcView: 0,
    srcViewDisplay: '0',
    tgtView: 0,
    tgtViewDisplay: '0',
    head: 'avg',
    visMode: 'single',
    queryX: 0,
    queryY: 0,
    queryByView: new Map(),
    imageCache: new Map(),
    attnCache: new Map(),
    queryDrawRect: { x: 0, y: 0, w: 0, h: 0 },
    queryRectsByView: new Map(),
    targetDrawRect: { x: 0, y: 0, w: 0, h: 0 },
    targetRectsByView: new Map(),
    targetTileRectsByView: new Map(),
    targetSharedColorbarRect: null,
    commandsVisible: true,
    shuttingDown: false,
};

const queryCanvas = document.getElementById('query-canvas');
const targetCanvas = document.getElementById('target-canvas');
const queryCtx = queryCanvas.getContext('2d');
const targetCtx = targetCanvas.getContext('2d');
let drawRaf = 0;

state.queryDrawRect = { x: 0, y: 0, w: queryCanvas.width, h: queryCanvas.height };
state.targetDrawRect = { x: 0, y: 0, w: targetCanvas.width, h: targetCanvas.height };

function setStatus(text) {
    document.getElementById('status').textContent = text;
}

function updateStatusDot(connected) {
    const dot = document.getElementById('status-dot');
    if (!dot) return;
    dot.style.background = connected ? '#22d3ee' : '#ef4444';
    dot.style.boxShadow = connected ? '0 0 10px #22d3ee' : '0 0 10px #ef4444';
}

function cacheKeyImage(view, batch) {
    return `${view}:${batch}`;
}

function cacheKeyAttn(layer, batch, srcView, tgtView) {
    return `${layer}:${batch}:${srcView}:${tgtView}`;
}

function getCurrentLayerMeta() {
    return state.layersMeta[state.currentLayer] || {};
}

function getTargetsByQuery() {
    const meta = getCurrentLayerMeta();
    const out = new Map();
    const raw = meta.targets_by_query;
    if (raw && typeof raw === 'object') {
        for (const [srcRaw, targetsRaw] of Object.entries(raw)) {
            const src = parseInt(srcRaw, 10);
            if (Number.isNaN(src)) continue;
            if (targetsRaw === null) {
                out.set(src, null);
                continue;
            }
            if (!Array.isArray(targetsRaw)) continue;
            const targets = [];
            for (const tgt of targetsRaw) {
                const v = parseInt(String(tgt), 10);
                if (!Number.isNaN(v)) targets.push(v);
            }
            out.set(src, Array.from(new Set(targets)).sort((a, b) => a - b));
        }
    }
    return out;
}

function getQueryViews() {
    const targetsByQuery = getTargetsByQuery();
    const queries = [];
    for (const [src, targets] of targetsByQuery.entries()) {
        if (Array.isArray(targets) && targets.length > 0) queries.push(src);
    }
    return queries.sort((a, b) => a - b);
}

function getAllowedSources() {
    return getQueryViews();
}

function getAllowedTargets(srcView) {
    const targetsByQuery = getTargetsByQuery();
    const targets = targetsByQuery.get(srcView);
    if (targets === null) {
        return [];
    }
    if (Array.isArray(targets)) {
        return targets.slice();
    }
    return [];
}

function getTargetsForCurrentSourceSelection() {
    return getAllowedTargets(state.srcView);
}

function ensureQueryForView(view) {
    if (!state.queryByView.has(view)) {
        state.queryByView.set(view, { x: 0, y: 0 });
    }
}

function setActiveSrcView(view) {
    state.srcView = view;
    ensureQueryForView(view);
    const q = state.queryByView.get(view);
    state.queryX = q.x;
    state.queryY = q.y;
    updateQueryInfo();
}

function setQueryForView(view, x, y) {
    ensureQueryForView(view);
    state.queryByView.set(view, { x, y });
    if (state.srcView === view) {
        state.queryX = x;
        state.queryY = y;
    }
    updateQueryInfo();
}

function getQueryForView(view) {
    ensureQueryForView(view);
    return state.queryByView.get(view);
}

function updateQueryInfo() {
    const info = document.getElementById('query-info');
    if (!info) return;
    info.textContent = `Query patch (${formatViewLabel(state.srcView)}): (${state.queryX}, ${state.queryY})`;
}

function formatViewLabel(view) {
    const idx = state.views.indexOf(view);
    if (idx >= 0 && state.viewLabels[idx]) return state.viewLabels[idx];
    return `view ${view + 1}`;
}

function sendMessage(msg) {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify(msg));
    }
}

function scheduleDraw(stabilizeLayout = false) {
    if (drawRaf) {
        cancelAnimationFrame(drawRaf);
        drawRaf = 0;
    }
    if (stabilizeLayout) {
        drawRaf = requestAnimationFrame(() => {
            drawRaf = requestAnimationFrame(() => {
                drawRaf = 0;
                drawPanels();
            });
        });
        return;
    }
    drawRaf = requestAnimationFrame(() => {
        drawRaf = 0;
        drawPanels();
    });
}

function connectWebSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    state.ws = new WebSocket(`${protocol}//${window.location.host}/ws`);

    state.ws.onopen = () => {
        state.connected = true;
        setStatus('Connected');
        updateStatusDot(true);
        sendMessage({ cmd: 'meta' });
    };
    state.ws.onclose = () => {
        state.connected = false;
        setStatus('Disconnected');
        updateStatusDot(false);
        if (state.shuttingDown) return;
    };
    state.ws.onerror = () => {
        setStatus('WebSocket error');
        updateStatusDot(false);
    };
    state.ws.onmessage = handleMessage;
}

function handleMessage(event) {
    if (typeof event.data === 'string') {
        const msg = JSON.parse(event.data);
        if (msg.error) {
            setStatus(`Error: ${msg.error}`);
            return;
        }
        if (msg.num_layers !== undefined) {
            handleMeta(msg);
            return;
        }
        if (msg.cmd === 'quitting') {
            closeViewerTab();
            return;
        }
        if (msg.cmd === 'image') {
            state.pendingBinaryQueue.push({
                type: 'image',
                view: msg.view,
                batch: msg.batch,
                H: msg.H,
                W: msg.W,
            });
            return;
        }
        if (msg.cmd === 'attn') {
            state.pendingBinaryQueue.push({
                type: 'attn',
                layer: msg.layer,
                batch: msg.batch,
                srcView: msg.src_view,
                tgtView: msg.tgt_view,
                numHeads: msg.num_heads,
                Q: msg.Q,
                K: msg.K,
            });
            return;
        }
    } else {
        handleBinary(event.data);
    }
}

function closeViewerTab() {
    state.shuttingDown = true;
    if (state.ws) state.ws.close();
    window.open('', '_self');
    window.close();
}

function requestQuit() {
    state.shuttingDown = true;
    sendMessage({ cmd: 'quit' });
}

async function handleBinary(blob) {
    if (state.pendingBinaryQueue.length === 0) return;
    const req = state.pendingBinaryQueue.shift();
    const buffer = await blob.arrayBuffer();

    if (req.type === 'image') {
        const expected = req.H * req.W * 3;
        if (buffer.byteLength !== expected) {
            setStatus(`Invalid image payload: ${buffer.byteLength} != ${expected}`);
            return;
        }
        const data = new Uint8Array(buffer);
        state.imageCache.set(cacheKeyImage(req.view, req.batch), { W: req.W, H: req.H, data });
        scheduleDraw();
        return;
    }

    if (req.type === 'attn') {
        const expectedBytes = req.numHeads * req.Q * req.K * 2;
        if (buffer.byteLength !== expectedBytes) {
            setStatus(`Invalid attn payload: ${buffer.byteLength} != ${expectedBytes}`);
            return;
        }
        const data = decodeFloat16Array(new Uint16Array(buffer));
        state.attnCache.set(
            cacheKeyAttn(req.layer, req.batch, req.srcView, req.tgtView),
            { numHeads: req.numHeads, Q: req.Q, K: req.K, data }
        );
        scheduleDraw();
    }
}

function handleMeta(meta) {
    state.numLayers = meta.num_layers;
    state.layerIds = meta.layer_ids;
    state.layersMeta = meta.layers_meta || [];
    state.numBatches = meta.num_batches || 1;
    state.currentBatch = meta.default_batch || 0;
    state.tokenH = meta.token_hw?.[0] || 0;
    state.tokenW = meta.token_hw?.[1] || 0;
    state.imgH = meta.img_h || 0;
    state.imgW = meta.img_w || 0;
    state.views = Array.isArray(meta.views) && meta.views.length > 0 ? meta.views.slice() : [0, 1];
    state.viewLabels = state.views.map((v) => `view ${v + 1}`);
    state.queryByView = new Map();
    for (const view of state.views) {
        state.queryByView.set(view, { x: 0, y: 0 });
    }
    if (!state.views.includes(state.srcView)) {
        state.srcView = state.views[0] ?? 0;
    }
    if (!state.views.includes(state.tgtView)) {
        state.tgtView = state.views[0] ?? 0;
    }
    state.srcViewDisplay = String(state.srcView);
    state.tgtViewDisplay = String(state.tgtView);
    setActiveSrcView(state.srcView);
    setupUI();
    requestCurrentImages();
    requestCurrentAttention();
}

function setupUI() {
    const srcSel = document.getElementById('src-view');
    const tgtSel = document.getElementById('tgt-view');
    const headSel = document.getElementById('head');
    const visHeadBtn = document.getElementById('btn-vis-head');
    const visGridBtn = document.getElementById('btn-vis-grid');
    const quitBtn = document.getElementById('btn-quit-top');
    const commandsBtn = document.getElementById('btn-toggle-commands');
    const controlsPanel = document.getElementById('controls');
    const workspace = document.getElementById('workspace');
    const main = document.querySelector('.main');

    setupLayerSelector();
    setupBatchSelector();
    setupCustomDropdown('layer-select', 'layer-dropdown-menu');
    setupCustomDropdown('batch-select', 'batch-dropdown-menu');

    updateLayerDerivedControls();
    updateLayerDisplay();
    updateBatchDisplay();

    srcSel.onchange = () => {
        state.srcViewDisplay = srcSel.value;
        const view = parseInt(state.srcViewDisplay, 10);
        if (!Number.isNaN(view)) {
            setActiveSrcView(view);
        }
        syncTargetViewForMode();
        updateTargetOptions();
        updateHeadRowVisibility();
        scheduleDraw();
        requestCurrentAttention();
    };
    tgtSel.onchange = () => {
        state.tgtViewDisplay = tgtSel.value;
        if (state.tgtViewDisplay !== 'all') {
            const view = parseInt(state.tgtViewDisplay, 10);
            if (!Number.isNaN(view)) {
                state.tgtView = view;
            }
        }
        updateHeadRowVisibility();
        scheduleDraw();
        requestCurrentAttention();
    };
    if (visHeadBtn) visHeadBtn.onclick = () => setVisMode('single');
    if (visGridBtn) visGridBtn.onclick = () => setVisMode('grid');
    headSel.onchange = () => {
        state.head = headSel.value;
        scheduleDraw();
    };
    if (quitBtn) quitBtn.onclick = () => requestQuit();

    if (commandsBtn && controlsPanel) {
        const applyCommandsLayout = () => {
            controlsPanel.classList.toggle('collapsed', !state.commandsVisible);
            if (workspace) workspace.classList.toggle('expanded', !state.commandsVisible);
            if (main) main.classList.toggle('expanded', !state.commandsVisible);
        };
        const syncBtn = () => {
            commandsBtn.textContent = state.commandsVisible ? 'Hide Commands' : 'Show Commands';
        };
        commandsBtn.onclick = () => {
            state.commandsVisible = !state.commandsVisible;
            applyCommandsLayout();
            syncBtn();
            scheduleDraw(true);
        };
        applyCommandsLayout();
        syncBtn();
    }

    queryCanvas.addEventListener('click', (ev) => {
        const rect = queryCanvas.getBoundingClientRect();
        const sx = queryCanvas.width / rect.width;
        const sy = queryCanvas.height / rect.height;
        const x = (ev.clientX - rect.left) * sx;
        const y = (ev.clientY - rect.top) * sy;
        const rects = state.queryRectsByView.size ? state.queryRectsByView : new Map([[state.srcView, state.queryDrawRect]]);
        let hitView = null;
        let hitRect = null;
        for (const [view, r] of rects.entries()) {
            if (x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) {
                hitView = view;
                hitRect = r;
                break;
            }
        }
        if (hitView === null || !hitRect) return;

        const tx = Math.max(0, Math.min(state.tokenW - 1, Math.floor(((x - hitRect.x) / hitRect.w) * state.tokenW)));
        const ty = Math.max(0, Math.min(state.tokenH - 1, Math.floor(((y - hitRect.y) / hitRect.h) * state.tokenH)));
        setActiveSrcView(hitView);
        setQueryForView(hitView, tx, ty);
        state.srcViewDisplay = String(hitView);
        const srcSel = document.getElementById('src-view');
        if (srcSel) srcSel.value = state.srcViewDisplay;
        syncTargetViewForMode();
        updateTargetOptions();
        updateHeadRowVisibility();
        scheduleDraw();
        requestCurrentAttention();
    });

    document.addEventListener('keydown', (ev) => {
        if (ev.key === 'ArrowLeft' && state.currentLayer > 0) {
            setCurrentLayer(state.currentLayer - 1);
        } else if (ev.key === 'ArrowRight' && state.currentLayer < state.numLayers - 1) {
            setCurrentLayer(state.currentLayer + 1);
        }
    });
}

function setupLayerSelector() {
    const menu = document.getElementById('layer-dropdown-menu');
    if (!menu) return;
    menu.innerHTML = '';
    for (let i = 0; i < state.numLayers; i++) {
        const item = document.createElement('div');
        item.className = 'custom-dropdown-item';
        item.dataset.layer = String(i);
        item.textContent = `Layer ${i}: ${state.layerIds[i]}`;
        item.onclick = () => {
            setCurrentLayer(i);
            menu.classList.remove('open');
        };
        menu.appendChild(item);
    }

    const prevBtn = document.getElementById('btn-layer-prev');
    const nextBtn = document.getElementById('btn-layer-next');
    if (prevBtn) prevBtn.onclick = () => setCurrentLayer(state.currentLayer - 1);
    if (nextBtn) nextBtn.onclick = () => setCurrentLayer(state.currentLayer + 1);
}

function setupBatchSelector() {
    const section = document.getElementById('batch-section');
    const menu = document.getElementById('batch-dropdown-menu');
    if (!section || !menu) return;

    if (state.numBatches <= 1) {
        section.style.display = 'none';
        return;
    }
    section.style.display = 'block';
    menu.innerHTML = '';
    for (let i = 0; i < state.numBatches; i++) {
        const item = document.createElement('div');
        item.className = 'custom-dropdown-item';
        item.dataset.batch = String(i);
        item.textContent = `Instance ${i}`;
        item.onclick = () => {
            setCurrentBatch(i);
            menu.classList.remove('open');
        };
        menu.appendChild(item);
    }

    const prevBtn = document.getElementById('btn-batch-prev');
    const nextBtn = document.getElementById('btn-batch-next');
    if (prevBtn) prevBtn.onclick = () => setCurrentBatch(state.currentBatch - 1);
    if (nextBtn) nextBtn.onclick = () => setCurrentBatch(state.currentBatch + 1);
}

function setupCustomDropdown(buttonId, menuId) {
    const button = document.getElementById(buttonId);
    const menu = document.getElementById(menuId);
    if (!button || !menu) return;
    button.onclick = (ev) => {
        ev.stopPropagation();
        menu.classList.toggle('open');
    };
    document.addEventListener('click', (ev) => {
        if (!button.contains(ev.target) && !menu.contains(ev.target)) {
            menu.classList.remove('open');
        }
    });
}

function setCurrentLayer(layer) {
    if (layer < 0 || layer >= state.numLayers || layer === state.currentLayer) return;
    state.currentLayer = layer;
    updateLayerDerivedControls();
    updateLayerDisplay();
    requestCurrentAttention();
}

function setCurrentBatch(batch) {
    if (batch < 0 || batch >= state.numBatches || batch === state.currentBatch) return;
    state.currentBatch = batch;
    updateBatchDisplay();
    requestCurrentImages();
    requestCurrentAttention();
}

function updateLayerDisplay() {
    const button = document.getElementById('layer-select');
    if (button) button.textContent = `Layer ${state.currentLayer}: ${state.layerIds[state.currentLayer] || ''}`;
    const menu = document.getElementById('layer-dropdown-menu');
    if (menu) {
        menu.querySelectorAll('.custom-dropdown-item').forEach((item, i) => {
            item.classList.toggle('selected', i === state.currentLayer);
        });
    }
    const prevBtn = document.getElementById('btn-layer-prev');
    const nextBtn = document.getElementById('btn-layer-next');
    if (prevBtn) prevBtn.disabled = state.currentLayer <= 0;
    if (nextBtn) nextBtn.disabled = state.currentLayer >= state.numLayers - 1;
}

function updateBatchDisplay() {
    const button = document.getElementById('batch-select');
    if (button) button.textContent = `Instance ${state.currentBatch}`;
    const menu = document.getElementById('batch-dropdown-menu');
    if (menu) {
        menu.querySelectorAll('.custom-dropdown-item').forEach((item, i) => {
            item.classList.toggle('selected', i === state.currentBatch);
        });
    }
    const prevBtn = document.getElementById('btn-batch-prev');
    const nextBtn = document.getElementById('btn-batch-next');
    if (prevBtn) prevBtn.disabled = state.currentBatch <= 0;
    if (nextBtn) nextBtn.disabled = state.currentBatch >= state.numBatches - 1;
}

function buildViewOptions(selectEl, views, allowAll, selected) {
    if (!selectEl) return;
    selectEl.innerHTML = '';
    for (const view of views) {
        const opt = document.createElement('option');
        opt.value = String(view);
        opt.textContent = formatViewLabel(view);
        selectEl.appendChild(opt);
    }
    if (allowAll) {
        const opt = document.createElement('option');
        opt.value = 'all';
        opt.textContent = 'all views';
        selectEl.appendChild(opt);
    }
    if (selected !== undefined) {
        selectEl.value = selected;
    }
}

function updateSourceOptions() {
    const srcSel = document.getElementById('src-view');
    const sources = getAllowedSources();
    if (!sources.length) {
        if (srcSel) {
            srcSel.innerHTML = '';
            srcSel.disabled = true;
        }
        return;
    }
    const allowAll = false;
    let selected = state.srcViewDisplay;

    if (selected === 'all') {
        selected = String(sources[0] ?? 0);
    }
    if (selected !== 'all') {
        const selNum = parseInt(selected, 10);
        if (!sources.includes(selNum)) {
            selected = String(sources[0] ?? 0);
        }
    }
    if (selected !== 'all') {
        const selNum = parseInt(selected, 10);
        if (!Number.isNaN(selNum)) setActiveSrcView(selNum);
    }
    state.srcViewDisplay = selected;
    buildViewOptions(srcSel, sources, allowAll, selected);
    if (srcSel) srcSel.disabled = sources.length <= 1;
    updateQueryInfo();
}

function updateTargetOptions() {
    const tgtSel = document.getElementById('tgt-view');
    const targets = getTargetsForCurrentSourceSelection();
    if (!targets.length) {
        if (tgtSel) {
            tgtSel.innerHTML = '';
            tgtSel.disabled = true;
        }
        return;
    }
    const allowAll = targets.length > 1;
    let selected = state.tgtViewDisplay;

    if (selected === 'all' && !allowAll) {
        selected = String(targets[0] ?? state.srcView);
    } else if (selected !== 'all') {
        const selNum = parseInt(selected, 10);
        if (!targets.includes(selNum)) {
            selected = String(targets[0] ?? state.srcView);
        }
    }

    if (selected !== 'all') {
        const selNum = parseInt(selected, 10);
        if (!Number.isNaN(selNum)) state.tgtView = selNum;
    } else if (!targets.includes(state.tgtView) && targets.length) {
        state.tgtView = targets[0];
    }
    state.tgtViewDisplay = selected;
    buildViewOptions(tgtSel, targets, allowAll, selected);
    if (tgtSel) tgtSel.disabled = targets.length <= 1;
}

function updateLayerDerivedControls() {
    const meta = state.layersMeta[state.currentLayer];
    if (!meta) return;
    updateSourceOptions();
    updateTargetOptions();
    syncTargetViewForMode();

    const headSel = document.getElementById('head');
    headSel.innerHTML = '';
    const avg = document.createElement('option');
    avg.value = 'avg';
    avg.textContent = 'avg';
    headSel.appendChild(avg);
    const std = document.createElement('option');
    std.value = 'std';
    std.textContent = 'std';
    headSel.appendChild(std);
    for (let h = 0; h < meta.num_heads; h++) {
        const opt = document.createElement('option');
        opt.value = String(h);
        opt.textContent = `head ${h}`;
        headSel.appendChild(opt);
    }
    state.head = 'avg';
    headSel.value = 'avg';
    updateHeadRowVisibility();
}

function syncTargetViewForMode() {
    const tgtSel = document.getElementById('tgt-view');
    if (!tgtSel) return;
    const targets = getTargetsForCurrentSourceSelection();
    if (!targets.length) {
        tgtSel.disabled = true;
        return;
    }
    if (state.tgtViewDisplay === 'all') {
        if (targets.length <= 1) {
            state.tgtView = targets[0] ?? state.srcView;
            state.tgtViewDisplay = String(state.tgtView);
        }
    } else if (!targets.includes(state.tgtView)) {
        state.tgtView = targets[0] ?? state.srcView;
        state.tgtViewDisplay = String(state.tgtView);
    }
    tgtSel.value = state.tgtViewDisplay;
    tgtSel.disabled = targets.length <= 1;
}

function updateHeadRowVisibility() {
    const row = document.getElementById('head-wrap-inline');
    const visHeadBtn = document.getElementById('btn-vis-head');
    const visGridBtn = document.getElementById('btn-vis-grid');
    if (!row) return;
    if (state.tgtViewDisplay === 'all' && state.visMode !== 'single') {
        state.visMode = 'single';
    }
    row.style.display = state.visMode === 'grid' ? 'none' : 'block';
    if (visGridBtn) visGridBtn.disabled = state.tgtViewDisplay === 'all';
    if (visHeadBtn) visHeadBtn.classList.toggle('active', state.visMode === 'single');
    if (visGridBtn) visGridBtn.classList.toggle('active', state.visMode === 'grid');
}

function setVisMode(mode) {
    if (mode !== 'single' && mode !== 'grid') return;
    if (mode === 'grid' && state.tgtViewDisplay === 'all') {
        mode = 'single';
    }
    state.visMode = mode;
    updateHeadRowVisibility();
    scheduleDraw();
}

function requestCurrentImages() {
    const views = state.views.length ? state.views : [0, 1];
    for (const view of views) {
        sendMessage({ cmd: 'get_image', view, batch: state.currentBatch });
    }
}

function getTargetViewsForDisplay() {
    if (state.tgtViewDisplay === 'all') {
        return getTargetsForCurrentSourceSelection();
    }
    return [state.tgtView];
}

function useSharedTargetColorbar() {
    return state.visMode === 'single' && state.tgtViewDisplay === 'all' && getTargetViewsForDisplay().length > 1;
}

function requestCurrentAttention() {
    let requested = false;
    const srcView = state.srcView;
    const selectedTargets = getTargetViewsForDisplay();
    const allowedTargets = getAllowedTargets(srcView);
    const targets = state.tgtViewDisplay === 'all'
        ? allowedTargets
        : selectedTargets.filter((tgtView) => allowedTargets.includes(tgtView));
    for (const tgtView of targets) {
        const key = cacheKeyAttn(state.currentLayer, state.currentBatch, srcView, tgtView);
        if (state.attnCache.has(key)) {
            continue;
        }
        requested = true;
        sendMessage({
            cmd: 'get_attn',
            layer: state.currentLayer,
            batch: state.currentBatch,
            src_view: srcView,
            tgt_view: tgtView,
        });
    }
    if (!requested) scheduleDraw();
}

function drawPanels() {
    syncCanvasResolution(queryCanvas);
    syncCanvasResolution(targetCanvas);
    state.queryRectsByView = drawQueryPanel();
    state.targetRectsByView = drawTargetPanel();
    drawQueryPatchGrid();
    drawQueryCursor();
    if (state.visMode === 'single') {
        drawHeatmapSingle();
    } else {
        drawHeatmapGrid();
    }
}

function syncCanvasResolution(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const targetW = Math.max(1, Math.round(rect.width * dpr));
    const targetH = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
    }
}

function computeTileRects(count, width, height) {
    if (count <= 0) return [];
    const cols = Math.ceil(Math.sqrt(count));
    const rows = Math.ceil(count / cols);
    const tileW = width / cols;
    const tileH = height / rows;
    const rects = [];
    for (let i = 0; i < count; i++) {
        const row = Math.floor(i / cols);
        const col = i % cols;
        rects.push({
            x: col * tileW,
            y: row * tileH,
            w: tileW,
            h: tileH,
        });
    }
    return rects;
}

function drawImageIntoRect(ctx, view, rect) {
    const img = state.imageCache.get(cacheKeyImage(view, state.currentBatch));
    ctx.fillStyle = 'rgba(0,0,0,0.35)';
    ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
    if (!img) {
        return rect;
    }
    const rgba = new Uint8ClampedArray(img.W * img.H * 4);
    for (let i = 0, j = 0; i < img.data.length; i += 3, j += 4) {
        rgba[j] = img.data[i];
        rgba[j + 1] = img.data[i + 1];
        rgba[j + 2] = img.data[i + 2];
        rgba[j + 3] = 255;
    }
    const imageData = new ImageData(rgba, img.W, img.H);
    const off = document.createElement('canvas');
    off.width = img.W;
    off.height = img.H;
    off.getContext('2d').putImageData(imageData, 0, 0);
    const scale = Math.min(rect.w / img.W, rect.h / img.H);
    const drawW = img.W * scale;
    const drawH = img.H * scale;
    const drawX = rect.x + (rect.w - drawW) * 0.5;
    const drawY = rect.y + (rect.h - drawH) * 0.5;
    ctx.drawImage(off, drawX, drawY, drawW, drawH);
    return { x: drawX, y: drawY, w: drawW, h: drawH };
}

function drawQueryPanel() {
    queryCtx.clearRect(0, 0, queryCanvas.width, queryCanvas.height);
    const rects = new Map();
    const views = [state.srcView];
    const tiles = computeTileRects(views.length, queryCanvas.width, queryCanvas.height);
    views.forEach((view, idx) => {
        const drawRect = drawImageIntoRect(queryCtx, view, tiles[idx]);
        rects.set(view, drawRect);
    });
    state.queryDrawRect = rects.get(state.srcView) || { x: 0, y: 0, w: queryCanvas.width, h: queryCanvas.height };
    return rects;
}

function drawTargetPanel() {
    targetCtx.clearRect(0, 0, targetCanvas.width, targetCanvas.height);
    const rects = new Map();
    const tileRects = new Map();
    state.targetSharedColorbarRect = null;
    if (state.visMode === 'grid' && state.tgtViewDisplay !== 'all') {
        state.targetDrawRect = { x: 0, y: 0, w: targetCanvas.width, h: targetCanvas.height };
        rects.set(state.tgtView, state.targetDrawRect);
        tileRects.set(state.tgtView, state.targetDrawRect);
        state.targetTileRectsByView = tileRects;
        return rects;
    }
    const targets = state.tgtViewDisplay === 'all' ? getTargetViewsForDisplay() : [state.tgtView];
    const sharedColorbar = useSharedTargetColorbar();
    let mapPanelRect = { x: 0, y: 0, w: targetCanvas.width, h: targetCanvas.height };
    let sharedBarW = 0;
    let sharedBarGap = 0;

    if (sharedColorbar) {
        sharedBarGap = 10;
        sharedBarW = Math.max(14, Math.min(22, targetCanvas.width * 0.03));
        mapPanelRect = {
            x: 0,
            y: 0,
            w: Math.max(8, targetCanvas.width - sharedBarW - sharedBarGap),
            h: targetCanvas.height,
        };
    }

    const tiles = computeTileRects(targets.length, mapPanelRect.w, mapPanelRect.h);
    const cbFontPx = 14;
    targets.forEach((view, idx) => {
        const tile = tiles[idx];
        const tileRect = {
            x: mapPanelRect.x + tile.x,
            y: mapPanelRect.y + tile.y,
            w: tile.w,
            h: tile.h,
        };
        let drawRect;
        if (sharedColorbar) {
            drawRect = drawImageIntoRect(targetCtx, view, tileRect);
        } else {
            const { mapRect } = splitTileRectForColorbar(tileRect, {
                barFrac: 0.065,
                minBarW: 12,
                maxBarW: 20,
                vPad: cbFontPx + 4,
            });
            drawRect = drawImageIntoRect(targetCtx, view, mapRect);
        }
        rects.set(view, drawRect);
        tileRects.set(view, tileRect);
    });

    if (sharedColorbar && rects.size > 0) {
        let minY = Infinity;
        let maxY = -Infinity;
        for (const [view, rect] of rects.entries()) {
            if (!state.imageCache.has(cacheKeyImage(view, state.currentBatch))) {
                continue;
            }
            minY = Math.min(minY, rect.y);
            maxY = Math.max(maxY, rect.y + rect.h);
        }
        if (Number.isFinite(minY) && Number.isFinite(maxY) && maxY > minY) {
            state.targetSharedColorbarRect = {
                x: mapPanelRect.w + sharedBarGap,
                y: minY,
                w: sharedBarW,
                h: Math.max(8, maxY - minY),
            };
        }
    }

    state.targetTileRectsByView = tileRects;
    state.targetDrawRect = rects.get(state.tgtView) || { x: 0, y: 0, w: targetCanvas.width, h: targetCanvas.height };
    return rects;
}

function drawQueryCursor() {
    if (state.tokenW <= 0 || state.tokenH <= 0) return;
    const rects = state.queryRectsByView.size ? state.queryRectsByView : new Map([[state.srcView, state.queryDrawRect]]);
    for (const [view, rect] of rects.entries()) {
        const q = getQueryForView(view);
        const cw = rect.w / state.tokenW;
        const ch = rect.h / state.tokenH;
        queryCtx.fillStyle = 'rgba(255, 214, 10, 0.24)';
        queryCtx.fillRect(rect.x + q.x * cw, rect.y + q.y * ch, cw, ch);
        queryCtx.strokeStyle = view === state.srcView ? '#ffd60a' : 'rgba(255, 214, 10, 0.55)';
        queryCtx.lineWidth = view === state.srcView ? 3 : 2;
        queryCtx.strokeRect(rect.x + q.x * cw, rect.y + q.y * ch, cw, ch);
        queryCtx.strokeStyle = '#ffffff';
        queryCtx.lineWidth = 1.1;
        queryCtx.strokeRect(
            rect.x + q.x * cw + 1.5,
            rect.y + q.y * ch + 1.5,
            Math.max(1, cw - 3),
            Math.max(1, ch - 3)
        );
    }
    const activeRect = rects.get(state.srcView);
    if (activeRect) {
        queryCtx.strokeStyle = '#22d3ee';
        queryCtx.lineWidth = 2;
        queryCtx.strokeRect(activeRect.x + 1, activeRect.y + 1, activeRect.w - 2, activeRect.h - 2);
    }
}

function drawQueryPatchGrid() {
    if (state.tokenW <= 0 || state.tokenH <= 0) return;
    const rects = state.queryRectsByView.size ? state.queryRectsByView : new Map([[state.srcView, state.queryDrawRect]]);
    for (const rect of rects.values()) {
        const cw = rect.w / state.tokenW;
        const ch = rect.h / state.tokenH;
        const x0 = rect.x;
        const y0 = rect.y;
        queryCtx.save();
        queryCtx.strokeStyle = 'rgba(255,255,255,0.25)';
        queryCtx.lineWidth = 1;
        for (let x = 1; x < state.tokenW; x++) {
            const px = x0 + x * cw;
            queryCtx.beginPath();
            queryCtx.moveTo(px, y0);
            queryCtx.lineTo(px, y0 + rect.h);
            queryCtx.stroke();
        }
        for (let y = 1; y < state.tokenH; y++) {
            const py = y0 + y * ch;
            queryCtx.beginPath();
            queryCtx.moveTo(x0, py);
            queryCtx.lineTo(x0 + rect.w, py);
            queryCtx.stroke();
        }
        queryCtx.restore();
    }
}

function getAttentionEntry(srcView, tgtView) {
    const key = cacheKeyAttn(state.currentLayer, state.currentBatch, srcView, tgtView);
    return state.attnCache.get(key);
}

function computeHeadValues(entry, q, head) {
    const values = new Float32Array(entry.K);
    if (head === 'avg') {
        for (let h = 0; h < entry.numHeads; h++) {
            const base = (h * entry.Q + q) * entry.K;
            for (let k = 0; k < entry.K; k++) values[k] += entry.data[base + k];
        }
        for (let k = 0; k < entry.K; k++) values[k] /= entry.numHeads;
    } else if (head === 'std') {
        return computeStdValues(entry, q);
    } else {
        const headIdx = parseInt(head, 10);
        if (Number.isNaN(headIdx) || headIdx < 0 || headIdx >= entry.numHeads) {
            return values;
        }
        const base = (headIdx * entry.Q + q) * entry.K;
        for (let k = 0; k < entry.K; k++) values[k] = entry.data[base + k];
    }
    return values;
}

function drawHeatmapValues(ctx, width, height, tokenW, tokenH, values, alpha = 0.58, range = null) {
    let minV = range ? range.minV : Infinity;
    let maxV = range ? range.maxV : -Infinity;
    if (!range) {
        for (let k = 0; k < values.length; k++) {
            const v = values[k];
            if (v < minV) minV = v;
            if (v > maxV) maxV = v;
        }
    }
    const denom = Math.max(1e-8, maxV - minV);
    const cw = width / tokenW;
    const ch = height / tokenH;
    for (let ky = 0; ky < tokenH; ky++) {
        for (let kx = 0; kx < tokenW; kx++) {
            const k = ky * tokenW + kx;
            const t = (values[k] - minV) / denom;
            const { r, g, b, a } = managuaColor(t, alpha);
            ctx.fillStyle = `rgba(${r},${g},${b},${a})`;
            ctx.fillRect(kx * cw, ky * ch, cw, ch);
        }
    }
    return { minV, maxV };
}

function drawHeatmapSingle() {
    if (state.tokenW <= 0 || state.tokenH <= 0) return;
    const entries = [];
    const srcView = state.srcView;
    const qv = getQueryForView(srcView);
    const q = qv.y * state.tokenW + qv.x;
    if (q < 0) return;
    const selectedTargets = getTargetViewsForDisplay();
    const allowedTargets = getAllowedTargets(srcView);
    const targets = state.tgtViewDisplay === 'all'
        ? allowedTargets
        : selectedTargets.filter((tgtView) => allowedTargets.includes(tgtView));
    for (const tgtView of targets) {
        const entry = getAttentionEntry(srcView, tgtView);
        if (!entry || q >= entry.Q) continue;
        const values = computeHeadValues(entry, q, state.head);
        entries.push({ tgtView, values, range: getMinMax(values) });
    }
    if (!entries.length) return;

    const sharedColorbar = useSharedTargetColorbar() && entries.length > 1;
    let sharedRange = null;
    if (sharedColorbar) {
        let minV = Infinity;
        let maxV = -Infinity;
        for (const item of entries) {
            if (item.range.minV < minV) minV = item.range.minV;
            if (item.range.maxV > maxV) maxV = item.range.maxV;
        }
        sharedRange = { minV, maxV };
    }

    for (const item of entries) {
        const tileRect = state.targetTileRectsByView.get(item.tgtView) || state.targetDrawRect;
        const rect = state.targetRectsByView.get(item.tgtView) || tileRect;
        const range = sharedRange || item.range;
        targetCtx.save();
        targetCtx.translate(rect.x, rect.y);
        drawHeatmapValues(
            targetCtx,
            rect.w,
            rect.h,
            state.tokenW,
            state.tokenH,
            item.values,
            0.58,
            range
        );
        targetCtx.restore();
        if (!sharedColorbar) {
            const cbFontPx = 14;
            const barRect = fitBarToImageRect(tileRect, rect, {
                barFrac: 0.065,
                minBarW: 12,
                maxBarW: 20,
                gap: 6,
            });
            drawLocalColorbar(
                targetCtx,
                barRect,
                item.range.minV,
                item.range.maxV,
                cbFontPx
            );
        }
    }

    if (sharedColorbar && sharedRange && state.targetSharedColorbarRect) {
        drawLocalColorbar(
            targetCtx,
            state.targetSharedColorbarRect,
            sharedRange.minV,
            sharedRange.maxV,
            14
        );
    }
}

function drawHeatmapGrid() {
    const entry = getAttentionEntry(state.srcView, state.tgtView);
    if (!entry || state.tokenW <= 0 || state.tokenH <= 0) return;
    const q = state.queryY * state.tokenW + state.queryX;
    if (q < 0 || q >= entry.Q) return;

    const totalTiles = entry.numHeads + 2; // avg + std + heads
    const cols = Math.ceil(Math.sqrt(totalTiles));
    const rows = Math.ceil(totalTiles / cols);
    const tileW = targetCanvas.width / cols;
    const tileH = targetCanvas.height / rows;

    const img = state.imageCache.get(cacheKeyImage(state.tgtView, state.currentBatch));
    let off = null;
    if (img) {
        const rgba = new Uint8ClampedArray(img.W * img.H * 4);
        for (let i = 0, j = 0; i < img.data.length; i += 3, j += 4) {
            rgba[j] = img.data[i];
            rgba[j + 1] = img.data[i + 1];
            rgba[j + 2] = img.data[i + 2];
            rgba[j + 3] = 255;
        }
        const imageData = new ImageData(rgba, img.W, img.H);
        off = document.createElement('canvas');
        off.width = img.W;
        off.height = img.H;
        off.getContext('2d').putImageData(imageData, 0, 0);
    }

    const avgValues = computeHeadValues(entry, q, 'avg');
    const stdValues = computeStdValues(entry, q);

    const tiles = [];
    for (let h = 0; h < entry.numHeads; h++) {
        tiles.push({ label: `h${h}`, values: computeHeadValues(entry, q, String(h)) });
    }
    tiles.push({ label: 'avg', values: avgValues });
    tiles.push({ label: 'std', values: stdValues });

    for (let i = 0; i < tiles.length; i++) {
        const row = Math.floor(i / cols);
        const col = i % cols;
        const x0 = col * tileW;
        const y0 = row * tileH;
        const labelH = 16;
        const cbFontPx = 11;
        const tileRect = { x: x0, y: y0 + labelH, w: tileW, h: Math.max(1, tileH - labelH) };
        const { mapRect } = splitTileRectForColorbar(tileRect, {
            barFrac: 0.065,
            minBarW: 12,
            maxBarW: 18,
            vPad: cbFontPx + 4,
        });

        targetCtx.save();
        targetCtx.beginPath();
        targetCtx.rect(x0, y0, tileW, tileH);
        targetCtx.clip();

        targetCtx.fillStyle = 'rgba(5,6,10,1)';
        targetCtx.fillRect(x0, y0, tileW, tileH);
        const mapRectDraw = drawOffscreenImageIntoRect(targetCtx, off, mapRect, 0.45);
        const barRect = fitBarToImageRect(tileRect, mapRectDraw, {
            barFrac: 0.065,
            minBarW: 12,
            maxBarW: 18,
            gap: 6,
        });
        targetCtx.translate(mapRectDraw.x, mapRectDraw.y);
        drawHeatmapValues(
            targetCtx,
            mapRectDraw.w,
            mapRectDraw.h,
            state.tokenW,
            state.tokenH,
            tiles[i].values,
            0.62
        );

        targetCtx.restore();

        targetCtx.fillStyle = '#ffffff';
        targetCtx.font = '12px monospace';
        targetCtx.textAlign = 'center';
        targetCtx.fillText(tiles[i].label, x0 + tileW * 0.5, y0 + 12);
        targetCtx.textAlign = 'left';

        targetCtx.strokeStyle = 'rgba(255,255,255,0.22)';
        targetCtx.lineWidth = 1;
        targetCtx.strokeRect(x0, y0, tileW, tileH);
        const range = getMinMax(tiles[i].values);
        drawLocalColorbar(targetCtx, barRect, range.minV, range.maxV, cbFontPx);
    }
}

function getMinMax(values) {
    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < values.length; i++) {
        const v = values[i];
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
    }
    return { minV, maxV };
}

function computeStdValues(entry, q) {
    const std = new Float32Array(entry.K);
    const mean = new Float32Array(entry.K);

    for (let h = 0; h < entry.numHeads; h++) {
        const base = (h * entry.Q + q) * entry.K;
        for (let k = 0; k < entry.K; k++) {
            mean[k] += entry.data[base + k];
        }
    }
    for (let k = 0; k < entry.K; k++) {
        mean[k] /= entry.numHeads;
    }
    for (let h = 0; h < entry.numHeads; h++) {
        const base = (h * entry.Q + q) * entry.K;
        for (let k = 0; k < entry.K; k++) {
            const d = entry.data[base + k] - mean[k];
            std[k] += d * d;
        }
    }
    for (let k = 0; k < entry.K; k++) {
        std[k] = Math.sqrt(std[k] / entry.numHeads);
    }
    return std;
}

function managuaColor(t, alpha) {
    // Linear interpolation between the two closest colormap stops.
    const x = Math.max(0, Math.min(1, t)) * (MANAGUA.length - 1);
    const i = Math.min(Math.floor(x), MANAGUA.length - 2);
    const f = x - i;
    const [r, g, b] = [0, 1, 2].map((k) =>
        Math.round(MANAGUA[i][k] * (1 - f) + MANAGUA[i + 1][k] * f)
    );
    return { r, g, b, a: alpha };
}

function drawOffscreenImageIntoRect(ctx, off, rect, alpha = 1.0) {
    if (!off || off.width <= 0 || off.height <= 0) {
        return { x: rect.x, y: rect.y, w: rect.w, h: rect.h };
    }
    const scale = Math.min(rect.w / off.width, rect.h / off.height);
    const drawW = off.width * scale;
    const drawH = off.height * scale;
    const drawX = rect.x + (rect.w - drawW) * 0.5;
    const drawY = rect.y + (rect.h - drawH) * 0.5;
    if (alpha < 1.0) ctx.globalAlpha = alpha;
    ctx.drawImage(off, drawX, drawY, drawW, drawH);
    if (alpha < 1.0) ctx.globalAlpha = 1.0;
    return { x: drawX, y: drawY, w: drawW, h: drawH };
}

function drawLocalColorbar(ctx, barRect, minV, maxV, fontPx = 10) {
    const grad = ctx.createLinearGradient(0, barRect.y + barRect.h, 0, barRect.y);
    for (let i = 0; i <= 100; i++) {
        const t = i / 100;
        const c = managuaColor(t, 1.0);
        grad.addColorStop(t, `rgb(${c.r},${c.g},${c.b})`);
    }
    ctx.fillStyle = 'rgba(0,0,0,0.55)';
    ctx.fillRect(barRect.x - 2, barRect.y - 2, barRect.w + 4, barRect.h + 4);
    ctx.fillStyle = grad;
    ctx.fillRect(barRect.x, barRect.y, barRect.w, barRect.h);
    ctx.strokeStyle = 'rgba(255,255,255,0.35)';
    ctx.lineWidth = 1;
    ctx.strokeRect(barRect.x, barRect.y, barRect.w, barRect.h);

    ctx.fillStyle = '#d4d4d8';
    ctx.font = `${fontPx}px monospace`;
    ctx.textAlign = 'right';
    const textX = barRect.x + barRect.w;
    const topY = barRect.y - 2;
    const botY = barRect.y + barRect.h + 2;
    ctx.textBaseline = 'bottom';
    ctx.fillText(`${Number.isFinite(maxV) ? maxV.toFixed(3) : 'nan'}`, textX, topY);
    ctx.textBaseline = 'top';
    ctx.fillText(`${Number.isFinite(minV) ? minV.toFixed(3) : 'nan'}`, textX, botY);
    ctx.textBaseline = 'alphabetic';
    ctx.textAlign = 'left';
}

function splitTileRectForColorbar(tileRect, opts = {}) {
    const pad = opts.pad ?? 6;
    const barFrac = opts.barFrac ?? 0.06;
    const minBarW = opts.minBarW ?? 10;
    const maxBarW = opts.maxBarW ?? 16;
    const vPad = opts.vPad ?? 0;
    const barW = Math.max(minBarW, Math.min(maxBarW, tileRect.w * barFrac));
    const mapW = Math.max(8, tileRect.w - barW - pad);
    const mapH = Math.max(8, tileRect.h - 2 * vPad);
    const mapRect = { x: tileRect.x, y: tileRect.y + vPad, w: mapW, h: mapH };
    const barRect = {
        x: tileRect.x + mapW + pad,
        y: mapRect.y,
        w: barW,
        h: mapRect.h,
    };
    return { mapRect, barRect };
}

function fitBarToImageRect(tileRect, imageRect, opts = {}) {
    const gap = opts.gap ?? 6;
    const barFrac = opts.barFrac ?? 0.06;
    const minBarW = opts.minBarW ?? 10;
    const maxBarW = opts.maxBarW ?? 16;
    const barW = Math.max(minBarW, Math.min(maxBarW, tileRect.w * barFrac));
    const desiredX = imageRect.x + imageRect.w + gap;
    const maxX = tileRect.x + tileRect.w - barW;
    return {
        x: Math.max(tileRect.x, Math.min(desiredX, maxX)),
        y: imageRect.y,
        w: barW,
        h: imageRect.h,
    };
}

function decodeFloat16Array(uint16) {
    const out = new Float32Array(uint16.length);
    for (let i = 0; i < uint16.length; i++) out[i] = f16ToF32(uint16[i]);
    return out;
}

function f16ToF32(h) {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7C00) >> 10;
    const f = h & 0x03FF;
    if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / Math.pow(2, 10));
    if (e === 0x1F) return f ? NaN : ((s ? -1 : 1) * Infinity);
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / Math.pow(2, 10));
}

connectWebSocket();
window.addEventListener('resize', () => scheduleDraw(true));
