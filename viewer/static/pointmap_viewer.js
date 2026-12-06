/**
 * Pointmap Probe Viewer - Three.js WebSocket Point Cloud Viewer
 * 
 * Connects to the FastAPI server and renders probe predictions
 * as interactive 3D point clouds with RGB texture from input images.
 */

import * as THREE from 'three';
import { TrackballControls } from 'three/addons/controls/TrackballControls.js';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';

// Fixed frustum shape (in local camera space, scaled by depth)
const FRUSTUM_HALF_WIDTH = 0.5;
const FRUSTUM_HALF_HEIGHT = 0.375;
// View colors of the project page: view 1 (reference) blue, view 2 yellow.
const VIEW1_TINT_RGB = [79 / 255, 111 / 255, 168 / 255];
const VIEW2_TINT_RGB = [227 / 255, 161 / 255, 36 / 255];
const VIEW1_CAMERA_COLOR = 0x4f6fa8;
const VIEW2_CAMERA_COLOR = 0xe3a124;

// ============================================================================
// State
// ============================================================================
const state = {
    // WebSocket
    ws: null,
    connected: false,
    
    // Metadata
    numLayers: 0,
    layerIds: [],
    layerMeta: [],
    numBatches: 1,
    defaultBatch: 0,
    H: 0,
    W: 0,
    N: 0,
    hasColors: false,
    hasGT: false,
    hasGTCameras: false,
    hasCorrespondences: false,
    hasProcrustesAlignment: false,
    alignProcrustes: false,
    hasErrorCurves: false,
    errorCurves: null,
    errorCurvesByMode: { raw: null, procrustes: null },
    errorCurveIndexByLayer: new Map(),
    errorCurvesRequested: new Set(),
    errorCurvesReady: new Set(),
    
    // Current layer
    currentLayer: 0,
    currentBatch: 0,
    
    // Playback
    playing: false,
    playInterval: null,
    playSpeed: 2000, // ms between layers (slower: 2 seconds)
    
    // Pending binary payload descriptors in WebSocket frame order.
    pendingBinaryQueue: [],
    
    // RGB colors from images (stored once, reused for all layers)
    rgbColorsView0: [], // Array of Float32Array by batch
    rgbColorsView1: [],
    rgbColorsUint8View0: [], // Raw RGB bytes for frustum image planes
    rgbColorsUint8View1: [],
    colorsLoaded: { view0: new Set(), view1: new Set() },
    
    // GT point clouds
    gtView0: [],
    gtView1: [],
    gtLoaded: { view0: new Set(), view1: new Set() },
    gtCamerasView0: [],
    gtCamerasView1: [],
    cameraScaleRefByBatch: [],
    corresMaskView0: [],
    corresMaskView1: [],
    corresMaskLoaded: { view0: new Set(), view1: new Set() },
    corresMode: 'all',
    showStereoPoints: true,
    showMonocularPoints: true,
    
    // Visibility
    showView1: true,
    showView2: true,
    showGTView1: true,
    showGTView2: true,
    showCameras: true,
    commandsVisible: true,
    shuttingDown: false,
    isDayMode: false,
    
    // Camera initialized flag
    cameraInitialized: false,
};

// ============================================================================
// Three.js setup
// ============================================================================
let scene, camera, renderer, controls;
let pointsView1, pointsView2, pointsGT1, pointsGT2;
let cameraMeshGT1, cameraMeshGT2;
let positionArrayView1, positionArrayView2, positionArrayGT1, positionArrayGT2;
let colorArrayView1, colorArrayView2, colorArrayGT1, colorArrayGT2;
let rawPositionArrayView1, rawPositionArrayView2, rawPositionArrayGT1, rawPositionArrayGT2;

function initThree() {
    const container = document.getElementById('canvas-container');
    
    // Scene
    scene = new THREE.Scene();
    
    // Camera
    camera = new THREE.PerspectiveCamera(
        60,
        window.innerWidth / window.innerHeight,
        0.01,
        1000
    );
    camera.position.set(0, 0, 5);
    
    // Renderer
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0xffffff, 1);
    container.appendChild(renderer.domElement);
    
    // Controls - using TrackballControls to avoid gimbal lock
    controls = new TrackballControls(camera, renderer.domElement);
    controls.rotateSpeed = 2.0;
    controls.zoomSpeed = 1.2;
    controls.panSpeed = 0.8;
    controls.dynamicDampingFactor = 0.15;
    controls.minDistance = 0.1;
    controls.maxDistance = 100;
    
    // TrackballControls allows full 360° rotation without any gimbal lock
    controls.noRotate = false;
    controls.noZoom = false;
    controls.noPan = false;
    controls.staticMoving = false;

    // GT camera pose overlays (same colors as corresponding views)
    cameraMeshGT1 = makeCameraPyramid(VIEW1_CAMERA_COLOR);
    cameraMeshGT2 = makeCameraPyramid(VIEW2_CAMERA_COLOR);
    
    // Handle resize
    window.addEventListener('resize', onWindowResize);
    
    // Start render loop
    animate();
    applyThemeMode(state.isDayMode);
}

function applyThemeMode(isDayMode) {
    state.isDayMode = Boolean(isDayMode);
    document.body.classList.toggle('day-mode', state.isDayMode);
    const themeBtn = document.getElementById('btn-theme-mode');
    const themeIcon = themeBtn?.querySelector('.theme-icon');
    if (themeBtn) {
        const nextMode = state.isDayMode ? 'night' : 'day';
        themeBtn.setAttribute('aria-label', `Switch to ${nextMode} mode`);
        themeBtn.setAttribute('title', `Switch to ${nextMode} mode`);
    }
    if (themeIcon) {
        themeIcon.textContent = state.isDayMode ? '☀' : '☾';
    }
    const themeStyles = getComputedStyle(document.body);
    const canvasBg = themeStyles.getPropertyValue('--bg-canvas-solid').trim() || '#ffffff';
    if (renderer) {
        renderer.setClearColor(canvasBg, 1);
    }
    renderErrorChart();
}

function formatLayerTitle(layerIndex) {
    const meta = state.layerMeta?.[layerIndex];
    if (meta?.title) return meta.title;
    const layerId = state.layerIds?.[layerIndex];
    if (!layerId) return `Layer ${layerIndex}`;
    return layerId
        .split('_')
        .map((token) => token ? token[0].toUpperCase() + token.slice(1) : token)
        .join(' ');
}

function createPointClouds(N) {
    // Pre-allocate arrays
    positionArrayView1 = new Float32Array(N * 3);
    positionArrayView2 = new Float32Array(N * 3);
    positionArrayGT1 = new Float32Array(N * 3);
    positionArrayGT2 = new Float32Array(N * 3);
    rawPositionArrayView1 = new Float32Array(N * 3);
    rawPositionArrayView2 = new Float32Array(N * 3);
    rawPositionArrayGT1 = new Float32Array(N * 3);
    rawPositionArrayGT2 = new Float32Array(N * 3);
    colorArrayView1 = new Float32Array(N * 3);
    colorArrayView2 = new Float32Array(N * 3);
    colorArrayGT1 = new Float32Array(N * 3);
    colorArrayGT2 = new Float32Array(N * 3);
    
    // Initialize colors to gray (will be replaced by RGB from images)
    for (let i = 0; i < N; i++) {
        colorArrayView1[i * 3] = 0.5;
        colorArrayView1[i * 3 + 1] = 0.5;
        colorArrayView1[i * 3 + 2] = 0.5;
        
        colorArrayView2[i * 3] = 0.5;
        colorArrayView2[i * 3 + 1] = 0.5;
        colorArrayView2[i * 3 + 2] = 0.5;
        
        // GT uses white color by default
        colorArrayGT1[i * 3] = 1.0;
        colorArrayGT1[i * 3 + 1] = 1.0;
        colorArrayGT1[i * 3 + 2] = 1.0;
        
        colorArrayGT2[i * 3] = 1.0;
        colorArrayGT2[i * 3 + 1] = 1.0;
        colorArrayGT2[i * 3 + 2] = 1.0;
    }
    
    // Shader for flat circular points (discs) - no shading, just clean circles
    const vertexShader = `
        attribute vec3 color;
        varying vec3 vColor;
        uniform float size;
        void main() {
            vColor = color;
            vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
            gl_PointSize = size;
            gl_Position = projectionMatrix * mvPosition;
        }
    `;
    
    const fragmentShader = `
        varying vec3 vColor;
        void main() {
            vec2 center = gl_PointCoord - vec2(0.5);
            if (length(center) > 0.5) discard;
            gl_FragColor = vec4(vColor, 1.0);
        }
    `;
    
    // View 1 points
    const geometry1 = new THREE.BufferGeometry();
    geometry1.setAttribute('position', new THREE.BufferAttribute(positionArrayView1, 3));
    geometry1.setAttribute('color', new THREE.BufferAttribute(colorArrayView1, 3));
    
    const material1 = new THREE.ShaderMaterial({
        uniforms: { size: { value: 3.0 } },
        vertexShader: vertexShader,
        fragmentShader: fragmentShader,
        transparent: true,
    });
    
    pointsView1 = new THREE.Points(geometry1, material1);
    scene.add(pointsView1);
    
    // View 2 points
    const geometry2 = new THREE.BufferGeometry();
    geometry2.setAttribute('position', new THREE.BufferAttribute(positionArrayView2, 3));
    geometry2.setAttribute('color', new THREE.BufferAttribute(colorArrayView2, 3));
    
    const material2 = new THREE.ShaderMaterial({
        uniforms: { size: { value: 3.0 } },
        vertexShader: vertexShader,
        fragmentShader: fragmentShader,
        transparent: true,
    });
    
    pointsView2 = new THREE.Points(geometry2, material2);
    scene.add(pointsView2);
    
    // GT View 1 points (initially hidden)
    const geometryGT1 = new THREE.BufferGeometry();
    geometryGT1.setAttribute('position', new THREE.BufferAttribute(positionArrayGT1, 3));
    geometryGT1.setAttribute('color', new THREE.BufferAttribute(colorArrayGT1, 3));
    
    const materialGT1 = new THREE.ShaderMaterial({
        uniforms: { size: { value: 4.0 } }, // Slightly larger for GT
        vertexShader: vertexShader,
        fragmentShader: fragmentShader,
        transparent: true,
    });
    
    pointsGT1 = new THREE.Points(geometryGT1, materialGT1);
    pointsGT1.visible = false;
    scene.add(pointsGT1);
    
    // GT View 2 points (initially hidden)
    const geometryGT2 = new THREE.BufferGeometry();
    geometryGT2.setAttribute('position', new THREE.BufferAttribute(positionArrayGT2, 3));
    geometryGT2.setAttribute('color', new THREE.BufferAttribute(colorArrayGT2, 3));
    
    const materialGT2 = new THREE.ShaderMaterial({
        uniforms: { size: { value: 4.0 } }, // Slightly larger for GT
        vertexShader: vertexShader,
        fragmentShader: fragmentShader,
        transparent: true,
    });
    
    pointsGT2 = new THREE.Points(geometryGT2, materialGT2);
    pointsGT2.visible = false;
    scene.add(pointsGT2);
}

function makeCameraPyramid(colorHex) {
    // 4-sided camera-frustum pyramid in camera-local frame: apex at camera center, base in +Z.
    const frustumDepth = 1.35;
    const edgePositions = [
        0, 0, 0,  -0.5, -0.375, frustumDepth,
        0, 0, 0,   0.5, -0.375, frustumDepth,
        0, 0, 0,   0.5,  0.375, frustumDepth,
        0, 0, 0,  -0.5,  0.375, frustumDepth,
       -0.5, -0.375, frustumDepth,  0.5, -0.375, frustumDepth,
        0.5, -0.375, frustumDepth,  0.5,  0.375, frustumDepth,
        0.5,  0.375, frustumDepth, -0.5,  0.375, frustumDepth,
       -0.5,  0.375, frustumDepth, -0.5, -0.375, frustumDepth,
    ];
    const edgeGeometry = new LineGeometry();
    edgeGeometry.setPositions(edgePositions);
    const edgeMaterial = new LineMaterial({
        color: colorHex,
        linewidth: 2.8,
        depthTest: true,
        depthWrite: true,
    });
    edgeMaterial.resolution.set(window.innerWidth, window.innerHeight);
    const edgeLines = new Line2(edgeGeometry, edgeMaterial);

    // Image plane (unit size, then scaled from intrinsics).
    const imageGeometry = new THREE.PlaneGeometry(1.0, 1.0);
    const imageMaterial = new THREE.MeshBasicMaterial({
        color: 0xffffff,
        transparent: false,
        opacity: 1.0,
        side: THREE.DoubleSide,
        depthTest: true,
        depthWrite: true,
        toneMapped: false,
        blending: THREE.NoBlending,
    });
    const imagePlane = new THREE.Mesh(imageGeometry, imageMaterial);
    imagePlane.position.set(0, 0, frustumDepth);
    imagePlane.scale.set(1.0, 0.75, 1.0);
    imagePlane.renderOrder = 10;
    imagePlane.visible = false;

    const group = new THREE.Group();
    group.add(edgeLines);
    group.add(imagePlane);
    group.userData.edgeGeometry = edgeGeometry;
    group.userData.edgeMaterial = edgeMaterial;
    group.userData.imageMaterial = imageMaterial;
    group.userData.imagePlane = imagePlane;
    group.userData.frustumDepth = frustumDepth;
    group.userData.texture = null;
    group.visible = false;
    scene.add(group);
    return group;
}

function getFrustumDims(cameraInfo, depth = 1.0) {
    void cameraInfo;
    return { halfW: FRUSTUM_HALF_WIDTH * depth, halfH: FRUSTUM_HALF_HEIGHT * depth, depth };
}

function updateFrustumShape(mesh, cameraInfo) {
    if (!mesh || !mesh.userData?.edgeGeometry || !mesh.userData?.imagePlane) return;

    const depth = mesh.userData.frustumDepth ?? 1.0;
    const { halfW, halfH } = getFrustumDims(cameraInfo, depth);
    const z = depth;
    const edgePositions = [
        0, 0, 0,  -halfW, -halfH, z,
        0, 0, 0,   halfW, -halfH, z,
        0, 0, 0,   halfW,  halfH, z,
        0, 0, 0,  -halfW,  halfH, z,
       -halfW, -halfH, z,  halfW, -halfH, z,
        halfW, -halfH, z,  halfW,  halfH, z,
        halfW,  halfH, z, -halfW,  halfH, z,
       -halfW,  halfH, z, -halfW, -halfH, z,
    ];
    mesh.userData.edgeGeometry.setPositions(edgePositions);

    const imagePlane = mesh.userData.imagePlane;
    imagePlane.position.set(0, 0, z);
    imagePlane.scale.set(2 * halfW, 2 * halfH, 1.0);
}

function setFrustumTextureFromRGB(mesh, rgbUint8) {
    if (!mesh || !mesh.userData?.imageMaterial || !mesh.userData?.imagePlane) return;
    const imageMaterial = mesh.userData.imageMaterial;
    const imagePlane = mesh.userData.imagePlane;

    if (!rgbUint8 || state.W <= 0 || state.H <= 0) {
        imagePlane.visible = false;
        return;
    }
    const expected = state.W * state.H * 3;
    if (rgbUint8.length !== expected) {
        console.warn(`[Viewer] Unexpected RGB length for frustum image: got=${rgbUint8.length}, expected=${expected}`);
        imagePlane.visible = false;
        return;
    }

    // Use CanvasTexture for robust browser compatibility.
    let canvas = mesh.userData.imageCanvas;
    let ctx = mesh.userData.imageCtx;
    if (!canvas || !ctx || canvas.width !== state.W || canvas.height !== state.H) {
        canvas = document.createElement('canvas');
        canvas.width = state.W;
        canvas.height = state.H;
        ctx = canvas.getContext('2d', { willReadFrequently: false });
        mesh.userData.imageCanvas = canvas;
        mesh.userData.imageCtx = ctx;
    }

    const rgba = new Uint8ClampedArray(state.W * state.H * 4);
    for (let i = 0, j = 0; i < rgbUint8.length; i += 3, j += 4) {
        rgba[j] = rgbUint8[i];
        rgba[j + 1] = rgbUint8[i + 1];
        rgba[j + 2] = rgbUint8[i + 2];
        rgba[j + 3] = 255;
    }
    const imageData = ctx.createImageData(state.W, state.H);
    imageData.data.set(rgba);
    ctx.putImageData(imageData, 0, 0);

    if (mesh.userData.texture) {
        mesh.userData.texture.dispose();
    }
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.flipY = true;
    // Keep camera-plane image readable when viewing the back side of the plane.
    texture.center.set(0.5, 0.5);
    texture.repeat.x = 1;
    texture.repeat.y = -1;
    texture.generateMipmaps = false;
    texture.minFilter = THREE.LinearFilter;
    texture.magFilter = THREE.LinearFilter;
    texture.needsUpdate = true;
    mesh.userData.texture = texture;
    imageMaterial.map = texture;
    imageMaterial.needsUpdate = true;
    imagePlane.visible = true;
}

function updateFrustumImagesForCurrentBatch() {
    setFrustumTextureFromRGB(cameraMeshGT1, state.rgbColorsUint8View0[state.currentBatch]);
    setFrustumTextureFromRGB(cameraMeshGT2, state.rgbColorsUint8View1[state.currentBatch]);
}

function estimateSceneScale() {
    const stride = 50;
    const box = new THREE.Box3();
    const point = new THREE.Vector3();

    const arraysToUse = [];
    if (state.showView1 && positionArrayView1) arraysToUse.push(positionArrayView1);
    if (state.showView2 && positionArrayView2) arraysToUse.push(positionArrayView2);
    if (state.showGTView1 && positionArrayGT1) arraysToUse.push(positionArrayGT1);
    if (state.showGTView2 && positionArrayGT2) arraysToUse.push(positionArrayGT2);

    for (const arr of arraysToUse) {
        for (let i = 0; i < state.N; i += stride) {
            point.set(arr[i * 3], arr[i * 3 + 1], arr[i * 3 + 2]);
            if (isFinite(point.x) && isFinite(point.y) && isFinite(point.z)) {
                box.expandByPoint(point);
            }
        }
    }

    if (box.isEmpty()) return 1.0;
    const size = new THREE.Vector3();
    box.getSize(size);
    const maxDim = Math.max(size.x, size.y, size.z);
    if (!isFinite(maxDim) || maxDim <= 1e-8) return 1.0;
    return maxDim;
}

function computePyramidScale(cameraInfo) {
    void cameraInfo;
    const refScale = state.cameraScaleRefByBatch?.[state.currentBatch];
    const sceneScale = (Number.isFinite(refScale) && refScale > 0) ? refScale : estimateSceneScale();
    return THREE.MathUtils.clamp(sceneScale * 0.035, 0.012, 0.18);
}

function applyCameraPose(mesh, cameraInfo) {
    if (!mesh || !cameraInfo || !cameraInfo.pose_c2cam1) {
        if (mesh) mesh.visible = false;
        return;
    }

    const pose = cameraInfo.pose_c2cam1;
    const rot = new THREE.Matrix4().set(
        pose[0][0], pose[0][1], pose[0][2], 0,
        pose[1][0], pose[1][1], pose[1][2], 0,
        pose[2][0], pose[2][1], pose[2][2], 0,
        0, 0, 0, 1
    );
    const scale = computePyramidScale(cameraInfo);
    updateFrustumShape(mesh, cameraInfo);

    mesh.position.set(pose[0][3], pose[1][3], pose[2][3]);
    mesh.quaternion.setFromRotationMatrix(rot);
    mesh.scale.set(scale, scale, scale);
}

function updateGTCameraMeshes() {
    if (!state.showCameras || !state.hasGTCameras) {
        if (cameraMeshGT1) cameraMeshGT1.visible = false;
        if (cameraMeshGT2) cameraMeshGT2.visible = false;
    } else {
        const cam1 = state.gtCamerasView0[state.currentBatch];
        const cam2 = state.gtCamerasView1[state.currentBatch];

        if (cameraMeshGT1) {
            applyCameraPose(cameraMeshGT1, cam1);
            cameraMeshGT1.visible = !!cam1 && state.showGTView1;
        }
        if (cameraMeshGT2) {
            applyCameraPose(cameraMeshGT2, cam2);
            cameraMeshGT2.visible = !!cam2 && state.showGTView2;
        }
        updateFrustumImagesForCurrentBatch();
    }
}

function applyRGBColors(view) {
    // Apply stored RGB colors to the color array
    const isView1 = view === 0;
    const colorArray = isView1 ? colorArrayView1 : colorArrayView2;
    const colorArrayGT = isView1 ? colorArrayGT1 : colorArrayGT2;
    const rgbColors = isView1 ? state.rgbColorsView0[state.currentBatch] : state.rgbColorsView1[state.currentBatch];
    const pointsObj = isView1 ? pointsView1 : pointsView2;
    const pointsGTObj = isView1 ? pointsGT1 : pointsGT2;
    
    if (rgbColors && colorArray) {
        // Tint predictions only; GT stays original RGB.
        const tintColor = isView1 ? VIEW1_TINT_RGB : VIEW2_TINT_RGB;
        const tintStrength = 0.38;
        for (let i = 0; i < state.N * 3; i += 3) {
            colorArray[i]     = rgbColors[i]     * (1 - tintStrength) + tintColor[0] * tintStrength;
            colorArray[i + 1] = rgbColors[i + 1] * (1 - tintStrength) + tintColor[1] * tintStrength;
            colorArray[i + 2] = rgbColors[i + 2] * (1 - tintStrength) + tintColor[2] * tintStrength;
        }

        pointsObj.geometry.attributes.color.needsUpdate = true;

        // GT always uses original RGB colors (no tint).
        if (colorArrayGT) {
            colorArrayGT.set(rgbColors);
            pointsGTObj.geometry.attributes.color.needsUpdate = true;
        }
        updateFrustumImagesForCurrentBatch();
    }
}

function setCurrentBatch(batch) {
    if (batch < 0 || batch >= state.numBatches) return;
    if (batch === state.currentBatch) return;
    
    state.currentBatch = batch;
    state.cameraInitialized = false;
    
    updateBatchDisplay();
    requestColors(batch);
    requestGT(batch);
    requestCorresMasks(batch);
    if (state.colorsLoaded.view0.has(batch)) applyRGBColors(0);
    if (state.colorsLoaded.view1.has(batch)) applyRGBColors(1);
    updateFrustumImagesForCurrentBatch();
    if (state.gtLoaded.view0.has(batch) && state.gtView0[batch]) {
        updateGTPointCloud(0, state.gtView0[batch]);
    } else {
        clearGTPointCloud(0);
    }
    if (state.gtLoaded.view1.has(batch) && state.gtView1[batch]) {
        updateGTPointCloud(1, state.gtView1[batch]);
    } else {
        clearGTPointCloud(1);
    }
    if (state.corresMaskLoaded.view0.has(batch) || state.corresMaskLoaded.view1.has(batch)) {
        refreshAllPointCloudFilters();
    }
    updateGTCameraMeshes();
    requestErrorCurves(batch);
    renderErrorChart();
    requestLayer(state.currentLayer);
}

function getPredPointCloud(view) {
    const isView1 = view === 0;
    return {
        positionArray: isView1 ? positionArrayView1 : positionArrayView2,
        pointsObj: isView1 ? pointsView1 : pointsView2,
    };
}

function getGTPointCloud(view) {
    const isView1 = view === 0;
    return {
        positionArray: isView1 ? positionArrayGT1 : positionArrayGT2,
        pointsObj: isView1 ? pointsGT1 : pointsGT2,
    };
}

function getRawPredArray(view) {
    return view === 0 ? rawPositionArrayView1 : rawPositionArrayView2;
}

function getRawGTArray(view) {
    return view === 0 ? rawPositionArrayGT1 : rawPositionArrayGT2;
}

function getCorresMask(view) {
    return view === 0 ? state.corresMaskView0[state.currentBatch] : state.corresMaskView1[state.currentBatch];
}

function updateCorresModeFromToggles() {
    if (state.showStereoPoints && state.showMonocularPoints) {
        state.corresMode = 'all';
    } else if (state.showStereoPoints) {
        state.corresMode = 'stereo';
    } else if (state.showMonocularPoints) {
        state.corresMode = 'monocular';
    } else {
        state.corresMode = 'none';
    }
}

function applyCorresMaskToPositions(rawArray, outArray, mask) {
    const mode = state.corresMode;
    if (mode === 'none') {
        outArray.fill(NaN);
        return;
    }
    if (mode === 'all' || !state.hasCorrespondences || !mask || mask.length !== state.N) {
        outArray.set(rawArray);
        return;
    }

    const keepStereo = mode === 'stereo';
    for (let i = 0; i < state.N; i++) {
        const isStereo = mask[i] > 0;
        const keep = keepStereo ? isStereo : !isStereo;
        const j = i * 3;
        if (keep) {
            outArray[j] = rawArray[j];
            outArray[j + 1] = rawArray[j + 1];
            outArray[j + 2] = rawArray[j + 2];
        } else {
            outArray[j] = NaN;
            outArray[j + 1] = NaN;
            outArray[j + 2] = NaN;
        }
    }
}

function refreshPointCloudFilter(view) {
    const pred = getPredPointCloud(view);
    const gt = getGTPointCloud(view);
    const rawPred = getRawPredArray(view);
    const rawGT = getRawGTArray(view);
    const mask = getCorresMask(view);

    applyCorresMaskToPositions(rawPred, pred.positionArray, mask);
    applyCorresMaskToPositions(rawGT, gt.positionArray, mask);

    if (pred.pointsObj) {
        pred.pointsObj.geometry.attributes.position.needsUpdate = true;
        pred.pointsObj.geometry.computeBoundingSphere();
    }
    if (gt.pointsObj) {
        gt.pointsObj.geometry.attributes.position.needsUpdate = true;
        gt.pointsObj.geometry.computeBoundingSphere();
    }
}

function refreshAllPointCloudFilters() {
    refreshPointCloudFilter(0);
    refreshPointCloudFilter(1);
}

function updatePointCloud(view, pointsData) {
    const rawArray = getRawPredArray(view);
    rawArray.set(pointsData);
    refreshPointCloudFilter(view);
}

function updateGTPointCloud(view, pointsData) {
    const rawArray = getRawGTArray(view);
    rawArray.set(pointsData);
    refreshPointCloudFilter(view);
    updateGTCameraMeshes();
}

function clearGTPointCloud(view) {
    const rawArray = getRawGTArray(view);
    rawArray.fill(NaN);
    refreshPointCloudFilter(view);
}

function frameCameraOnPoints() {
    if (state.cameraInitialized) return;
    
    // Sample points for bounding box (every 50th point)
    const stride = 50;
    const box = new THREE.Box3();
    const point = new THREE.Vector3();
    
    for (let i = 0; i < state.N; i += stride) {
        if (state.showView1 && positionArrayView1) {
            point.set(
                positionArrayView1[i * 3],
                positionArrayView1[i * 3 + 1],
                positionArrayView1[i * 3 + 2]
            );
            if (isFinite(point.x) && isFinite(point.y) && isFinite(point.z)) {
                box.expandByPoint(point);
            }
        }
        if (state.showView2 && positionArrayView2) {
            point.set(
                positionArrayView2[i * 3],
                positionArrayView2[i * 3 + 1],
                positionArrayView2[i * 3 + 2]
            );
            if (isFinite(point.x) && isFinite(point.y) && isFinite(point.z)) {
                box.expandByPoint(point);
            }
        }
        // Also consider GT points if available
        if (state.showGTView1 && positionArrayGT1) {
            point.set(
                positionArrayGT1[i * 3],
                positionArrayGT1[i * 3 + 1],
                positionArrayGT1[i * 3 + 2]
            );
            if (isFinite(point.x) && isFinite(point.y) && isFinite(point.z)) {
                box.expandByPoint(point);
            }
        }
        if (state.showGTView2 && positionArrayGT2) {
            point.set(
                positionArrayGT2[i * 3],
                positionArrayGT2[i * 3 + 1],
                positionArrayGT2[i * 3 + 2]
            );
            if (isFinite(point.x) && isFinite(point.y) && isFinite(point.z)) {
                box.expandByPoint(point);
            }
        }
    }

    if (state.hasGTCameras) {
        const cam1 = state.gtCamerasView0[state.currentBatch];
        const cam2 = state.gtCamerasView1[state.currentBatch];
        if (state.showGTView1 && cam1 && cam1.pose_c2cam1) {
            point.set(cam1.pose_c2cam1[0][3], cam1.pose_c2cam1[1][3], cam1.pose_c2cam1[2][3]);
            if (isFinite(point.x) && isFinite(point.y) && isFinite(point.z)) box.expandByPoint(point);
        }
        if (state.showGTView2 && cam2 && cam2.pose_c2cam1) {
            point.set(cam2.pose_c2cam1[0][3], cam2.pose_c2cam1[1][3], cam2.pose_c2cam1[2][3]);
            if (isFinite(point.x) && isFinite(point.y) && isFinite(point.z)) box.expandByPoint(point);
        }
    }
    if (box.isEmpty()) return;
    
    // Get center and size
    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    box.getCenter(center);
    box.getSize(size);
    
    // Position camera to see the whole scene
    const maxDim = Math.max(size.x, size.y, size.z);
    const fov = camera.fov * (Math.PI / 180);
    let cameraZ = maxDim / (2 * Math.tan(fov / 2));
    cameraZ *= 1.5; // Add some padding
    
    camera.position.set(center.x, center.y, center.z + cameraZ);
    controls.target.copy(center);
    controls.update();
    
    state.cameraInitialized = true;
}

function onWindowResize() {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    if (cameraMeshGT1?.userData?.edgeMaterial) {
        cameraMeshGT1.userData.edgeMaterial.resolution.set(window.innerWidth, window.innerHeight);
    }
    if (cameraMeshGT2?.userData?.edgeMaterial) {
        cameraMeshGT2.userData.edgeMaterial.resolution.set(window.innerWidth, window.innerHeight);
    }
}

function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
}

function resetCachedBuffers() {
    state.pendingBinaryQueue = [];

    state.rgbColorsView0 = [];
    state.rgbColorsView1 = [];
    state.rgbColorsUint8View0 = [];
    state.rgbColorsUint8View1 = [];
    state.colorsLoaded = { view0: new Set(), view1: new Set() };

    state.gtView0 = [];
    state.gtView1 = [];
    state.gtLoaded = { view0: new Set(), view1: new Set() };

    state.corresMaskView0 = [];
    state.corresMaskView1 = [];
    state.corresMaskLoaded = { view0: new Set(), view1: new Set() };
}

// ============================================================================
// WebSocket communication
// ============================================================================
function connectWebSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws`;
    
    updateLoadingText('Connecting to server...');
    
    state.ws = new WebSocket(wsUrl);
    
    state.ws.onopen = () => {
        state.connected = true;
        updateStatusDot(true);
        
        // Request metadata
        sendMessage({ cmd: 'meta' });
    };
    
    state.ws.onclose = () => {
        state.connected = false;
        updateStatusDot(false);
        resetCachedBuffers();

        if (state.shuttingDown) {
            return;
        }

        // Try to reconnect after 2 seconds
        setTimeout(connectWebSocket, 2000);
    };
    
    state.ws.onerror = (error) => {
        console.error('[WebSocket] Error:', error);
    };
    
    state.ws.onmessage = handleMessage;
}

function sendMessage(msg) {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify(msg));
    }
}

function handleMessage(event) {
    if (typeof event.data === 'string') {
        // JSON message
        const msg = JSON.parse(event.data);
        
        if (msg.error) {
            console.error('[WebSocket] Error:', msg.error);
            return;
        }
        
        if (msg.num_layers !== undefined) {
            // Metadata response
            handleMetadata(msg);
        } else if (msg.cmd === 'colors') {
            // Header for color data
            state.pendingBinaryQueue.push({
                type: 'colors',
                view: msg.view,
                batch: msg.batch ?? 0,
                N: msg.N,
            });
        } else if (msg.cmd === 'gt') {
            // Header for GT data
            state.pendingBinaryQueue.push({
                type: 'gt',
                view: msg.view,
                batch: msg.batch ?? 0,
                N: msg.N,
            });
        } else if (msg.cmd === 'corres_mask') {
            // Header for correspondence mask data
            state.pendingBinaryQueue.push({
                type: 'corres_mask',
                view: msg.view,
                batch: msg.batch ?? 0,
                N: msg.N,
            });
        } else if (msg.cmd === 'quitting') {
            closeViewerTab();
        } else if (msg.cmd === 'error_curves') {
            handleErrorCurvesUpdate(msg);
        } else if (msg.cmd === 'error_curves_unavailable') {
            // No GT: the error chart stays hidden.
        } else if (msg.layer !== undefined) {
            // Header for point data
            state.pendingBinaryQueue.push({
                type: 'points',
                layer: msg.layer,
                view: msg.view,
                batch: msg.batch ?? 0,
                N: msg.N,
                hasConf: msg.has_conf,
                stage: 'points', // Next binary is points
            });
        }
    } else {
        // Binary message
        handleBinaryMessage(event.data);
    }
}

function closeViewerTab() {
    state.shuttingDown = true;
    showLoading('Shutting down viewer...');
    if (state.ws) {
        state.ws.close();
    }
    window.open('', '_self');
    window.close();
}

function requestQuit() {
    state.shuttingDown = true;
    showLoading('Shutting down viewer...');
    sendMessage({ cmd: 'quit' });
}

async function handleBinaryMessage(blob) {
    if (state.pendingBinaryQueue.length === 0) {
        console.warn('[Viewer] Received unexpected binary message with no pending header');
        return;
    }

    // Dequeue first to preserve websocket frame ordering even if arrayBuffer()
    // resolves out-of-order across concurrent async handlers.
    const req = state.pendingBinaryQueue.shift();
    const arrayBuffer = await blob.arrayBuffer();

    if (req.type === 'colors') {
        // This is RGB color data (uint8)
        const uint8Data = new Uint8Array(arrayBuffer);
        const expectedBytes = req.N * 3;
        if (uint8Data.length !== expectedBytes) {
            console.error(
                `[Viewer] Invalid color payload size for view ${req.view}: got=${uint8Data.length}, expected=${expectedBytes}`
            );
            return;
        }

        // Convert uint8 RGB to float32 normalized [0,1]
        const floatColors = new Float32Array(expectedBytes);
        for (let i = 0; i < expectedBytes; i++) {
            floatColors[i] = uint8Data[i] / 255.0;
        }

        // Store colors
        if (req.view === 0) {
            state.rgbColorsView0[req.batch] = floatColors;
            state.rgbColorsUint8View0[req.batch] = new Uint8Array(uint8Data);
            state.colorsLoaded.view0.add(req.batch);
        } else {
            state.rgbColorsView1[req.batch] = floatColors;
            state.rgbColorsUint8View1[req.batch] = new Uint8Array(uint8Data);
            state.colorsLoaded.view1.add(req.batch);
        }

        // Apply colors immediately
        if (req.batch === state.currentBatch) {
            applyRGBColors(req.view);
        }

        return;
    }

    if (req.type === 'gt') {
        // This is GT point cloud data (float32)
        const expectedBytes = req.N * 3 * 4;
        if (arrayBuffer.byteLength !== expectedBytes) {
            console.error(
                `[Viewer] Invalid GT payload size for view ${req.view}: got=${arrayBuffer.byteLength}, expected=${expectedBytes}`
            );
            return;
        }
        const data = new Float32Array(arrayBuffer);

        // Store GT
        if (req.view === 0) {
            state.gtView0[req.batch] = data;
            state.gtLoaded.view0.add(req.batch);
        } else {
            state.gtView1[req.batch] = data;
            state.gtLoaded.view1.add(req.batch);
        }

        // Update GT point cloud
        if (req.batch === state.currentBatch) {
            updateGTPointCloud(req.view, data);
        }

        return;
    }

    if (req.type === 'corres_mask') {
        const expectedBytes = req.N;
        if (arrayBuffer.byteLength !== expectedBytes) {
            console.error(
                `[Viewer] Invalid correspondence mask payload size for view ${req.view}: got=${arrayBuffer.byteLength}, expected=${expectedBytes}`
            );
            return;
        }
        const maskData = new Uint8Array(arrayBuffer);
        if (req.view === 0) {
            state.corresMaskView0[req.batch] = maskData;
            state.corresMaskLoaded.view0.add(req.batch);
        } else {
            state.corresMaskView1[req.batch] = maskData;
            state.corresMaskLoaded.view1.add(req.batch);
        }

        if (req.batch === state.currentBatch) {
            refreshAllPointCloudFilters();
        }
        return;
    }

    if (req.type === 'points') {
        const expectedBytes = req.stage === 'conf' ? req.N * 4 : req.N * 3 * 4;
        if (arrayBuffer.byteLength !== expectedBytes) {
            console.error(
                `[Viewer] Invalid points payload size for layer=${req.layer}, view=${req.view}, stage=${req.stage}: got=${arrayBuffer.byteLength}, expected=${expectedBytes}`
            );
            return;
        }
        const data = new Float32Array(arrayBuffer);

        if (req.stage === 'points') {
            // This is points data
            req.pointsData = data;
            if (req.hasConf) {
                req.stage = 'conf';
                state.pendingBinaryQueue.unshift(req);
            } else {
                finishPointsRequest(req);
            }
            return;
        }

        if (req.stage === 'conf') {
            // Confidence values are received but not used for coloring.
            req.confData = data;
            finishPointsRequest(req);
            return;
        }
    }
}

function finishPointsRequest(req) {
    // Update the point cloud positions
    if (req.batch === state.currentBatch) {
        updatePointCloud(req.view, req.pointsData);
    }
    
    // Frame camera on first data
    if (!state.cameraInitialized) {
        frameCameraOnPoints();
    }
}

function handleMetadata(meta) {
    
    state.numLayers = meta.num_layers;
    state.layerIds = meta.layer_ids;
    state.layerMeta = meta.layer_meta ?? [];
    state.numBatches = meta.num_batches ?? 1;
    state.defaultBatch = meta.default_batch ?? 0;
    state.currentBatch = state.defaultBatch;
    state.H = meta.H;
    state.W = meta.W;
    state.N = meta.N;
    state.hasColors = meta.has_colors;
    state.hasGT = meta.has_gt;
    state.hasGTCameras = meta.has_gt_cameras ?? false;
    state.hasCorrespondences = meta.has_correspondences ?? false;
    state.hasProcrustesAlignment = meta.has_procrustes_alignment ?? false;
    state.alignProcrustes = false;
    state.hasErrorCurves = false;
    state.errorCurves = null;
    state.errorCurvesByMode = { raw: null, procrustes: null };
    state.errorCurveIndexByLayer = new Map();
    state.errorCurvesRequested = new Set();
    state.errorCurvesReady = new Set();
    resetCachedBuffers();
    state.gtCamerasView0 = meta.gt_cameras?.view0 ?? [];
    state.gtCamerasView1 = meta.gt_cameras?.view1 ?? [];
    state.cameraScaleRefByBatch = meta.camera_scale_ref_by_batch ?? [];
    state.corresMode = 'all';
    state.showStereoPoints = true;
    state.showMonocularPoints = true;
    
    // Update UI
    updateInfoPanel();
    updateErrorPanel();
    setupSlider();
    setupBatchSelector();
    
    // Create point cloud buffers
    createPointClouds(state.N);
    
    // Request RGB colors if available (only once, they're the same for all layers)
    if (state.hasColors) {
        requestColors(state.currentBatch);
    }
    
    // Request GT if available
    if (state.hasGT) {
        requestGT(state.currentBatch);
        requestErrorCurves(state.currentBatch);
    }
    
    // Show GT toggle if GT is available
    if (state.hasGT) {
        const gtSection = document.getElementById('gt-toggle-section');
        if (gtSection) {
            gtSection.style.display = 'block';
            
            // Check the GT checkboxes by default
            const gtCheckbox1 = document.getElementById('show-gt-view1');
            const gtCheckbox2 = document.getElementById('show-gt-view2');
            if (gtCheckbox1) gtCheckbox1.checked = true;
            if (gtCheckbox2) gtCheckbox2.checked = true;
            
            // Make GT visible by default
            if (pointsGT1) pointsGT1.visible = true;
            if (pointsGT2) pointsGT2.visible = true;
            updateGTCameraMeshes();
        }
    } else if (cameraMeshGT1 && cameraMeshGT2) {
        cameraMeshGT1.visible = false;
        cameraMeshGT2.visible = false;
    }

    const corresSection = document.getElementById('corres-filter-section');
    const stereoPointsCheckbox = document.getElementById('show-stereo-points');
    const monocularPointsCheckbox = document.getElementById('show-monocular-points');
    if (corresSection) {
        corresSection.style.display = 'block';
    }
    if (state.hasCorrespondences) {
        if (stereoPointsCheckbox) {
            stereoPointsCheckbox.checked = true;
            stereoPointsCheckbox.disabled = false;
        }
        if (monocularPointsCheckbox) {
            monocularPointsCheckbox.checked = true;
            monocularPointsCheckbox.disabled = false;
        }
        if (corresSection) corresSection.title = 'Correspondence masks';
        updateCorresModeFromToggles();
        requestCorresMasks(state.currentBatch);
    } else {
        if (stereoPointsCheckbox) {
            stereoPointsCheckbox.checked = true;
            stereoPointsCheckbox.disabled = true;
        }
        if (monocularPointsCheckbox) {
            monocularPointsCheckbox.checked = true;
            monocularPointsCheckbox.disabled = true;
        }
        if (corresSection) corresSection.title = 'No correspondences available for this batch';
        updateCorresModeFromToggles();
    }

    const alignmentSection = document.getElementById('alignment-section');
    const alignCheckbox = document.getElementById('align-procrustes');
    if (alignmentSection && alignCheckbox) {
        alignmentSection.style.display = state.hasProcrustesAlignment ? 'block' : 'none';
        alignCheckbox.checked = state.alignProcrustes;
        alignCheckbox.disabled = !state.hasProcrustesAlignment;
    }
    
    // Hide loading overlay
    hideLoading();
    
    // Request first layer
    requestLayer(0);
}

function requestLayer(layer) {
    if (layer < 0 || layer >= state.numLayers) return;
    
    state.currentLayer = layer;
    updateLayerDisplay();
    renderErrorChart();
    
    // Request both views (if visible)
    // Note: send_conf is false since we're using RGB colors instead
    if (state.showView1) {
        sendMessage({
            cmd: 'get',
            layer: layer,
            view: 0,
            batch: state.currentBatch,
            send_conf: false,
            align_procrustes: state.alignProcrustes,
        });
    }
    if (state.showView2) {
        sendMessage({
            cmd: 'get',
            layer: layer,
            view: 1,
            batch: state.currentBatch,
            send_conf: false,
            align_procrustes: state.alignProcrustes,
        });
    }
    
    // Update slider
    document.getElementById('layer-slider').value = layer;
}

function requestColors(batch) {
    if (!state.hasColors) return;
    if (!state.colorsLoaded.view0.has(batch)) {
        sendMessage({ cmd: 'get_colors', view: 0, batch: batch });
    }
    if (!state.colorsLoaded.view1.has(batch)) {
        sendMessage({ cmd: 'get_colors', view: 1, batch: batch });
    }
}

function requestGT(batch) {
    if (!state.hasGT) return;
    if (!state.gtLoaded.view0.has(batch)) {
        sendMessage({ cmd: 'get_gt', view: 0, batch: batch });
    }
    if (!state.gtLoaded.view1.has(batch)) {
        sendMessage({ cmd: 'get_gt', view: 1, batch: batch });
    }
}

function requestCorresMasks(batch) {
    if (!state.hasCorrespondences) return;
    if (!state.corresMaskLoaded.view0.has(batch)) {
        sendMessage({ cmd: 'get_corres_mask', view: 0, batch: batch });
    }
    if (!state.corresMaskLoaded.view1.has(batch)) {
        sendMessage({ cmd: 'get_corres_mask', view: 1, batch: batch });
    }
}

function initErrorCurvesContainer(layerIndices, layerIds, metric = 'L21_points') {
    const numLayers = Array.isArray(layerIndices) ? layerIndices.length : 0;
    const makeNanRow = () => Array(numLayers).fill(Number.NaN);
    state.errorCurves = {
        metric: metric,
        layer_indices: Array.isArray(layerIndices) ? layerIndices.slice() : [],
        layer_ids: Array.isArray(layerIds) ? layerIds.slice() : [],
        view0: Array.from({ length: state.numBatches }, makeNanRow),
        view1: Array.from({ length: state.numBatches }, makeNanRow),
    };
    state.errorCurveIndexByLayer = new Map();
    state.errorCurves.layer_indices.forEach((layerIdx, curveIdx) => {
        state.errorCurveIndexByLayer.set(layerIdx, curveIdx);
    });
}

function modeKeyFromAlign(align) {
    return align ? 'procrustes' : 'raw';
}

function activateErrorCurvesForCurrentMode() {
    const modeKey = modeKeyFromAlign(state.alignProcrustes);
    state.errorCurves = state.errorCurvesByMode[modeKey] ?? null;
    state.errorCurveIndexByLayer = new Map();
    if (state.errorCurves?.layer_indices) {
        state.errorCurves.layer_indices.forEach((layerIdx, curveIdx) => {
            state.errorCurveIndexByLayer.set(layerIdx, curveIdx);
        });
    }
    state.hasErrorCurves = state.errorCurves !== null;
}

function requestErrorCurves(batch) {
    if (!state.hasGT || !state.connected) return;
    if (batch < 0 || batch >= state.numBatches) return;
    const key = `${batch}|${state.alignProcrustes ? 1 : 0}`;
    if (state.errorCurvesRequested.has(key) || state.errorCurvesReady.has(key)) return;
    state.errorCurvesRequested.add(key);
    sendMessage({ cmd: 'get_error_curves', batch: batch, align_procrustes: state.alignProcrustes });
}

function handleErrorCurvesUpdate(msg) {
    const batch = msg.batch ?? state.currentBatch;
    const modeProcrustes = Boolean(msg.align_procrustes);
    const modeKey = modeKeyFromAlign(modeProcrustes);
    const layerIndices = msg.layer_indices ?? [];
    const layerIds = msg.layer_ids ?? [];
    const view0Vals = msg.view0 ?? [];
    const view1Vals = msg.view1 ?? [];
    const metric = msg.metric ?? 'L21_points';

    let curves = state.errorCurvesByMode[modeKey];
    if (
        !curves ||
        !Array.isArray(curves.layer_indices) ||
        curves.layer_indices.length !== layerIndices.length ||
        curves.layer_indices.some((v, i) => v !== layerIndices[i])
    ) {
        initErrorCurvesContainer(layerIndices, layerIds, metric);
        curves = state.errorCurves;
        state.errorCurvesByMode[modeKey] = curves;
    } else {
        state.errorCurves = curves;
    }

    if (batch >= 0 && batch < state.numBatches) {
        curves.view0[batch] = Array.isArray(view0Vals) ? view0Vals.slice() : [];
        curves.view1[batch] = Array.isArray(view1Vals) ? view1Vals.slice() : [];
        const key = `${batch}|${modeProcrustes ? 1 : 0}`;
        state.errorCurvesRequested.delete(key);
        state.errorCurvesReady.add(key);
    }

    activateErrorCurvesForCurrentMode();
    updateErrorPanel();
    renderErrorChart();
}

// ============================================================================
// UI Updates
// ============================================================================
function updateLoadingText(text) {
    document.getElementById('loading-text').textContent = text;
}

function showLoading(text) {
    if (text) updateLoadingText(text);
    document.getElementById('loading-overlay').classList.remove('hidden');
}

function hideLoading() {
    document.getElementById('loading-overlay').classList.add('hidden');
}

function updateStatusDot(connected) {
    const dot = document.getElementById('status-dot');
    dot.style.background = connected ? '#22d3ee' : '#ef4444';
    dot.style.boxShadow = connected ? '0 0 10px #22d3ee' : '0 0 10px #ef4444';
}

function updateInfoPanel() {
    document.getElementById('info-points').textContent = state.N.toLocaleString();
    document.getElementById('info-resolution').textContent = `${state.H} × ${state.W}`;
    document.getElementById('info-layers').textContent = state.numLayers;
}

function updateLayerDisplay() {
    const layerTitle = document.getElementById('layer-title-text');
    if (layerTitle) {
        layerTitle.textContent = formatLayerTitle(state.currentLayer);
    }

    // Update custom dropdown button to show current layer
    const layerButton = document.getElementById('layer-select');
    if (layerButton && state.layerIds[state.currentLayer]) {
        layerButton.innerHTML = `<span>Layer ${state.currentLayer}:</span><span class="layer-id">${state.layerIds[state.currentLayer]}</span>`;
    }
    
    // Update selected state in dropdown menu
    const dropdownMenu = document.getElementById('layer-dropdown-menu');
    if (dropdownMenu) {
        dropdownMenu.querySelectorAll('.custom-dropdown-item').forEach((item, index) => {
            if (index === state.currentLayer) {
                item.classList.add('selected');
            } else {
                item.classList.remove('selected');
            }
        });
    }
    renderErrorChart();
}

function updateBatchDisplay() {
    const batchButton = document.getElementById('batch-select');
    if (batchButton) {
        batchButton.innerHTML = `<span>Instance ${state.currentBatch}</span>`;
    }

    const prevBtn = document.getElementById('btn-batch-prev');
    const nextBtn = document.getElementById('btn-batch-next');
    if (prevBtn) prevBtn.disabled = state.currentBatch <= 0;
    if (nextBtn) nextBtn.disabled = state.currentBatch >= state.numBatches - 1;
    
    const dropdownMenu = document.getElementById('batch-dropdown-menu');
    if (dropdownMenu) {
        dropdownMenu.querySelectorAll('.custom-dropdown-item').forEach((item, index) => {
            if (index === state.currentBatch) {
                item.classList.add('selected');
            } else {
                item.classList.remove('selected');
            }
        });
    }
}

function setupSlider() {
    const slider = document.getElementById('layer-slider');
    slider.min = 0;
    slider.max = state.numLayers - 1;
    slider.value = 0;
    
    // Populate the custom dropdown with all layers
    const layerButton = document.getElementById('layer-select');
    const dropdownMenu = document.getElementById('layer-dropdown-menu');
    
    if (layerButton && dropdownMenu) {
        dropdownMenu.innerHTML = ''; // Clear existing items
        
        for (let i = 0; i < state.numLayers; i++) {
            const item = document.createElement('div');
            item.className = 'custom-dropdown-item';
            if (i === 0) item.classList.add('selected');
            item.dataset.layer = i;
            // Format: "Layer X:" with centered layer_id
            item.innerHTML = `<span>Layer ${i}:</span><span class="layer-id">${state.layerIds[i]}</span>`;
            
            // Click handler for dropdown item
            item.addEventListener('click', () => {
                requestLayer(i);
                
                // Update selected state
                dropdownMenu.querySelectorAll('.custom-dropdown-item').forEach(el => {
                    el.classList.remove('selected');
                });
                item.classList.add('selected');
                
                // Close dropdown
                dropdownMenu.classList.remove('open');
            });
            
            dropdownMenu.appendChild(item);
        }
        
        // Set initial button text
        layerButton.innerHTML = `<span>Layer 0:</span><span class="layer-id">${state.layerIds[0]}</span>`;
    }

    updateLayerDisplay();
}

function setupBatchSelector() {
    const batchSection = document.getElementById('batch-section');
    const batchButton = document.getElementById('batch-select');
    const dropdownMenu = document.getElementById('batch-dropdown-menu');
    
    if (!batchSection || !batchButton || !dropdownMenu) return;
    
    if (state.numBatches <= 1) {
        batchSection.style.display = 'none';
        return;
    }
    
    batchSection.style.display = 'block';
    dropdownMenu.innerHTML = '';
    
    for (let i = 0; i < state.numBatches; i++) {
        const item = document.createElement('div');
        item.className = 'custom-dropdown-item';
        if (i === state.currentBatch) item.classList.add('selected');
        item.dataset.batch = i;
        item.innerHTML = `<span>Instance ${i}</span>`;
        
        item.addEventListener('click', () => {
            setCurrentBatch(i);
            dropdownMenu.querySelectorAll('.custom-dropdown-item').forEach(el => {
                el.classList.remove('selected');
            });
            item.classList.add('selected');
            dropdownMenu.classList.remove('open');
        });
        
        dropdownMenu.appendChild(item);
    }
    
    updateBatchDisplay();
    renderErrorChart();
}

function updateErrorPanel() {
    const panel = document.getElementById('error-panel');
    if (!panel) return;
    const show = Boolean(state.hasGT);
    panel.classList.toggle('hidden', !show);
    if (show) {
        renderErrorChart();
    }
}

function formatErrorValue(v) {
    if (!Number.isFinite(v)) return '--';
    return v.toFixed(4);
}

function renderErrorChart() {
    const panel = document.getElementById('error-panel');
    const canvas = document.getElementById('error-canvas');
    const view0ValueEl = document.getElementById('error-view0-value');
    const view1ValueEl = document.getElementById('error-view1-value');
    if (!panel || !canvas || panel.classList.contains('hidden')) return;
    const dpr = Math.max(1, Math.min(window.devicePixelRatio || 1, 2));
    const width = Math.max(1, Math.round(canvas.clientWidth || 420));
    const height = Math.max(1, Math.round(canvas.clientHeight || 190));
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';

    const curves = state.errorCurves;
    if (!curves) {
        ctx.fillStyle = 'rgba(161, 161, 170, 0.85)';
        ctx.font = '12px JetBrains Mono';
        ctx.textAlign = 'center';
        ctx.fillText('Loading error curves...', width / 2, height / 2);
        if (view0ValueEl) view0ValueEl.textContent = '--';
        if (view1ValueEl) view1ValueEl.textContent = '--';
        return;
    }
    const view0 = curves.view0 ?? [];
    const view1 = curves.view1 ?? [];
    const layerIndices = curves.layer_indices ?? [];
    const numBatches = Math.min(view0.length, view1.length);
    const numLayers = layerIndices.length;
    if (numBatches === 0 || numLayers === 0) {
        ctx.fillStyle = 'rgba(161, 161, 170, 0.85)';
        ctx.font = '12px JetBrains Mono';
        ctx.textAlign = 'center';
        ctx.fillText('No non-residual layers to plot', width / 2, height / 2);
        if (view0ValueEl) view0ValueEl.textContent = '--';
        if (view1ValueEl) view1ValueEl.textContent = '--';
        return;
    }

    const padL = 34;
    const padR = 10;
    const padT = 10;
    const padB = 20;
    const chartW = width - padL - padR;
    const chartH = height - padT - padB;

    const activeBatch = Math.min(Math.max(state.currentBatch, 0), numBatches - 1);
    const activeSeries0 = view0[activeBatch] ?? [];
    const activeSeries1 = view1[activeBatch] ?? [];
    const values = [...activeSeries0, ...activeSeries1].filter((v) => Number.isFinite(v));
    if (values.length === 0) {
        ctx.fillStyle = 'rgba(161, 161, 170, 0.85)';
        ctx.font = '12px JetBrains Mono';
        ctx.textAlign = 'center';
        ctx.fillText('Loading error curves...', width / 2, height / 2);
        if (view0ValueEl) view0ValueEl.textContent = '--';
        if (view1ValueEl) view1ValueEl.textContent = '--';
        return;
    }

    let yMin = Math.min(...values);
    let yMax = Math.max(...values);
    if (Math.abs(yMax - yMin) < 1e-9) {
        yMax = yMin + 1.0;
    }
    const margin = (yMax - yMin) * 0.08;
    yMin -= margin;
    yMax += margin;

    const xFor = (k) => {
        if (numLayers <= 1) return padL + chartW * 0.5;
        return padL + (k / (numLayers - 1)) * chartW;
    };
    const yFor = (v) => padT + (1.0 - (v - yMin) / (yMax - yMin)) * chartH;

    const drawCurveSegment = (series, color, alpha, widthPx, idxStart, idxEnd) => {
        if (!Array.isArray(series) || series.length !== numLayers) return;
        ctx.beginPath();
        let started = false;
        const from = Math.max(0, Math.min(numLayers - 1, idxStart));
        const to = Math.max(from, Math.min(numLayers - 1, idxEnd));
        for (let k = from; k <= to; k++) {
            const v = series[k];
            if (!Number.isFinite(v)) {
                started = false;
                continue;
            }
            const x = xFor(k);
            const y = yFor(v);
            if (!started) {
                ctx.moveTo(x, y);
                started = true;
            } else {
                ctx.lineTo(x, y);
            }
        }
        ctx.strokeStyle = color.replace('ALPHA', alpha.toString());
        ctx.lineWidth = widthPx;
        ctx.stroke();
    };

    let splitIdx = layerIndices.findIndex((layerIdx) => layerIdx >= state.currentLayer);
    if (splitIdx === -1) splitIdx = numLayers - 1;
    while (splitIdx > 0 && layerIndices[splitIdx] > state.currentLayer) {
        splitIdx -= 1;
    }

    const drawSplitCurve = (series, color) => {
        if (!Array.isArray(series) || series.length !== numLayers) return;
        if (splitIdx < numLayers - 1) {
            drawCurveSegment(series, color, 0.58, 2.1, Math.max(0, splitIdx), numLayers - 1);
        }
        if (splitIdx >= 0) {
            drawCurveSegment(series, color, 0.96, 2.5, 0, splitIdx);
        }
    };
    drawSplitCurve(activeSeries0, 'rgba(79, 111, 168, ALPHA)');
    drawSplitCurve(activeSeries1, 'rgba(227, 161, 36, ALPHA)');

    const selectedCurveIdx = Math.max(0, Math.min(numLayers - 1, splitIdx));
    let activeV0 = Number.NaN;
    let activeV1 = Number.NaN;
    if (selectedCurveIdx !== undefined) {
        activeV0 = activeSeries0?.[selectedCurveIdx];
        activeV1 = activeSeries1?.[selectedCurveIdx];
        const drawMarker = (v, color) => {
            if (!Number.isFinite(v)) return;
            const x = xFor(selectedCurveIdx);
            const y = yFor(v);
            ctx.beginPath();
            ctx.arc(x, y, 4, 0, Math.PI * 2);
            ctx.fillStyle = color;
            ctx.fill();
            ctx.strokeStyle = 'rgba(10, 10, 15, 0.95)';
            ctx.lineWidth = 1.5;
            ctx.stroke();
        };
        drawMarker(activeV0, 'rgba(79, 111, 168, 1)');
        drawMarker(activeV1, 'rgba(227, 161, 36, 1)');
    }

    if (view0ValueEl) view0ValueEl.textContent = formatErrorValue(activeV0);
    if (view1ValueEl) view1ValueEl.textContent = formatErrorValue(activeV1);
}

// Setup custom dropdown toggle
function setupCustomDropdown(buttonId, menuId) {
    const button = document.getElementById(buttonId);
    const dropdownMenu = document.getElementById(menuId);
    
    if (button && dropdownMenu) {
        // Toggle dropdown on button click
        button.addEventListener('click', (e) => {
            e.stopPropagation();
            dropdownMenu.classList.toggle('open');
        });
        
        // Close dropdown when clicking outside
        document.addEventListener('click', (e) => {
            if (!button.contains(e.target) && !dropdownMenu.contains(e.target)) {
                dropdownMenu.classList.remove('open');
            }
        });
    }
}

// ============================================================================
// Event handlers
// ============================================================================
function setupEventListeners() {
    // Setup custom dropdown
    setupCustomDropdown('layer-select', 'layer-dropdown-menu');
    setupCustomDropdown('batch-select', 'batch-dropdown-menu');
    
    // Layer slider
    document.getElementById('layer-slider').addEventListener('input', (e) => {
        requestLayer(parseInt(e.target.value));
    });
    
    // Prev/Next buttons
    document.getElementById('btn-prev').addEventListener('click', () => {
        if (state.currentLayer > 0) {
            requestLayer(state.currentLayer - 1);
        }
    });
    
    document.getElementById('btn-next').addEventListener('click', () => {
        if (state.currentLayer < state.numLayers - 1) {
            requestLayer(state.currentLayer + 1);
        }
    });

    const batchPrevBtn = document.getElementById('btn-batch-prev');
    const batchNextBtn = document.getElementById('btn-batch-next');

    if (batchPrevBtn) {
        batchPrevBtn.addEventListener('click', () => {
            if (state.currentBatch > 0) {
                setCurrentBatch(state.currentBatch - 1);
            }
        });
    }

    if (batchNextBtn) {
        batchNextBtn.addEventListener('click', () => {
            if (state.currentBatch < state.numBatches - 1) {
                setCurrentBatch(state.currentBatch + 1);
            }
        });
    }
    
    // Play/Pause button
    document.getElementById('btn-play').addEventListener('click', togglePlay);
    
    const bindViewToggle = (checkboxId, stateKey, pointsObjGetter, viewIdx) => {
        const el = document.getElementById(checkboxId);
        if (!el) return;
        el.addEventListener('change', (e) => {
            state[stateKey] = e.target.checked;
            const obj = pointsObjGetter();
            if (obj) obj.visible = state[stateKey];
            if (state[stateKey]) {
                sendMessage({
                    cmd: 'get',
                    layer: state.currentLayer,
                    view: viewIdx,
                    batch: state.currentBatch,
                    send_conf: false,
                    align_procrustes: state.alignProcrustes,
                });
            }
        });
    };

    bindViewToggle('show-view1', 'showView1', () => pointsView1, 0);
    bindViewToggle('show-view2', 'showView2', () => pointsView2, 1);
    
    const showCamerasCheckbox = document.getElementById('show-cameras');
    if (showCamerasCheckbox) {
        showCamerasCheckbox.addEventListener('change', (e) => {
            state.showCameras = Boolean(e.target.checked);
            updateGTCameraMeshes();
        });
    }
    
    // Point size slider
    document.getElementById('point-size-slider').addEventListener('input', (e) => {
        const size = parseFloat(e.target.value);
        if (pointsView1) pointsView1.material.uniforms.size.value = size;
        if (pointsView2) pointsView2.material.uniforms.size.value = size;
        if (pointsGT1) pointsGT1.material.uniforms.size.value = size * 1.2; // GT slightly larger
        if (pointsGT2) pointsGT2.material.uniforms.size.value = size * 1.2;
    });
    
    const bindGTToggle = (checkboxId, stateKey, pointsObjGetter, cameraObjGetter) => {
        const el = document.getElementById(checkboxId);
        if (!el) return;
        el.addEventListener('change', (e) => {
            state[stateKey] = e.target.checked;
            const pointsObj = pointsObjGetter();
            const cameraObj = cameraObjGetter();
            if (pointsObj) pointsObj.visible = state[stateKey];
            if (cameraObj) cameraObj.visible = state[stateKey] && state.hasGTCameras && state.showCameras;
        });
    };

    bindGTToggle('show-gt-view1', 'showGTView1', () => pointsGT1, () => cameraMeshGT1);
    bindGTToggle('show-gt-view2', 'showGTView2', () => pointsGT2, () => cameraMeshGT2);

    const bindCorresToggle = (checkboxId, stateKey) => {
        const el = document.getElementById(checkboxId);
        if (!el) return;
        el.addEventListener('change', (e) => {
            state[stateKey] = e.target.checked;
            updateCorresModeFromToggles();
            refreshAllPointCloudFilters();
        });
    };

    bindCorresToggle('show-stereo-points', 'showStereoPoints');
    bindCorresToggle('show-monocular-points', 'showMonocularPoints');

    const alignCheckbox = document.getElementById('align-procrustes');
    if (alignCheckbox) {
        alignCheckbox.addEventListener('change', (e) => {
            state.alignProcrustes = Boolean(e.target.checked);
            activateErrorCurvesForCurrentMode();
            requestErrorCurves(state.currentBatch);
            requestLayer(state.currentLayer);
            renderErrorChart();
        });
    }

    const commandsToggleBtn = document.getElementById('btn-toggle-commands');
    const controlsPanel = document.getElementById('controls');
    if (commandsToggleBtn && controlsPanel) {
        const updateCommandsToggleButton = () => {
            commandsToggleBtn.textContent = state.commandsVisible ? 'Hide Commands' : 'Show Commands';
            commandsToggleBtn.classList.toggle('active', !state.commandsVisible);
        };

        commandsToggleBtn.addEventListener('click', () => {
            state.commandsVisible = !state.commandsVisible;
            controlsPanel.classList.toggle('collapsed', !state.commandsVisible);
            updateCommandsToggleButton();
        });
        updateCommandsToggleButton();
    }

    const quitBtn = document.getElementById('btn-quit-top');
    if (quitBtn) {
        quitBtn.addEventListener('click', () => {
            requestQuit();
        });
    }

    const themeBtn = document.getElementById('btn-theme-mode');
    if (themeBtn) {
        themeBtn.addEventListener('click', () => {
            applyThemeMode(!state.isDayMode);
        });
    }
    
    // Keyboard navigation
    document.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowLeft') {
            if (state.currentLayer > 0) {
                requestLayer(state.currentLayer - 1);
            }
        } else if (e.key === 'ArrowRight') {
            if (state.currentLayer < state.numLayers - 1) {
                requestLayer(state.currentLayer + 1);
            }
        } else if (e.key === ' ') {
            e.preventDefault();
            togglePlay();
        }
    });
}

function togglePlay() {
    state.playing = !state.playing;
    const btn = document.getElementById('btn-play');
    
    if (state.playing) {
        btn.textContent = '⏸ Pause';
        btn.classList.add('active');
        
        state.playInterval = setInterval(() => {
            let nextLayer = state.currentLayer + 1;
            if (nextLayer >= state.numLayers) {
                nextLayer = 0; // Loop back
            }
            requestLayer(nextLayer);
        }, state.playSpeed);
    } else {
        btn.textContent = '▶ Play';
        btn.classList.remove('active');
        
        if (state.playInterval) {
            clearInterval(state.playInterval);
            state.playInterval = null;
        }
    }
}

function setupHelpTooltips() {
    const tooltip = document.getElementById('help-tooltip-overlay');
    if (!tooltip) return;

    const hide = () => {
        tooltip.classList.remove('visible');
        tooltip.setAttribute('aria-hidden', 'true');
    };

    const place = (x, y) => {
        const offset = 12;
        const pad = 8;
        const width = tooltip.offsetWidth || 280;
        const height = tooltip.offsetHeight || 40;
        let left = x + offset;
        let top = y + offset;

        if (left + width > window.innerWidth - pad) {
            left = Math.max(pad, x - width - offset);
        }
        if (top + height > window.innerHeight - pad) {
            top = Math.max(pad, y - height - offset);
        }

        tooltip.style.left = `${left}px`;
        tooltip.style.top = `${top}px`;
    };

    const show = (target, x, y) => {
        const text = target?.dataset?.tooltip;
        if (!text) return;
        tooltip.textContent = text;
        tooltip.classList.add('visible');
        tooltip.setAttribute('aria-hidden', 'false');
        place(x, y);
    };

    document.querySelectorAll('.help-tooltip[data-tooltip]').forEach((el) => {
        el.addEventListener('mouseenter', (e) => show(el, e.clientX, e.clientY));
        el.addEventListener('mousemove', (e) => place(e.clientX, e.clientY));
        el.addEventListener('mouseleave', hide);
        el.addEventListener('focus', () => {
            const rect = el.getBoundingClientRect();
            show(el, rect.right, rect.top + rect.height * 0.5);
        });
        el.addEventListener('blur', hide);
    });
}

// ============================================================================
// Initialization
// ============================================================================
function init() {
    
    // Initialize Three.js
    initThree();
    
    // Setup event listeners
    setupEventListeners();
    setupHelpTooltips();
    
    // Connect WebSocket
    connectWebSocket();
}

// Start when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
} else {
    init();
}
