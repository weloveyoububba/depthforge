import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import type {
  CameraAction,
  CameraPreset,
  DepthFrame,
  MotionTrackData,
  ReconstructionSettings,
  SceneStats,
  TouchControlMode,
} from '../types/studio';
import { buildDepthGeometryData } from '../engine/meshBuilder';
import { fillTopologicalMeshHoles } from '../engine/meshPostProcess';
import {
  buildMotionObjectGeometry,
  projectPixelToScene3D,
} from '../engine/motionTracker';
import {
  buildCombinedSceneGeometry,
  CAPTURE_FOV_DEG,
  computeFrameWorldTransform,
  extractIncrementalLivePoints,
  type CombinedViewGroup,
} from '../engine/sceneFusion';

interface Viewport3DProps {
  frame: DepthFrame | null;
  combinedFrames?: DepthFrame[] | null;
  motionTrack?: MotionTrackData | null;
  showMotionOverlay?: boolean;
  activeFrameIndex?: number;
  followCaptureCamera?: boolean;
  showPathOverlay?: boolean;
  livePointCloudPreview?: boolean;
  liveSensorQuatRef?: React.MutableRefObject<THREE.Quaternion | null>;
  onUserCameraTakeover?: () => void;
  settings: ReconstructionSettings;
  touchMode: TouchControlMode;
  cameraAction: CameraAction | null;
  onStatsChange: (stats: SceneStats) => void;
  /** Covered by something that needs the memory: the drawing area is given back until this ends */
  resting?: boolean;
}

interface CameraGoal {
  position: THREE.Vector3;
  target: THREE.Vector3;
}

const WORLD_UP = new THREE.Vector3(0, 1, 0);

/** Stands the scene upright: orbiting, the grid and the preset views all follow this direction. */
function setSceneUp(camera: THREE.Camera, controls: OrbitControls, grid: THREE.Group, up?: [number, number, number]): void {
  const dir = up ? new THREE.Vector3(...up).normalize() : WORLD_UP.clone();
  if (camera.up.distanceTo(dir) < 1e-5) return;
  camera.up.copy(dir);
  // OrbitControls reads the up direction only when it is created, so refresh its copy
  const inner = controls as unknown as { _quat: THREE.Quaternion; _quatInverse: THREE.Quaternion };
  inner._quat.setFromUnitVectors(dir, WORLD_UP);
  inner._quatInverse.copy(inner._quat).invert();
  grid.quaternion.setFromUnitVectors(WORLD_UP, dir);
}

const PRESET_VIEWS: Record<CameraPreset, { pos: [number, number, number]; target: [number, number, number] }> = {
  front: { pos: [0, 0.05, 4.35], target: [0, 0, 0.08] },
  studio: { pos: [1.55, 0.55, 3.85], target: [0, 0, 0.1] },
  top: { pos: [0, 3.65, 1.85], target: [0, 0, 0] },
  side: { pos: [3.65, 0.35, 1.8], target: [0, 0, 0.1] },
  reset: { pos: [1.1, 0.32, 4.1], target: [0, 0, 0.08] },
};

// Pre-allocated math helpers outside render loop to avoid per-frame GC
const _tmpOffset = new THREE.Vector3();
const _tmpForward = new THREE.Vector3();
const _tmpRight = new THREE.Vector3();
const _tmpUp = new THREE.Vector3();
const _tmpSpherical = new THREE.Spherical();
const _tmpLiveBack = new THREE.Vector3();
const _tmpLiveRight = new THREE.Vector3();
const _tmpLiveUp = new THREE.Vector3();
const _tmpLiveCenter = new THREE.Vector3();
const _tmpLiveHalf = new THREE.Vector3();
const _tmpLiveTarget = new THREE.Vector3();
const _tmpLiveGoal = new THREE.Vector3();
const _worldUpVec = new THREE.Vector3(0, 1, 0);

const LIVE_POOL_CAP = 280_000;

function createCircularPointSprite(): THREE.CanvasTexture {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const half = size / 2;
    const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
    grad.addColorStop(0, 'rgba(255,255,255,1)');
    grad.addColorStop(0.68, 'rgba(255,255,255,0.96)');
    grad.addColorStop(0.86, 'rgba(255,255,255,0.45)');
    grad.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createContactShadowTexture(): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const half = size / 2;
    const grad = ctx.createRadialGradient(half, half, 8, half, half, half);
    grad.addColorStop(0, 'rgba(0, 0, 0, 0.58)');
    grad.addColorStop(0.5, 'rgba(0, 0, 0, 0.26)');
    grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(canvas);
  return tex;
}

function detectSoftwareWebGL(): boolean {
  const gl = document.createElement('canvas').getContext('webgl2');
  if (!gl) return true;
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
  const gpu = String(gl.getParameter(param) ?? '');
  gl.getExtension('WEBGL_lose_context')?.loseContext();
  return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
}

/**
 * Fused models take each triangle's detail from one photo. This levels brightness and white balance
 * across photo borders, and shows blended vertex color where no photo saw the surface.
 */
function applyFusionTint(mat: THREE.MeshPhysicalMaterial): void {
  mat.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        '#include <common>\nattribute vec4 fusionTint;\nattribute vec3 fusionBase;\nvarying vec4 vFusionTint;\nvarying vec3 vFusionBase;'
      )
      .replace(
        '#include <begin_vertex>',
        '#include <begin_vertex>\nvFusionTint = fusionTint;\nvFusionBase = fusionBase;'
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        '#include <common>\nvarying vec4 vFusionTint;\nvarying vec3 vFusionBase;'
      )
      .replace(
        '#include <map_fragment>',
        `#ifdef USE_MAP
          diffuseColor.rgb *= mix(vFusionBase, texture2D(map, vMapUv).rgb * vFusionTint.rgb, vFusionTint.a);
        #endif`
      )
      .replace(
        '#include <emissivemap_fragment>',
        `#ifdef USE_EMISSIVEMAP
          totalEmissiveRadiance *= mix(vFusionBase, texture2D(emissiveMap, vEmissiveMapUv).rgb * vFusionTint.rgb, vFusionTint.a);
        #endif`
      );
  };
  mat.customProgramCacheKey = () => 'fusion-tint-v1';
}

export const Viewport3D: React.FC<Viewport3DProps> = ({
  frame,
  combinedFrames = null,
  motionTrack = null,
  showMotionOverlay = true,
  activeFrameIndex = 0,
  followCaptureCamera = false,
  showPathOverlay = false,
  livePointCloudPreview = false,
  liveSensorQuatRef,
  onUserCameraTakeover,
  settings,
  touchMode,
  cameraAction,
  onStatsChange,
  resting = false,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [contextLost, setContextLost] = useState(false);

  const onStatsChangeRef = useRef(onStatsChange);
  onStatsChangeRef.current = onStatsChange;
  const restingRef = useRef(resting);
  restingRef.current = resting;

  const onUserCameraTakeoverRef = useRef(onUserCameraTakeover);
  onUserCameraTakeoverRef.current = onUserCameraTakeover;

  const followCaptureRef = useRef(followCaptureCamera);
  followCaptureRef.current = followCaptureCamera;

  const livePreviewActiveRef = useRef(livePointCloudPreview);
  livePreviewActiveRef.current = livePointCloudPreview;

  const liveSensorQuatPropRef = useRef(liveSensorQuatRef);
  liveSensorQuatPropRef.current = liveSensorQuatRef;

  // Store Three.js scene objects in a stable ref so React updates never tear down WebGL
  const engineRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    geometry: THREE.BufferGeometry;
    mesh: THREE.Mesh;
    meshMaterial: THREE.MeshPhysicalMaterial;
    hdFrontMaterial: THREE.MeshPhysicalMaterial;
    hdTexture: THREE.Texture | null;
    hdTextureUrl: string | null;
    combinedHdMaterials: THREE.MeshPhysicalMaterial[];
    combinedHdTextures: (THREE.Texture | null)[];
    combinedHdKey: string;
    combinedExposureGains: [number, number, number][] | null;
    points: THREE.Points;
    pointsMaterial: THREE.PointsMaterial;
    wireframeMesh: THREE.Mesh;
    wireframeMaterial: THREE.MeshBasicMaterial;
    gridGroup: THREE.Group;
    capturePathLine: THREE.Line;
    captureFrustum: THREE.LineSegments;
    requestRender: () => void;
    cameraGoal: CameraGoal | null;
    isSoftwareGl: boolean;
    lastDims: { w: number; h: number };
    lastCombinedKey: string;
    builtColors: Float32Array | null;
    builtDepthColors: Float32Array | null;
    builtIndices: Uint32Array | null;
    builtViewGroups: CombinedViewGroup[] | null;
    hasCombinedHdTextures: boolean;
    hasSingleHdTexture: boolean;
    singleBaseCount: number;
    isCombinedMode: boolean;
    showingDepthColors: boolean;
    activeIndexMode: '' | 'livePoints' | 'combinedHd' | 'singleHd' | 'vertexColor';
    livePoolActive: boolean;
    liveUploadedFrames: number;
    livePointCount: number;
    liveFirstFrame: DepthFrame | null;
    liveGeoKey: string;
    liveBBox: THREE.Box3;
    liveBSphere: THREE.Sphere;
    liveUserOrbiting: boolean;
    // 3D Motion Tracked Object & Spatial Trajectory Overlay
    motionObjGeometry: THREE.BufferGeometry;
    motionObjMaterial: THREE.MeshPhysicalMaterial;
    motionObjMesh: THREE.Mesh;
    motionObjPoints: THREE.Points;
    motionObjWireframe: THREE.Mesh;
    motionOverlayGroup: THREE.Group;
    motionPathMesh: THREE.Mesh | null;
    motionPathMat: THREE.MeshBasicMaterial;
    motionWaypoints: THREE.InstancedMesh | null;
    motionWaypointGeo: THREE.SphereGeometry;
    motionWaypointMat: THREE.MeshBasicMaterial;
    motionBBoxLines: THREE.LineSegments;
    motionDropLine: THREE.Line;
    motionGroundRing: THREE.Mesh;
    motionVelocityArrow: THREE.ArrowHelper;
    motionCentroids: THREE.Vector3[];
    hasMotionTrack: boolean;
  } | null>(null);

  // Initialize Three.js WebGL studio once on mount
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = detectSoftwareWebGL();
    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
      alpha: false,
    });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.NeutralToneMapping;
    renderer.toneMappingExposure = 1.12;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    const canvasEl = renderer.domElement;
    canvasEl.style.display = 'block';
    canvasEl.style.width = '100%';
    canvasEl.style.height = '100%';
    canvasEl.style.touchAction = 'none';

    // Guard Three.js OrbitControls multi-touch pointer capture bug on mobile Chrome:
    // lifting finger 1 before finger 2 calls releasePointerCapture(pointer2) for an
    // uncaptured pointer, throwing NotFoundError and wedging OrbitControls mid-gesture.
    const nativeSetPointerCapture = canvasEl.setPointerCapture?.bind(canvasEl);
    const nativeReleasePointerCapture = canvasEl.releasePointerCapture?.bind(canvasEl);
    if (nativeSetPointerCapture) {
      canvasEl.setPointerCapture = (pointerId: number) => {
        try {
          nativeSetPointerCapture(pointerId);
        } catch {
          // Ignore synthetic or already-ended pointer capture errors
        }
      };
    }
    if (nativeReleasePointerCapture) {
      canvasEl.releasePointerCapture = (pointerId: number) => {
        try {
          if (!canvasEl.hasPointerCapture || canvasEl.hasPointerCapture(pointerId)) {
            nativeReleasePointerCapture(pointerId);
          }
        } catch {
          // Ignore NotFoundError on secondary touch release
        }
      };
    }

    container.appendChild(canvasEl);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x090b0f);
    scene.fog = new THREE.FogExp2(0x090b0f, 0.02);

    // Subtle studio environment map (RoomEnvironment) without washing dark textures in grey glare
    const roomEnv = new RoomEnvironment();
    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    let envTarget = pmremGenerator.fromScene(roomEnv, 0.04);
    scene.environment = envTarget.texture;
    scene.environmentIntensity = 0.16;
    pmremGenerator.dispose();

    const camera = new THREE.PerspectiveCamera(CAPTURE_FOV_DEG, width / height, 0.05, 80);
    camera.position.set(1.1, 0.32, 4.1);

    const controls = new OrbitControls(camera, canvasEl);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.085;
    controls.enableRotate = true;
    controls.enableZoom = true;
    controls.enablePan = true;
    controls.screenSpacePanning = true;
    controls.minDistance = 0.25;
    controls.maxDistance = 16;
    controls.rotateSpeed = 0.95;
    controls.zoomSpeed = 1.05;
    controls.panSpeed = 1.15;
    controls.target.set(0, 0, 0.08);
    controls.touches = {
      ONE: THREE.TOUCH.ROTATE,
      TWO: THREE.TOUCH.DOLLY_PAN,
    };

    // Photogrammetry-calibrated studio rig: preserves true camera colors on dark objects
    // while keeping crisp 3D shading across relief and contours.
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.72);
    scene.add(ambientLight);

    const hemiLight = new THREE.HemisphereLight(0xf8fafc, 0x7a8596, 1.15);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfff7ed, 0.92);
    keyLight.position.set(3.2, 4.5, 4.2);
    if (!isSoftwareGl) {
      keyLight.castShadow = true;
      keyLight.shadow.mapSize.set(1024, 1024);
      keyLight.shadow.camera.near = 1;
      keyLight.shadow.camera.far = 18;
      keyLight.shadow.camera.left = -4;
      keyLight.shadow.camera.right = 4;
      keyLight.shadow.camera.top = 4;
      keyLight.shadow.camera.bottom = -4;
      keyLight.shadow.bias = -0.0005;
      keyLight.shadow.normalBias = 0.02;
    }
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xf8fafc, 0.70);
    fillLight.position.set(-3.2, 1.6, 4.0);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0xf1f5f9, 0.48);
    rimLight.position.set(-3.2, 2.4, -3.8);
    scene.add(rimLight);

    // Spatial studio floor grid & soft radial contact shadow
    const gridGroup = new THREE.Group();
    const studioGrid = new THREE.GridHelper(12, 24, 0x22d3ee, 0x1e2533);
    studioGrid.position.y = -1.52;
    const gridMats = Array.isArray(studioGrid.material)
      ? studioGrid.material
      : [studioGrid.material];
    for (const m of gridMats) {
      m.transparent = true;
      m.opacity = 0.24;
      m.depthWrite = false;
    }
    gridGroup.add(studioGrid);

    const shadowTex = createContactShadowTexture();
    const shadowPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(5.2, 3.8),
      new THREE.MeshBasicMaterial({
        map: shadowTex,
        transparent: true,
        depthWrite: false,
        opacity: 0.55,
      })
    );
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.position.y = -1.54;
    gridGroup.add(shadowPlane);
    scene.add(gridGroup);

    // Reusable BufferGeometry shared across Mesh, Point Cloud, and Wireframe
    const geometry = new THREE.BufferGeometry();

    const meshMaterial = new THREE.MeshPhysicalMaterial({
      vertexColors: true,
      roughness: 0.86,
      metalness: 0,
      clearcoat: 0,
      clearcoatRoughness: 0.5,
      envMapIntensity: 0.14,
      side: THREE.DoubleSide,
    });
    const hdFrontMaterial = new THREE.MeshPhysicalMaterial({
      vertexColors: true,
      roughness: 0.86,
      metalness: 0,
      clearcoat: 0,
      clearcoatRoughness: 0.5,
      envMapIntensity: 0.14,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geometry, meshMaterial);
    // Avoid self-shadowing acne blotches on thin double-sided depth scan surfaces
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    scene.add(mesh);

    const pointSprite = createCircularPointSprite();
    const pointsMaterial = new THREE.PointsMaterial({
      size: 0.032,
      vertexColors: true,
      sizeAttenuation: true,
      map: pointSprite,
      alphaTest: 0.22,
      transparent: false,
    });
    const points = new THREE.Points(geometry, pointsMaterial);
    points.visible = false;
    scene.add(points);

    const wireframeMaterial = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.48,
      depthWrite: false,
    });
    const wireframeMesh = new THREE.Mesh(geometry, wireframeMaterial);
    wireframeMesh.visible = false;
    scene.add(wireframeMesh);

    // Subtle capture camera trajectory path & active camera frustum visualizer (for Combined 3D Scene mode)
    const capturePathGeo = new THREE.BufferGeometry();
    const capturePathMat = new THREE.LineBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.65,
    });
    const capturePathLine = new THREE.Line(capturePathGeo, capturePathMat);
    capturePathLine.visible = false;
    scene.add(capturePathLine);

    // Small sleek wireframe camera frustum pyramid pointing along -Z
    const fw = 0.22;
    const fh = 0.16;
    const fd = 0.34;
    const frustumVerts = new Float32Array([
      0, 0, 0, -fw, fh, -fd,
      0, 0, 0, fw, fh, -fd,
      0, 0, 0, fw, -fh, -fd,
      0, 0, 0, -fw, -fh, -fd,
      -fw, fh, -fd, fw, fh, -fd,
      fw, fh, -fd, fw, -fh, -fd,
      fw, -fh, -fd, -fw, -fh, -fd,
      -fw, -fh, -fd, -fw, fh, -fd,
    ]);
    const frustumGeo = new THREE.BufferGeometry();
    frustumGeo.setAttribute('position', new THREE.BufferAttribute(frustumVerts, 3));
    const frustumMat = new THREE.LineBasicMaterial({
      color: 0xf8fafc,
      transparent: true,
      opacity: 0.9,
    });
    const captureFrustum = new THREE.LineSegments(frustumGeo, frustumMat);
    captureFrustum.visible = false;
    scene.add(captureFrustum);

    // Dynamic 3D Motion Tracked Object (rendered inside the locked static 3D scene)
    const motionObjGeometry = new THREE.BufferGeometry();
    const motionObjMaterial = new THREE.MeshPhysicalMaterial({
      vertexColors: true,
      roughness: 0.72,
      metalness: 0.05,
      clearcoat: 0.15,
      clearcoatRoughness: 0.35,
      envMapIntensity: 0.25,
      side: THREE.DoubleSide,
    });
    const motionObjMesh = new THREE.Mesh(motionObjGeometry, motionObjMaterial);
    motionObjMesh.visible = false;
    scene.add(motionObjMesh);

    const motionObjPoints = new THREE.Points(motionObjGeometry, pointsMaterial);
    motionObjPoints.visible = false;
    scene.add(motionObjPoints);

    const motionObjWireframe = new THREE.Mesh(motionObjGeometry, wireframeMaterial);
    motionObjWireframe.visible = false;
    scene.add(motionObjWireframe);

    // 3D Spatial Trajectory Overlay Group (path tube, 10 FPS waypoints, 3D bbox, drop-line, velocity vector)
    const motionOverlayGroup = new THREE.Group();
    motionOverlayGroup.visible = false;
    scene.add(motionOverlayGroup);

    const motionPathMat = new THREE.MeshBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.88,
    });
    const motionWaypointGeo = new THREE.SphereGeometry(0.028, 12, 10);
    const motionWaypointMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
    });

    const motionBBoxGeo = new THREE.BufferGeometry();
    motionBBoxGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(24 * 3), 3));
    const motionBBoxMat = new THREE.LineBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.92,
    });
    const motionBBoxLines = new THREE.LineSegments(motionBBoxGeo, motionBBoxMat);
    motionOverlayGroup.add(motionBBoxLines);

    const motionDropGeo = new THREE.BufferGeometry();
    motionDropGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
    const motionDropMat = new THREE.LineBasicMaterial({
      color: 0xfbbf24,
      transparent: true,
      opacity: 0.75,
    });
    const motionDropLine = new THREE.Line(motionDropGeo, motionDropMat);
    motionOverlayGroup.add(motionDropLine);

    const motionRingGeo = new THREE.RingGeometry(0.045, 0.082, 24);
    const motionRingMat = new THREE.MeshBasicMaterial({
      color: 0xfbbf24,
      transparent: true,
      opacity: 0.82,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const motionGroundRing = new THREE.Mesh(motionRingGeo, motionRingMat);
    motionGroundRing.rotation.x = -Math.PI / 2;
    motionOverlayGroup.add(motionGroundRing);

    const motionVelocityArrow = new THREE.ArrowHelper(
      new THREE.Vector3(1, 0, 0),
      new THREE.Vector3(0, 0, 0),
      0.35,
      0xfbbf24,
      0.11,
      0.065
    );
    motionVelocityArrow.visible = false;
    motionOverlayGroup.add(motionVelocityArrow);

    // Coalesced on-demand render loop with software-WebGL afterDraw pacing
    let frameId = 0;
    let renderBusy = false;
    let renderDirty = false;
    let disposed = false;
    let lastTimestamp = performance.now();

    const afterDraw = (cb: () => void) => {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      const sync = gl.fenceSync?.(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      if (!sync) {
        frameId = window.setTimeout(cb, 80);
        return;
      }
      gl.flush();
      const poll = () => {
        if (disposed) {
          gl.deleteSync(sync);
          return;
        }
        const status = gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (status === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    };

    const requestRender = () => {
      if (disposed) return;
      if (renderBusy) {
        renderDirty = true;
        return;
      }
      renderBusy = true;
      frameId = window.requestAnimationFrame((now) => {
        if (disposed) return;
        renderDirty = false;
        const dt = Math.min(0.05, Math.max(0.001, (now - lastTimestamp) / 1000));
        lastTimestamp = now;

        const eng = engineRef.current;
        let needsFollowUp = false;

        try {
          // Continuous 60 FPS live IMU camera & frustum glide during Live Scan
          if (livePreviewActiveRef.current && eng && eng.livePoolActive) {
            needsFollowUp = true;
            const liveQuat = liveSensorQuatPropRef.current?.current;
            if (
              liveQuat &&
              Number.isFinite(liveQuat.x) &&
              Number.isFinite(liveQuat.y) &&
              Number.isFinite(liveQuat.z) &&
              Number.isFinite(liveQuat.w) &&
              liveQuat.lengthSq() > 1e-6
            ) {
              const slerpAlpha = 1 - Math.exp(-16 * dt);
              eng.captureFrustum.quaternion.slerp(liveQuat, slerpAlpha);

              if (!eng.liveUserOrbiting && !eng.liveBBox.isEmpty()) {
                eng.liveBBox.getCenter(_tmpLiveCenter);
                eng.liveBBox.getSize(_tmpLiveHalf).multiplyScalar(0.5);

                _tmpLiveBack.set(0, 0, 1).applyQuaternion(liveQuat).normalize();
                const upRef = Math.abs(_tmpLiveBack.dot(_worldUpVec)) > 0.96 ? _tmpLiveUp.set(0, 1, 0).applyQuaternion(liveQuat) : _worldUpVec;
                _tmpLiveRight.crossVectors(upRef, _tmpLiveBack).normalize();
                _tmpLiveUp.crossVectors(_tmpLiveBack, _tmpLiveRight).normalize();

                const extR =
                  Math.abs(_tmpLiveRight.x) * _tmpLiveHalf.x +
                  Math.abs(_tmpLiveRight.y) * _tmpLiveHalf.y +
                  Math.abs(_tmpLiveRight.z) * _tmpLiveHalf.z;
                const extU =
                  Math.abs(_tmpLiveUp.x) * _tmpLiveHalf.x +
                  Math.abs(_tmpLiveUp.y) * _tmpLiveHalf.y +
                  Math.abs(_tmpLiveUp.z) * _tmpLiveHalf.z;
                const extB =
                  Math.abs(_tmpLiveBack.x) * _tmpLiveHalf.x +
                  Math.abs(_tmpLiveBack.y) * _tmpLiveHalf.y +
                  Math.abs(_tmpLiveBack.z) * _tmpLiveHalf.z;

                const vFovRad = THREE.MathUtils.degToRad(camera.fov);
                const tanHalfV = Math.tan(vFovRad * 0.5);
                const tanHalfH = tanHalfV * Math.max(0.35, camera.aspect);
                const distV = extU / Math.max(0.1, tanHalfV * 0.54);
                const distH = extR / Math.max(0.1, tanHalfH * 0.84);
                const pullback = Math.max(distV, distH, 1.5) + extB * 1.05;
                const verticalLiftOffset = pullback * tanHalfV * 0.28;

                _tmpLiveTarget.copy(_tmpLiveCenter).addScaledVector(_tmpLiveUp, -verticalLiftOffset);
                _tmpLiveGoal.copy(_tmpLiveTarget).addScaledVector(_tmpLiveBack, pullback);

                const liveLambda = 9.5;
                camera.position.x = THREE.MathUtils.damp(camera.position.x, _tmpLiveGoal.x, liveLambda, dt);
                camera.position.y = THREE.MathUtils.damp(camera.position.y, _tmpLiveGoal.y, liveLambda, dt);
                camera.position.z = THREE.MathUtils.damp(camera.position.z, _tmpLiveGoal.z, liveLambda, dt);
                controls.target.x = THREE.MathUtils.damp(controls.target.x, _tmpLiveTarget.x, liveLambda, dt);
                controls.target.y = THREE.MathUtils.damp(controls.target.y, _tmpLiveTarget.y, liveLambda, dt);
                controls.target.z = THREE.MathUtils.damp(controls.target.z, _tmpLiveTarget.z, liveLambda, dt);
                eng.cameraGoal = null;
              }
            }
          }

          // Smooth exponential damping for camera preset & pan/tilt button transitions
          if (eng?.cameraGoal) {
            const lambda = 9.5;
            camera.position.x = THREE.MathUtils.damp(camera.position.x, eng.cameraGoal.position.x, lambda, dt);
            camera.position.y = THREE.MathUtils.damp(camera.position.y, eng.cameraGoal.position.y, lambda, dt);
            camera.position.z = THREE.MathUtils.damp(camera.position.z, eng.cameraGoal.position.z, lambda, dt);
            controls.target.x = THREE.MathUtils.damp(controls.target.x, eng.cameraGoal.target.x, lambda, dt);
            controls.target.y = THREE.MathUtils.damp(controls.target.y, eng.cameraGoal.target.y, lambda, dt);
            controls.target.z = THREE.MathUtils.damp(controls.target.z, eng.cameraGoal.target.z, lambda, dt);

            const posDist = camera.position.distanceTo(eng.cameraGoal.position);
            const tgtDist = controls.target.distanceTo(eng.cameraGoal.target);
            if (posDist < 0.006 && tgtDist < 0.006) {
              camera.position.copy(eng.cameraGoal.position);
              controls.target.copy(eng.cameraGoal.target);
              eng.cameraGoal = null;
            } else {
              needsFollowUp = true;
            }

            // Flush any residual OrbitControls inertia so button transitions never fight prior drag velocity
            const prevDamping = controls.enableDamping;
            controls.enableDamping = false;
            controls.update();
            controls.enableDamping = prevDamping;
          } else {
            const dampingChanged = controls.update();
            if (dampingChanged && controls.enableDamping) {
              needsFollowUp = true;
            }
          }

          if (!restingRef.current) renderer.render(scene, camera);
        } catch (renderErr) {
          console.error('Viewport render frame skipped:', renderErr);
        }

        const done = () => {
          if (disposed) return;
          renderBusy = false;
          if (renderDirty || needsFollowUp) {
            requestRender();
          }
        };

        if (isSoftwareGl) {
          afterDraw(done);
        } else {
          done();
        }
      });
    };

    // Cancel any scripted camera transition immediately when user grabs controls
    const handleControlsStart = () => {
      if (engineRef.current) {
        engineRef.current.cameraGoal = null;
        if (livePreviewActiveRef.current) {
          engineRef.current.liveUserOrbiting = true;
        }
      }
      if (followCaptureRef.current) {
        onUserCameraTakeoverRef.current?.();
      }
    };
    const handleControlsChange = () => {
      requestRender();
    };
    controls.addEventListener('start', handleControlsStart);
    controls.addEventListener('change', handleControlsChange);

    // Recover OrbitControls cleanly if mobile OS interrupts a touch gesture (edge swipe / tab switch)
    const handlePointerRecovery = () => {
      const ctrl = controls as unknown as {
        _pointers?: number[];
        _pointerPositions?: Record<number, THREE.Vector2>;
        state?: number;
      };
      if (ctrl._pointers && ctrl._pointers.length > 0) {
        ctrl._pointers.length = 0;
        if (ctrl._pointerPositions) ctrl._pointerPositions = {};
        if (typeof ctrl.state === 'number') ctrl.state = -1;
        controls.update();
        requestRender();
      }
    };
    window.addEventListener('blur', handlePointerRecovery);
    window.addEventListener('pointercancel', handlePointerRecovery);

    // WebGL context loss safety & full GPU resource restoration
    const onContextLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const onContextRestored = () => {
      setContextLost(false);
      const eng = engineRef.current;
      if (eng) {
        try {
          envTarget.dispose();
          const pmrem = new THREE.PMREMGenerator(renderer);
          envTarget = pmrem.fromScene(roomEnv, 0.04);
          scene.environment = envTarget.texture;
          pmrem.dispose();
        } catch {
          // Ignore PMREM error during partial restore
        }
        pointSprite.needsUpdate = true;
        shadowTex.needsUpdate = true;
        if (eng.hdTexture) eng.hdTexture.needsUpdate = true;
        for (const t of eng.combinedHdTextures) {
          if (t) t.needsUpdate = true;
        }
        for (const attr of Object.values(eng.geometry.attributes)) {
          if (attr && 'needsUpdate' in attr) {
            (attr as THREE.BufferAttribute).needsUpdate = true;
          }
        }
        const idxAttr = eng.geometry.getIndex();
        if (idxAttr) idxAttr.needsUpdate = true;
        eng.meshMaterial.needsUpdate = true;
        eng.hdFrontMaterial.needsUpdate = true;
        eng.motionObjMaterial.needsUpdate = true;
        for (const m of eng.combinedHdMaterials) m.needsUpdate = true;
        for (const attr of Object.values(eng.motionObjGeometry.attributes)) {
          if (attr && 'needsUpdate' in attr) {
            (attr as THREE.BufferAttribute).needsUpdate = true;
          }
        }
        const mIdxAttr = eng.motionObjGeometry.getIndex();
        if (mIdxAttr) mIdxAttr.needsUpdate = true;
      }
      requestRender();
    };
    renderer.domElement.addEventListener('webglcontextlost', onContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

    const resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const w = Math.max(1, Math.floor(entry.contentRect.width));
      const h = Math.max(1, Math.floor(entry.contentRect.height));
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      if (restingRef.current) return;
      renderer.setSize(w, h);
      requestRender();
    });
    resizeObserver.observe(container);

    engineRef.current = {
      renderer,
      scene,
      camera,
      controls,
      geometry,
      mesh,
      meshMaterial,
      hdFrontMaterial,
      hdTexture: null,
      hdTextureUrl: null,
      combinedHdMaterials: [],
      combinedHdTextures: [],
      combinedHdKey: '',
      combinedExposureGains: null,
      points,
      pointsMaterial,
      wireframeMesh,
      wireframeMaterial,
      gridGroup,
      capturePathLine,
      captureFrustum,
      requestRender,
      cameraGoal: null,
      isSoftwareGl,
      lastDims: { w: 0, h: 0 },
      lastCombinedKey: '',
      builtColors: null,
      builtDepthColors: null,
      builtIndices: null,
      builtViewGroups: null,
      hasCombinedHdTextures: false,
      hasSingleHdTexture: false,
      singleBaseCount: 0,
      isCombinedMode: false,
      showingDepthColors: false,
      activeIndexMode: '',
      livePoolActive: false,
      liveUploadedFrames: 0,
      livePointCount: 0,
      liveFirstFrame: null,
      liveGeoKey: '',
      liveBBox: new THREE.Box3(),
      liveBSphere: new THREE.Sphere(),
      liveUserOrbiting: false,
      motionObjGeometry,
      motionObjMaterial,
      motionObjMesh,
      motionObjPoints,
      motionObjWireframe,
      motionOverlayGroup,
      motionPathMesh: null,
      motionPathMat,
      motionWaypoints: null,
      motionWaypointGeo,
      motionWaypointMat,
      motionBBoxLines,
      motionDropLine,
      motionGroundRing,
      motionVelocityArrow,
      motionCentroids: [],
      hasMotionTrack: false,
    };

    requestRender();

    return () => {
      disposed = true;
      window.cancelAnimationFrame(frameId);
      window.clearTimeout(frameId);
      resizeObserver.disconnect();
      window.removeEventListener('blur', handlePointerRecovery);
      window.removeEventListener('pointercancel', handlePointerRecovery);
      controls.removeEventListener('start', handleControlsStart);
      controls.removeEventListener('change', handleControlsChange);
      controls.dispose();
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);

      geometry.dispose();
      meshMaterial.dispose();
      hdFrontMaterial.dispose();
      engineRef.current?.hdTexture?.dispose();
      if (engineRef.current) {
        for (const t of engineRef.current.combinedHdTextures) t?.dispose();
        for (const m of engineRef.current.combinedHdMaterials) m.dispose();
        engineRef.current.motionPathMesh?.geometry.dispose();
        engineRef.current.motionWaypoints?.dispose();
      }
      motionObjGeometry.dispose();
      motionObjMaterial.dispose();
      motionPathMat.dispose();
      motionWaypointGeo.dispose();
      motionWaypointMat.dispose();
      motionBBoxGeo.dispose();
      motionBBoxMat.dispose();
      motionDropGeo.dispose();
      motionDropMat.dispose();
      motionRingGeo.dispose();
      motionRingMat.dispose();
      motionVelocityArrow.dispose();
      pointsMaterial.dispose();
      wireframeMaterial.dispose();
      capturePathGeo.dispose();
      capturePathMat.dispose();
      frustumGeo.dispose();
      frustumMat.dispose();
      pointSprite.dispose();
      shadowTex.dispose();
      shadowPlane.geometry.dispose();
      (shadowPlane.material as THREE.Material).dispose();
      studioGrid.geometry.dispose();
      for (const m of gridMats) m.dispose();
      envTarget.dispose();
      roomEnv.dispose();
      renderer.dispose();

      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      engineRef.current = null;
    };
  }, []);

  useEffect(() => {
    const eng = engineRef.current;
    const container = mountRef.current;
    if (!eng || !container || !resting) return;
    eng.renderer.setSize(1, 1, false);
    return () => {
      eng.renderer.setSize(Math.max(1, container.clientWidth), Math.max(1, container.clientHeight));
      eng.requestRender();
    };
  }, [resting]);

  // Update touch gesture mode (1-finger Orbit/Tilt vs 1-finger Pan for mobile ease of use)
  useEffect(() => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.controls.touches = {
      ONE: touchMode === 'pan' ? THREE.TOUCH.PAN : THREE.TOUCH.ROTATE,
      TWO: touchMode === 'pan' ? THREE.TOUCH.DOLLY_ROTATE : THREE.TOUCH.DOLLY_PAN,
    };
    eng.controls.mouseButtons = {
      LEFT: touchMode === 'pan' ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE,
      MIDDLE: THREE.MOUSE.DOLLY,
      RIGHT: touchMode === 'pan' ? THREE.MOUSE.ROTATE : THREE.MOUSE.PAN,
    };
    eng.controls.update();
  }, [touchMode]);

  const isCombinedScene = Boolean(combinedFrames && combinedFrames.length >= 1);
  // In combined mode, ignore single-frame timeline changes so scrubbing/playing NEVER rebuilds the 3D scene!
  const activeSingleFrame = isCombinedScene ? null : frame;

  const displayStateRef = useRef({
    viewMode: settings.viewMode,
    shadingFinish: settings.shadingFinish,
    showGrid: settings.showGrid,
    pointSize: settings.pointSize,
    showPathOverlay,
    livePointCloudPreview,
  });
  displayStateRef.current = {
    viewMode: settings.viewMode,
    shadingFinish: settings.shadingFinish,
    showGrid: settings.showGrid,
    pointSize: settings.pointSize,
    showPathOverlay,
    livePointCloudPreview,
  };

  // Instant (<1ms) display, material, color-mode, index-group, and visibility sync — zero geometry rebuild!
  const syncDisplayAndMaterials = (forceIndexUpload: boolean) => {
    const eng = engineRef.current;
    if (!eng) return;

    const disp = displayStateRef.current;
    if (eng.livePoolActive) {
      if (!disp.livePointCloudPreview) {
        // Wait for Effect 1 to release the dynamic live point pool before rebinding standard mesh buffers
        return;
      }
      eng.mesh.visible = false;
      eng.points.visible = true;
      eng.wireframeMesh.visible = false;
      eng.gridGroup.visible = disp.showGrid;
      eng.capturePathLine.visible = disp.showPathOverlay;
      if (eng.scene.fog instanceof THREE.FogExp2) {
        eng.scene.fog.density = 0.01;
      }
      const effectivePointSize = Math.max(disp.pointSize, 3.8);
      eng.pointsMaterial.size = effectivePointSize * 0.0125;
      eng.requestRender();
      return;
    }

    if (!eng.builtColors || !eng.builtDepthColors || !eng.builtIndices) return;
    const { geometry } = eng;
    const showPointCloudOnly = disp.livePointCloudPreview && eng.isCombinedMode;

    // 1. Swap vertex color buffer only when switching to/from Depth Map mode
    const wantDepthColors = disp.viewMode === 'depth' && !disp.livePointCloudPreview;
    if (forceIndexUpload || wantDepthColors !== eng.showingDepthColors) {
      const colAttr = geometry.getAttribute('color') as THREE.BufferAttribute | undefined;
      const targetColors = wantDepthColors ? eng.builtDepthColors : eng.builtColors;
      if (colAttr && colAttr.array.length === targetColors.length) {
        (colAttr.array as Float32Array).set(targetColors);
        colAttr.needsUpdate = true;
      } else {
        geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(targetColors), 3));
      }
      eng.showingDepthColors = wantDepthColors;
    }

    // 2. Update triangle index buffer & material groups only when geometry rebuilt or mode switched
    const useCombinedHdTextures = Boolean(
      eng.hasCombinedHdTextures &&
        disp.viewMode !== 'depth' &&
        eng.builtViewGroups &&
        eng.builtViewGroups.length > 0 &&
        eng.combinedHdMaterials.length > 0
    );
    const useHdFrontTexture = Boolean(eng.hasSingleHdTexture && disp.viewMode !== 'depth');

    const nextIndexMode: 'livePoints' | 'combinedHd' | 'singleHd' | 'vertexColor' = showPointCloudOnly
      ? 'livePoints'
      : useCombinedHdTextures
        ? 'combinedHd'
        : useHdFrontTexture
          ? 'singleHd'
          : 'vertexColor';

    if (forceIndexUpload || nextIndexMode !== eng.activeIndexMode) {
      if (nextIndexMode === 'livePoints') {
        geometry.clearGroups();
        geometry.setIndex(null);
        eng.mesh.material = eng.meshMaterial;
      } else if (nextIndexMode === 'combinedHd' && eng.builtViewGroups) {
        geometry.setIndex(new THREE.BufferAttribute(eng.builtIndices, 1));
        geometry.clearGroups();
        for (const grp of eng.builtViewGroups) {
          if (grp.count > 0 && grp.frameIndex < eng.combinedHdMaterials.length) {
            geometry.addGroup(grp.start, grp.count, grp.frameIndex);
          }
        }
        eng.mesh.material = eng.combinedHdMaterials;
      } else if (nextIndexMode === 'singleHd') {
        const baseCount = eng.singleBaseCount;
        const srcIdx = eng.builtIndices;
        let frontTris = 0;
        for (let t = 0; t < srcIdx.length; t += 3) {
          if (srcIdx[t] < baseCount && srcIdx[t + 1] < baseCount && srcIdx[t + 2] < baseCount) {
            frontTris++;
          }
        }
        const frontLen = frontTris * 3;
        const backLen = srcIdx.length - frontLen;
        const grouped = new Uint32Array(srcIdx.length);
        let fPos = 0;
        let bPos = frontLen;
        for (let t = 0; t < srcIdx.length; t += 3) {
          const a = srcIdx[t];
          const b = srcIdx[t + 1];
          const c = srcIdx[t + 2];
          if (a < baseCount && b < baseCount && c < baseCount) {
            grouped[fPos++] = a;
            grouped[fPos++] = b;
            grouped[fPos++] = c;
          } else {
            grouped[bPos++] = a;
            grouped[bPos++] = b;
            grouped[bPos++] = c;
          }
        }
        geometry.setIndex(new THREE.BufferAttribute(grouped, 1));
        geometry.clearGroups();
        if (frontLen > 0) geometry.addGroup(0, frontLen, 0);
        if (backLen > 0) geometry.addGroup(frontLen, backLen, 1);
        eng.mesh.material = [eng.hdFrontMaterial, eng.meshMaterial];
      } else {
        geometry.clearGroups();
        geometry.setIndex(new THREE.BufferAttribute(eng.builtIndices, 1));
        eng.mesh.material = eng.meshMaterial;
      }
      geometry.setDrawRange(0, Infinity);
      eng.activeIndexMode = nextIndexMode;
    }

    // 3. Instant visibility, PBR finish, exposure gains, fog, and point size updates
    eng.mesh.visible =
      !showPointCloudOnly &&
      (disp.viewMode === 'mesh' || disp.viewMode === 'depth' || disp.viewMode === 'wireframe');
    eng.points.visible = showPointCloudOnly || disp.viewMode === 'points';
    eng.wireframeMesh.visible = !showPointCloudOnly && disp.viewMode === 'wireframe';
    eng.gridGroup.visible = disp.showGrid;
    eng.capturePathLine.visible = eng.isCombinedMode && disp.showPathOverlay;

    const wantTransparent = disp.viewMode === 'wireframe';
    const applyMaterialProps = (
      mat: THREE.MeshPhysicalMaterial,
      gain?: [number, number, number]
    ) => {
      const transpChanged = mat.transparent !== wantTransparent;
      mat.opacity = wantTransparent ? 0.35 : 1;
      mat.transparent = wantTransparent;

      const hasTex = Boolean(mat.map && !mat.vertexColors);
      const gR = gain ? gain[0] : 1;
      const gG = gain ? gain[1] : 1;
      const gB = gain ? gain[2] : 1;

      if (disp.shadingFinish === 'matte') {
        mat.roughness = 0.96;
        mat.metalness = 0;
        mat.clearcoat = 0;
        mat.envMapIntensity = 0.05;
        if (hasTex) {
          mat.emissive.setRGB(0.76 * gR, 0.76 * gG, 0.76 * gB);
          mat.emissiveIntensity = 1;
          mat.color.setRGB(0.28 * gR, 0.28 * gG, 0.28 * gB);
        } else {
          mat.emissive.setRGB(0, 0, 0);
          mat.color.setRGB(1, 1, 1);
        }
      } else if (disp.shadingFinish === 'gloss') {
        mat.roughness = 0.24;
        mat.metalness = 0.14;
        mat.clearcoat = 0.82;
        mat.clearcoatRoughness = 0.18;
        mat.envMapIntensity = 0.8;
        if (hasTex) {
          mat.emissive.setRGB(0.24 * gR, 0.24 * gG, 0.24 * gB);
          mat.emissiveIntensity = 1;
          mat.color.setRGB(0.8 * gR, 0.8 * gG, 0.8 * gB);
        } else {
          mat.emissive.setRGB(0, 0, 0);
          mat.color.setRGB(1, 1, 1);
        }
      } else {
        // Photogrammetry 'realistic': blends 58% true real-world photo emissive albedo with
        // 46% directional relief shading so dark browns never crush black while 3D bumps pop cleanly.
        mat.roughness = 0.88;
        mat.metalness = 0;
        mat.clearcoat = 0;
        mat.clearcoatRoughness = 0.5;
        mat.envMapIntensity = 0.12;
        if (hasTex) {
          mat.emissive.setRGB(0.58 * gR, 0.58 * gG, 0.58 * gB);
          mat.emissiveIntensity = 1;
          mat.color.setRGB(0.46 * gR, 0.46 * gG, 0.46 * gB);
        } else {
          mat.emissive.setRGB(0, 0, 0);
          mat.color.setRGB(1, 1, 1);
        }
      }
      // Only trigger shader recompilation when transparency pipeline state actually flips!
      if (transpChanged) {
        mat.needsUpdate = true;
      }
    };

    applyMaterialProps(eng.meshMaterial);
    applyMaterialProps(eng.hdFrontMaterial);
    applyMaterialProps(eng.motionObjMaterial);
    for (let mi = 0; mi < eng.combinedHdMaterials.length; mi++) {
      const mat = eng.combinedHdMaterials[mi];
      applyMaterialProps(mat, eng.combinedExposureGains?.[mi]);
    }
    if (eng.hasMotionTrack) {
      eng.motionObjMesh.visible =
        disp.viewMode === 'mesh' || disp.viewMode === 'depth' || disp.viewMode === 'wireframe';
      eng.motionObjPoints.visible = disp.viewMode === 'points';
      eng.motionObjWireframe.visible = disp.viewMode === 'wireframe';
    }

    if (eng.scene.fog instanceof THREE.FogExp2) {
      eng.scene.fog.density = showPointCloudOnly ? 0.006 : eng.isCombinedMode ? 0.006 : 0.02;
    }

    const effectivePointSize = showPointCloudOnly ? Math.max(disp.pointSize, 3.8) : disp.pointSize;
    eng.pointsMaterial.size = effectivePointSize * (showPointCloudOnly ? 0.0125 : 0.011);

    eng.requestRender();
  };

  const prevCombinedFramesRef = useRef<DepthFrame[] | null>(null);

  // Effect 1: Heavy 3D geometry rebuild — runs ONLY when frames or geometry-affecting settings change!
  useEffect(() => {
    const eng = engineRef.current;
    if (!eng) return;

    if (!isCombinedScene && !activeSingleFrame) {
      if (eng.livePoolActive) {
        eng.livePoolActive = false;
        eng.liveUploadedFrames = 0;
        eng.livePointCount = 0;
        eng.liveFirstFrame = null;
        eng.liveGeoKey = '';
        eng.liveUserOrbiting = false;
        eng.lastDims = { w: 0, h: 0 };
        eng.activeIndexMode = '';
        eng.geometry.setDrawRange(0, 0);
        eng.points.visible = false;
        eng.mesh.visible = false;
        eng.wireframeMesh.visible = false;
        eng.capturePathLine.visible = false;
        eng.captureFrustum.visible = false;
        eng.requestRender();
      }
      return;
    }

    const sameCombinedBatch =
      isCombinedScene &&
      !livePointCloudPreview &&
      prevCombinedFramesRef.current === combinedFrames;
    prevCombinedFramesRef.current = isCombinedScene ? (combinedFrames ?? null) : null;

    const runRebuild = () => {
      if (engineRef.current !== eng) return;
      try {
        const geoSettings = {
          depthScale: settings.depthScale,
          diffusionPasses: settings.diffusionPasses,
          edgeThreshold: settings.edgeThreshold,
          invertDepth: settings.invertDepth,
          autoBackside: settings.autoBackside,
          backsideDepth: settings.backsideDepth,
          fillHoles: settings.fillHoles,
          trimBackground: settings.trimBackground,
          fillHoleStrength: settings.fillHoleStrength,
          itemOnly: settings.itemOnly,
          engraving: settings.engraving,
        };

        // Ultra-fast O(1-frame) pre-allocated GPU live point pool path during Live Scan (zero VBO realloc!)
        if (livePointCloudPreview && isCombinedScene && combinedFrames && combinedFrames.length >= 1) {
          const { geometry } = eng;
          const geoKey = `${settings.depthScale.toFixed(3)}|${settings.edgeThreshold.toFixed(3)}|${settings.invertDepth ? 1 : 0}`;
          const needsPoolReset =
            !eng.livePoolActive ||
            eng.liveFirstFrame !== combinedFrames[0] ||
            eng.liveGeoKey !== geoKey ||
            combinedFrames.length < eng.liveUploadedFrames;

          if (needsPoolReset) {
            const posAttr = new THREE.BufferAttribute(new Float32Array(LIVE_POOL_CAP * 3), 3);
            const normAttr = new THREE.BufferAttribute(new Float32Array(LIVE_POOL_CAP * 3), 3);
            const uvAttr = new THREE.BufferAttribute(new Float32Array(LIVE_POOL_CAP * 2), 2);
            const colAttr = new THREE.BufferAttribute(new Float32Array(LIVE_POOL_CAP * 3), 3);
            posAttr.setUsage(THREE.DynamicDrawUsage);
            normAttr.setUsage(THREE.DynamicDrawUsage);
            uvAttr.setUsage(THREE.DynamicDrawUsage);
            colAttr.setUsage(THREE.DynamicDrawUsage);

            geometry.clearGroups();
            geometry.setIndex(null);
            geometry.setAttribute('position', posAttr);
            geometry.setAttribute('normal', normAttr);
            geometry.setAttribute('uv', uvAttr);
            geometry.setAttribute('color', colAttr);

            eng.livePoolActive = true;
            eng.liveUploadedFrames = 0;
            eng.livePointCount = 0;
            eng.liveFirstFrame = combinedFrames[0];
            eng.liveGeoKey = geoKey;
            eng.liveBBox.makeEmpty();
            eng.liveUserOrbiting = false;
            eng.isCombinedMode = true;
            eng.lastCombinedKey = 'combined';
            eng.activeIndexMode = 'livePoints';
            eng.mesh.material = eng.meshMaterial;
          }

          const posAttr = geometry.getAttribute('position') as THREE.BufferAttribute;
          const normAttr = geometry.getAttribute('normal') as THREE.BufferAttribute;
          const uvAttr = geometry.getAttribute('uv') as THREE.BufferAttribute;
          const colAttr = geometry.getAttribute('color') as THREE.BufferAttribute;
          const posArr = posAttr.array as Float32Array;
          const normArr = normAttr.array as Float32Array;
          const uvArr = uvAttr.array as Float32Array;
          const colArr = colAttr.array as Float32Array;

          const batchStart = eng.livePointCount;
          let appendedTotal = 0;

          for (let fi = eng.liveUploadedFrames; fi < combinedFrames.length; fi++) {
            const remaining = LIVE_POOL_CAP - eng.livePointCount;
            if (remaining <= 0) break;

            const chunk = extractIncrementalLivePoints(combinedFrames, fi, geoSettings, true);
            const toWrite = Math.min(chunk.pointCount, remaining);
            if (toWrite <= 0) continue;

            const dst = eng.livePointCount;
            if (toWrite === chunk.pointCount) {
              posArr.set(chunk.positions, dst * 3);
              normArr.set(chunk.normals, dst * 3);
              uvArr.set(chunk.uvs, dst * 2);
              colArr.set(chunk.colors, dst * 3);
            } else {
              posArr.set(chunk.positions.subarray(0, toWrite * 3), dst * 3);
              normArr.set(chunk.normals.subarray(0, toWrite * 3), dst * 3);
              uvArr.set(chunk.uvs.subarray(0, toWrite * 2), dst * 2);
              colArr.set(chunk.colors.subarray(0, toWrite * 3), dst * 3);
            }

            if (Number.isFinite(chunk.minX) && Number.isFinite(chunk.maxX)) {
              eng.liveBBox.min.x = Math.min(eng.liveBBox.min.x, chunk.minX);
              eng.liveBBox.min.y = Math.min(eng.liveBBox.min.y, chunk.minY);
              eng.liveBBox.min.z = Math.min(eng.liveBBox.min.z, chunk.minZ);
              eng.liveBBox.max.x = Math.max(eng.liveBBox.max.x, chunk.maxX);
              eng.liveBBox.max.y = Math.max(eng.liveBBox.max.y, chunk.maxY);
              eng.liveBBox.max.z = Math.max(eng.liveBBox.max.z, chunk.maxZ);
            }

            eng.livePointCount += toWrite;
            appendedTotal += toWrite;
          }

          eng.liveUploadedFrames = combinedFrames.length;

          if (appendedTotal > 0) {
            posAttr.clearUpdateRanges();
            normAttr.clearUpdateRanges();
            uvAttr.clearUpdateRanges();
            colAttr.clearUpdateRanges();
            if (!needsPoolReset) {
              posAttr.addUpdateRange(batchStart * 3, appendedTotal * 3);
              normAttr.addUpdateRange(batchStart * 3, appendedTotal * 3);
              uvAttr.addUpdateRange(batchStart * 2, appendedTotal * 2);
              colAttr.addUpdateRange(batchStart * 3, appendedTotal * 3);
            }
            posAttr.needsUpdate = true;
            normAttr.needsUpdate = true;
            uvAttr.needsUpdate = true;
            colAttr.needsUpdate = true;
          }

          geometry.setDrawRange(0, eng.livePointCount);

          if (!eng.liveBBox.isEmpty()) {
            if (!geometry.boundingBox) geometry.boundingBox = new THREE.Box3();
            geometry.boundingBox.copy(eng.liveBBox);
            eng.liveBBox.getBoundingSphere(eng.liveBSphere);
            if (!geometry.boundingSphere) geometry.boundingSphere = new THREE.Sphere();
            geometry.boundingSphere.copy(eng.liveBSphere);

            eng.liveBBox.getCenter(_tmpLiveCenter);
            eng.gridGroup.position.set(_tmpLiveCenter.x, eng.liveBBox.min.y + 1.46, _tmpLiveCenter.z);
          }

          // Fast lightweight camera path line update
          const pathPts = new Float32Array(combinedFrames.length * 3);
          for (let i = 0; i < combinedFrames.length; i++) {
            const p = combinedFrames[i].capturePose?.position;
            if (p) {
              pathPts[i * 3] = p[0];
              pathPts[i * 3 + 1] = p[1];
              pathPts[i * 3 + 2] = p[2];
            }
          }
          eng.capturePathLine.geometry.setAttribute('position', new THREE.BufferAttribute(pathPts, 3));
          eng.capturePathLine.geometry.computeBoundingSphere();

          syncDisplayAndMaterials(false);

          onStatsChangeRef.current({
            pointCount: eng.livePointCount,
            triangleCount: 0,
            engineLabel: `Live 60 FPS Cloud · ${combinedFrames.length} views`,
            gridSize: `${combinedFrames.length} live`,
          });
          return;
        }

        // Leaving Live Scan pool -> cleanly reset dynamic pool flags so standard mesh attributes rebind cleanly
        if (eng.livePoolActive) {
          eng.livePoolActive = false;
          eng.liveUploadedFrames = 0;
          eng.livePointCount = 0;
          eng.liveFirstFrame = null;
          eng.liveGeoKey = '';
          eng.liveUserOrbiting = false;
          eng.lastDims = { w: 0, h: 0 };
          eng.activeIndexMode = '';
        }

        const combinedBuilt = isCombinedScene
          ? buildCombinedSceneGeometry(combinedFrames!, geoSettings, true, livePointCloudPreview)
          : null;
        const rawSingleBuilt = combinedBuilt
          ? null
          : buildDepthGeometryData(activeSingleFrame!, geoSettings, true);
        const built =
          combinedBuilt ??
          (settings.fillHoles && rawSingleBuilt
            ? fillTopologicalMeshHoles(rawSingleBuilt, { strength: settings.fillHoleStrength })
            : rawSingleBuilt!);

        setSceneUp(eng.camera, eng.controls, eng.gridGroup, combinedBuilt?.up);

        const { geometry, lastDims } = eng;
        const wantDepthColors = displayStateRef.current.viewMode === 'depth' && !livePointCloudPreview;
        const activeColorArray = wantDepthColors ? built.depthColors : built.colors;

        const nextW = built.pointCount;
        const nextH = 1;
        const dimsChanged =
          lastDims.w !== nextW ||
          lastDims.h !== nextH ||
          Boolean(combinedBuilt?.textureTint) ||
          (isCombinedScene && eng.lastCombinedKey !== 'combined') ||
          (!isCombinedScene && eng.lastCombinedKey !== 'single');

        if (dimsChanged || !geometry.getAttribute('position')) {
          geometry.setAttribute('position', new THREE.BufferAttribute(built.positions, 3));
          geometry.setAttribute('normal', new THREE.BufferAttribute(built.normals, 3));
          geometry.setAttribute('uv', new THREE.BufferAttribute(built.uvs, 2));
          geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(activeColorArray), 3));
          if (combinedBuilt?.textureTint) {
            geometry.setAttribute('fusionTint', new THREE.BufferAttribute(combinedBuilt.textureTint, 4));
            geometry.setAttribute('fusionBase', new THREE.BufferAttribute(combinedBuilt.colors, 3));
          } else {
            geometry.deleteAttribute('fusionTint');
            geometry.deleteAttribute('fusionBase');
          }
          eng.lastDims = { w: nextW, h: nextH };
          eng.lastCombinedKey = isCombinedScene ? 'combined' : 'single';
        } else {
          const posAttr = geometry.getAttribute('position') as THREE.BufferAttribute;
          (posAttr.array as Float32Array).set(built.positions);
          posAttr.needsUpdate = true;

          const normAttr = geometry.getAttribute('normal') as THREE.BufferAttribute;
          (normAttr.array as Float32Array).set(built.normals);
          normAttr.needsUpdate = true;

          const uvAttr = geometry.getAttribute('uv') as THREE.BufferAttribute | undefined;
          if (uvAttr && uvAttr.array.length === built.uvs.length) {
            (uvAttr.array as Float32Array).set(built.uvs);
            uvAttr.needsUpdate = true;
          }

          const colAttr = geometry.getAttribute('color') as THREE.BufferAttribute;
          (colAttr.array as Float32Array).set(activeColorArray);
          colAttr.needsUpdate = true;
        }

        // Manage crisp 720p HD GPU texture lifecycle for Ultra 720p single-photo mode
        const targetHdUrl = !isCombinedScene && activeSingleFrame?.hdTextureUrl ? activeSingleFrame.hdTextureUrl : null;
        if (targetHdUrl !== eng.hdTextureUrl) {
          eng.hdTexture?.dispose();
          eng.hdTexture = null;
          eng.hdFrontMaterial.map = null;
          eng.hdFrontMaterial.emissiveMap = null;
          eng.hdFrontMaterial.emissive.setRGB(0, 0, 0);
          eng.hdFrontMaterial.color.setRGB(1, 1, 1);
          eng.hdFrontMaterial.vertexColors = true;
          eng.hdFrontMaterial.needsUpdate = true;
          eng.hdTextureUrl = targetHdUrl;

          if (targetHdUrl) {
            const hdImg = new Image();
            hdImg.onload = () => {
              if (engineRef.current !== eng || eng.hdTextureUrl !== targetHdUrl) return;
              const tex = new THREE.Texture(hdImg);
              tex.colorSpace = THREE.SRGBColorSpace;
              tex.anisotropy = Math.min(16, eng.renderer.capabilities.getMaxAnisotropy());
              tex.minFilter = THREE.LinearMipmapLinearFilter;
              tex.magFilter = THREE.LinearFilter;
              tex.generateMipmaps = true;
              tex.needsUpdate = true;
              eng.hdTexture = tex;
              eng.hdFrontMaterial.map = tex;
              eng.hdFrontMaterial.emissiveMap = tex;
              eng.hdFrontMaterial.vertexColors = false;
              eng.hdFrontMaterial.needsUpdate = true;
              syncDisplayAndMaterials(false);
            };
            hdImg.onerror = () => {
              if (engineRef.current !== eng || eng.hdTextureUrl !== targetHdUrl) return;
              eng.hdFrontMaterial.map = null;
              eng.hdFrontMaterial.emissiveMap = null;
              eng.hdFrontMaterial.emissive.setRGB(0, 0, 0);
              eng.hdFrontMaterial.color.setRGB(1, 1, 1);
              eng.hdFrontMaterial.vertexColors = true;
              eng.hdFrontMaterial.needsUpdate = true;
              eng.requestRender();
            };
            hdImg.src = targetHdUrl;
          }
        }

        // Manage per-view crisp 720p HD GPU textures for Multi-Photo & Live Scan HD Fusion scenes
        const combinedViewGroups = combinedBuilt?.viewGroups ?? null;
        const combinedExposureGains = combinedBuilt?.exposureGains ?? null;
        eng.combinedExposureGains = combinedExposureGains;
        const hasCombinedHdTextures = Boolean(
          isCombinedScene &&
            !livePointCloudPreview &&
            combinedFrames &&
            combinedFrames.length <= 64 &&
            combinedFrames.some((f) => Boolean(f.hdTextureUrl))
        );
        const nextCombinedHdKey = hasCombinedHdTextures
          ? combinedFrames!
              .map((f) => {
                const u = f.hdTextureUrl;
                return u ? `${f.hdWidth ?? 0}x${f.hdHeight ?? 0}:${u.length}:${u.slice(0, 24)}:${u.slice(-24)}` : '';
              })
              .join('|')
          : '';

        if (nextCombinedHdKey !== eng.combinedHdKey) {
          for (const t of eng.combinedHdTextures) t?.dispose();
          for (const m of eng.combinedHdMaterials) m.dispose();
          eng.combinedHdTextures = [];
          eng.combinedHdMaterials = [];
          eng.combinedHdKey = nextCombinedHdKey;

          if (hasCombinedHdTextures && combinedFrames) {
            const mats: THREE.MeshPhysicalMaterial[] = [];
            const texs: (THREE.Texture | null)[] = new Array(combinedFrames.length).fill(null);

            for (let fi = 0; fi < combinedFrames.length; fi++) {
              const mat = new THREE.MeshPhysicalMaterial({
                vertexColors: true,
                roughness: 0.88,
                metalness: 0,
                clearcoat: 0,
                clearcoatRoughness: 0.5,
                envMapIntensity: 0.12,
                side: THREE.DoubleSide,
              });
              applyFusionTint(mat);
              mats.push(mat);

              // Only photos that some part of the model is painted from need loading
              const used = !combinedViewGroups || combinedViewGroups.some((g) => g.frameIndex === fi && g.count > 0);
              const url = used ? combinedFrames[fi].hdTextureUrl : undefined;
              if (url) {
                const img = new Image();
                const capturedIdx = fi;
                img.onload = () => {
                  if (engineRef.current !== eng || eng.combinedHdKey !== nextCombinedHdKey) return;
                  const tex = new THREE.Texture(img);
                  tex.colorSpace = THREE.SRGBColorSpace;
                  tex.anisotropy = Math.min(16, eng.renderer.capabilities.getMaxAnisotropy());
                  tex.minFilter = THREE.LinearMipmapLinearFilter;
                  tex.magFilter = THREE.LinearFilter;
                  tex.generateMipmaps = true;
                  tex.needsUpdate = true;
                  texs[capturedIdx] = tex;
                  mat.map = tex;
                  mat.emissiveMap = tex;
                  mat.vertexColors = false;
                  mat.needsUpdate = true;
                  syncDisplayAndMaterials(false);
                };
                img.onerror = () => {
                  if (engineRef.current !== eng || eng.combinedHdKey !== nextCombinedHdKey) return;
                  mat.map = null;
                  mat.emissiveMap = null;
                  mat.emissive.setRGB(0, 0, 0);
                  mat.vertexColors = true;
                  mat.color.setRGB(1, 1, 1);
                  mat.needsUpdate = true;
                  eng.requestRender();
                };
                img.src = url;
              }
            }

            eng.combinedHdMaterials = mats;
            eng.combinedHdTextures = texs;
          }
        }

        // Cache built display buffers on engineRef so View Mode / Finish / Grid / Point Size toggles are <1ms
        eng.builtColors = built.colors;
        eng.builtDepthColors = built.depthColors;
        eng.builtIndices = built.indices;
        eng.builtViewGroups = combinedViewGroups;
        eng.hasCombinedHdTextures = hasCombinedHdTextures;
        eng.hasSingleHdTexture = Boolean(targetHdUrl);
        eng.singleBaseCount = activeSingleFrame ? activeSingleFrame.width * activeSingleFrame.height : 0;
        eng.isCombinedMode = isCombinedScene;
        eng.showingDepthColors = wantDepthColors;

        if (built.pointCount > 0) {
          geometry.computeBoundingBox();
          geometry.computeBoundingSphere();

          if (geometry.boundingBox && Number.isFinite(geometry.boundingBox.min.y)) {
            const boxCenter = new THREE.Vector3();
            geometry.boundingBox.getCenter(boxCenter);
            if (isCombinedScene) {
              if (combinedBuilt?.up) {
                const up = eng.camera.up;
                const arr = built.positions;
                const all: number[] = [];
                for (let i = 0; i < arr.length; i += 3 * 17) all.push(arr[i] * up.x + arr[i + 1] * up.y + arr[i + 2] * up.z);
                all.sort((a, b) => a - b);
                const low = all[Math.floor(all.length * 0.01)] ?? 0;
                eng.gridGroup.position.copy(boxCenter).addScaledVector(up, low - boxCenter.dot(up) + 1.46);
              } else {
                eng.gridGroup.position.set(boxCenter.x, geometry.boundingBox.min.y + 1.46, boxCenter.z);
              }
            } else {
              eng.gridGroup.position.set(0, 0, 0);
            }
          }
        }

        // Update smooth Catmull-Rom capture trajectory spline when viewing the combined 3D scene
        if (isCombinedScene && combinedFrames) {
          const controlPts: THREE.Vector3[] = [];
          for (let i = 0; i < combinedFrames.length; i++) {
            const { cameraPosition } = computeFrameWorldTransform(combinedFrames[i].capturePose);
            controlPts.push(cameraPosition);
          }
          let sampledPts: THREE.Vector3[] = controlPts;
          if (controlPts.length >= 3) {
            const curve = new THREE.CatmullRomCurve3(controlPts, false, 'centripetal', 0.5);
            sampledPts = curve.getPoints(Math.min(320, controlPts.length * 6));
          }
          const pathPts = new Float32Array(sampledPts.length * 3);
          for (let i = 0; i < sampledPts.length; i++) {
            pathPts[i * 3] = sampledPts[i].x;
            pathPts[i * 3 + 1] = sampledPts[i].y;
            pathPts[i * 3 + 2] = sampledPts[i].z;
          }
          eng.capturePathLine.geometry.setAttribute('position', new THREE.BufferAttribute(pathPts, 3));
          eng.capturePathLine.geometry.computeBoundingSphere();
        } else {
          eng.capturePathLine.visible = false;
          eng.captureFrustum.visible = false;
        }

        syncDisplayAndMaterials(true);

        const sourceTag = isCombinedScene ? combinedFrames![0].source : activeSingleFrame!.source;
        const singleHdLong = Math.max(activeSingleFrame?.hdWidth ?? 0, activeSingleFrame?.hdHeight ?? 0);
        const isUltra1080 = Boolean(!isCombinedScene && activeSingleFrame?.hdTextureUrl && singleHdLong >= 1500);
        const isUltraHd = Boolean(!isCombinedScene && activeSingleFrame?.hdTextureUrl);
        const combinedHdLong = isCombinedScene && combinedFrames
          ? Math.max(...combinedFrames.map((f) => Math.max(f.hdWidth ?? 0, f.hdHeight ?? 0)))
          : 0;
        const combinedResTag = combinedHdLong >= 1500 ? '1080p HD' : '720p HD';
        const engineLabel = isCombinedScene && combinedFrames?.[0]?.photoObject
          ? combinedFrames.length > 1 ? `${combinedFrames.length}-photo 3D object` : 'One-photo 3D object'
          : isCombinedScene
          ? hasCombinedHdTextures
            ? `${combinedFrames!.length}-View ${combinedResTag} Fusion`
            : `${combinedFrames!.length} Fused Frames`
          : isUltra1080
            ? `Ultra 1080p HD · ${sourceTag === 'ai' ? 'AI Depth' : 'Local Depth'}`
            : isUltraHd
              ? `Ultra 720p HD · ${sourceTag === 'ai' ? 'AI Depth' : 'Local Depth'}`
              : sourceTag === 'ai'
                ? 'AI Depth Diffusion'
                : sourceTag === 'synthetic'
                  ? 'Volumetric Demo'
                  : 'Local Depth Diffusion';

        onStatsChangeRef.current({
          pointCount: built.pointCount,
          triangleCount: built.triangleCount,
          engineLabel,
          gridSize: isCombinedScene
            ? hasCombinedHdTextures
              ? `${combinedFrames!.length}× ${combinedResTag}`
              : `${combinedFrames!.length} fused`
            : activeSingleFrame!.hdWidth && activeSingleFrame!.hdHeight
              ? `${activeSingleFrame!.hdWidth}×${activeSingleFrame!.hdHeight} HD`
              : `${activeSingleFrame!.width}×${activeSingleFrame!.height}`,
          loneItem: combinedBuilt?.item === 'isolated' && !livePointCloudPreview ? { mmPerUnit: combinedBuilt.mmPerUnit } : undefined,
        });
      } catch (err) {
        console.error('3D geometry rebuild failed:', err);
        onStatsChangeRef.current({
          pointCount: 0,
          triangleCount: 0,
          engineLabel: 'Rebuild skipped (lower quality if tight on RAM)',
          gridSize: '—',
        });
      }
    };

    if (sameCombinedBatch) {
      const timerId = window.setTimeout(runRebuild, 85);
      return () => window.clearTimeout(timerId);
    }

    runRebuild();
  }, [
    isCombinedScene,
    activeSingleFrame,
    combinedFrames,
    livePointCloudPreview,
    settings.depthScale,
    settings.diffusionPasses,
    settings.edgeThreshold,
    settings.invertDepth,
    settings.autoBackside,
    settings.backsideDepth,
    settings.fillHoles,
    settings.trimBackground,
    settings.itemOnly,
    settings.engraving,
    settings.fillHoleStrength,
  ]);

  // Effect 2: Instant display/material/visibility updates (View Mode, Finish, Grid, Point Size, Path)
  useEffect(() => {
    syncDisplayAndMaterials(false);
  }, [
    showPathOverlay,
    livePointCloudPreview,
    settings.viewMode,
    settings.shadingFinish,
    settings.showGrid,
    settings.pointSize,
  ]);

  // Handle smooth damped camera preset transitions & incremental zoom/pan/tilt buttons
  // Declared AFTER the geometry-rebuild effect so boundingBox & lastCombinedKey are always synchronized!
  useEffect(() => {
    const eng = engineRef.current;
    if (!eng || !cameraAction) return;

    const { camera, controls } = eng;

    if (cameraAction.type === 'preset' && cameraAction.preset) {
      const p = PRESET_VIEWS[cameraAction.preset];
      const targetVec = new THREE.Vector3(...p.target);
      const posVec = new THREE.Vector3(...p.pos);

      if (eng.lastCombinedKey === 'combined' && eng.geometry.boundingBox) {
        const center = new THREE.Vector3();
        eng.geometry.boundingBox.getCenter(center);
        const radius = eng.geometry.boundingSphere?.radius ?? 2.0;
        let distScale = Math.max(0.85, Math.min(2.6, radius / 1.85));
        const object = combinedFrames?.[0]?.photoObject;
        if (radius < 1.57 || object) {
          // A single small item: step in until it fills the narrower side of the screen, and no further
          const v = THREE.MathUtils.degToRad(camera.fov) / 2;
          const half = Math.min(v, Math.atan(Math.tan(v) * camera.aspect));
          distScale = Math.max(0.05, (radius * 1.08) / Math.sin(half) / posVec.distanceTo(targetVec));
        }
        const relOffset = posVec.clone().sub(targetVec).multiplyScalar(distScale);
        if (eng.camera.up.y < 0.9999 && (cameraAction.preset === 'studio' || cameraAction.preset === 'reset')) {
          // With the scene standing upright, look down on it a little, as a person would
          const reach = relOffset.length();
          relOffset.y += reach * (object?.flat ? 1.5 : 0.38);
          relOffset.setLength(reach);
        }
        relOffset.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(WORLD_UP, camera.up));
        targetVec.copy(center);
        posVec.copy(center).add(relOffset);
        controls.maxDistance = Math.max(16, radius * 5.5);
      } else {
        controls.maxDistance = 16;
      }

      eng.cameraGoal = {
        position: posVec,
        target: targetVec,
      };
      eng.requestRender();
      return;
    }

    if (livePreviewActiveRef.current) {
      eng.liveUserOrbiting = true;
    }

    const basePos = eng.cameraGoal ? eng.cameraGoal.position.clone() : camera.position.clone();
    const baseTarget = eng.cameraGoal ? eng.cameraGoal.target.clone() : controls.target.clone();
    _tmpOffset.copy(basePos).sub(baseTarget);
    const offsetLen = Math.max(0.05, _tmpOffset.length());

    if (cameraAction.type === 'zoomIn') {
      const dist = Math.max(controls.minDistance, offsetLen * 0.84);
      _tmpOffset.setLength(dist);
      basePos.copy(baseTarget).add(_tmpOffset);
    } else if (cameraAction.type === 'zoomOut') {
      const dist = Math.min(controls.maxDistance, offsetLen * 1.19);
      _tmpOffset.setLength(dist);
      basePos.copy(baseTarget).add(_tmpOffset);
    } else if (
      cameraAction.type === 'tiltUp' ||
      cameraAction.type === 'tiltDown' ||
      cameraAction.type === 'orbitLeft' ||
      cameraAction.type === 'orbitRight'
    ) {
      _tmpSpherical.setFromVector3(_tmpOffset);
      if (cameraAction.type === 'tiltUp') {
        _tmpSpherical.phi = Math.max(0.14, _tmpSpherical.phi - 0.18);
      } else if (cameraAction.type === 'tiltDown') {
        _tmpSpherical.phi = Math.min(Math.PI - 0.14, _tmpSpherical.phi + 0.18);
      } else if (cameraAction.type === 'orbitLeft') {
        _tmpSpherical.theta -= 0.24;
      } else if (cameraAction.type === 'orbitRight') {
        _tmpSpherical.theta += 0.24;
      }
      _tmpOffset.setFromSpherical(_tmpSpherical);
      basePos.copy(baseTarget).add(_tmpOffset);
    } else if (
      cameraAction.type === 'panLeft' ||
      cameraAction.type === 'panRight' ||
      cameraAction.type === 'panUp' ||
      cameraAction.type === 'panDown'
    ) {
      // Derive exact orthonormal screen right & up axes from (basePos -> baseTarget)
      // so rapid taps and press-and-hold always pan in the true current view plane.
      _tmpForward.copy(baseTarget).sub(basePos).normalize();
      if (Math.abs(_tmpForward.dot(_worldUpVec)) > 0.985) {
        camera.updateMatrixWorld();
        _tmpRight.setFromMatrixColumn(camera.matrixWorld, 0).normalize();
      } else {
        _tmpRight.crossVectors(_tmpForward, _worldUpVec).normalize();
      }
      _tmpUp.crossVectors(_tmpRight, _tmpForward).normalize();

      const panStep = Math.max(0.12, offsetLen * 0.13);
      if (cameraAction.type === 'panLeft') {
        basePos.addScaledVector(_tmpRight, -panStep);
        baseTarget.addScaledVector(_tmpRight, -panStep);
      } else if (cameraAction.type === 'panRight') {
        basePos.addScaledVector(_tmpRight, panStep);
        baseTarget.addScaledVector(_tmpRight, panStep);
      } else if (cameraAction.type === 'panUp') {
        basePos.addScaledVector(_tmpUp, panStep);
        baseTarget.addScaledVector(_tmpUp, panStep);
      } else if (cameraAction.type === 'panDown') {
        basePos.addScaledVector(_tmpUp, -panStep);
        baseTarget.addScaledVector(_tmpUp, -panStep);
      }
    }

    eng.cameraGoal = { position: basePos, target: baseTarget };
    eng.requestRender();
  }, [cameraAction]);

  // Visualize original camera capture angle & frustum along the combined 3D scene:
  // - During Live Scan preview: frame the WHOLE point cloud from the exact angle of the last grabbed & processed frame!
  // - During combined 3D playback: follow the capture camera until user orbits manually.
  useEffect(() => {
    const eng = engineRef.current;
    if (!eng || !combinedFrames || combinedFrames.length < 1) return;

    const clampedIdx = Math.max(0, Math.min(combinedFrames.length - 1, activeFrameIndex));
    const activePose = combinedFrames[clampedIdx].capturePose;
    const { cameraPosition, cameraTarget, cameraUp } = computeFrameWorldTransform(activePose);

    // Position the subtle capture camera frustum gizmo
    eng.captureFrustum.position.copy(cameraPosition);
    eng.captureFrustum.lookAt(cameraTarget);
    eng.captureFrustum.visible = showPathOverlay;
    eng.capturePathLine.visible = showPathOverlay;

    if (livePointCloudPreview) {
      // Frame the ENTIRE accumulated point cloud from the exact viewing direction of the last processed frame
      const box = eng.geometry.boundingBox;
      const cloudCenter = new THREE.Vector3();
      const halfSize = new THREE.Vector3(1, 1, 1);
      if (box && Number.isFinite(box.min.x) && Number.isFinite(box.max.x)) {
        box.getCenter(cloudCenter);
        box.getSize(halfSize).multiplyScalar(0.5);
      } else {
        cloudCenter.copy(cameraTarget);
      }

      // Direction from target back toward the last grabbed frame's camera
      const backDir = cameraPosition.clone().sub(cameraTarget);
      if (backDir.lengthSq() < 1e-6) {
        backDir.set(0, 0, 1);
      } else {
        backDir.normalize();
      }

      // Build orthonormal screen view basis matching OrbitControls (world +Y up) so vertical lift
      // always shifts the point cloud cleanly UPWARD on screen even if the phone was slightly rolled
      const worldUp = new THREE.Vector3(0, 1, 0);
      const upRef = Math.abs(backDir.dot(worldUp)) > 0.96 ? cameraUp : worldUp;
      const camRight = new THREE.Vector3().crossVectors(upRef, backDir).normalize();
      const camUp = new THREE.Vector3().crossVectors(backDir, camRight).normalize();

      const extR =
        Math.abs(camRight.x) * halfSize.x +
        Math.abs(camRight.y) * halfSize.y +
        Math.abs(camRight.z) * halfSize.z;
      const extU =
        Math.abs(camUp.x) * halfSize.x +
        Math.abs(camUp.y) * halfSize.y +
        Math.abs(camUp.z) * halfSize.z;
      const extB =
        Math.abs(backDir.x) * halfSize.x +
        Math.abs(backDir.y) * halfSize.y +
        Math.abs(backDir.z) * halfSize.z;

      const vFovRad = THREE.MathUtils.degToRad(eng.camera.fov);
      const tanHalfV = Math.tan(vFovRad * 0.5);
      const tanHalfH = tanHalfV * Math.max(0.35, eng.camera.aspect);

      // Fit whole cloud comfortably inside the open area ABOVE the bottom Live Scan controls dock
      // (top bar ~7% height, bottom dock ~25% height -> usable vertical window ~68%, shifted upward ~14%)
      const distV = extU / Math.max(0.1, tanHalfV * 0.54);
      const distH = extR / Math.max(0.1, tanHalfH * 0.84);
      const pullback = Math.max(distV, distH, 1.5) + extB * 1.05;

      // Shift look target slightly downward along screen-up so the whole point cloud sits HIGHER in the viewport,
      // squarely centered in the unobstructed window above the bottom dock!
      const verticalLiftOffset = pullback * tanHalfV * 0.28;
      const framedTarget = cloudCenter.clone().addScaledVector(camUp, -verticalLiftOffset);
      const goalPos = framedTarget.clone().addScaledVector(backDir, pullback);
      eng.controls.maxDistance = Math.max(16, pullback * 2.5);

      if (combinedFrames.length === 1) {
        // Snap immediately on first keyframe so user immediately sees Frame 0 head-on without flying from old scene
        eng.liveUserOrbiting = false;
        eng.camera.position.copy(goalPos);
        eng.controls.target.copy(framedTarget);
        eng.controls.update();
        eng.cameraGoal = null;
      } else if (!eng.liveUserOrbiting && !liveSensorQuatPropRef.current?.current) {
        // Smoothly glide to the latest grabbed & processed frame's viewing angle when no live IMU stream is active
        eng.cameraGoal = {
          position: goalPos,
          target: framedTarget,
        };
      }
    } else if (followCaptureCamera) {
      eng.cameraGoal = {
        position: cameraPosition.clone(),
        target: cameraTarget.clone(),
      };
    }

    eng.requestRender();
  }, [combinedFrames, activeFrameIndex, followCaptureCamera, showPathOverlay, livePointCloudPreview]);

  // Effect 3: Build smooth 3D trajectory spline tube & 10 FPS instanced waypoints whenever a MotionTrack loads or depth scale changes
  useEffect(() => {
    const eng = engineRef.current;
    if (!eng) return;

    // Dispose prior trajectory tube & waypoints cleanly
    if (eng.motionPathMesh) {
      eng.motionOverlayGroup.remove(eng.motionPathMesh);
      eng.motionPathMesh.geometry.dispose();
      eng.motionPathMesh = null;
    }
    if (eng.motionWaypoints) {
      eng.motionOverlayGroup.remove(eng.motionWaypoints);
      eng.motionWaypoints.dispose();
      eng.motionWaypoints = null;
    }
    eng.motionCentroids = [];

    if (!motionTrack || motionTrack.frames.length === 0) {
      eng.hasMotionTrack = false;
      eng.motionObjMesh.visible = false;
      eng.motionObjPoints.visible = false;
      eng.motionObjWireframe.visible = false;
      eng.motionOverlayGroup.visible = false;
      eng.requestRender();
      return;
    }

    eng.hasMotionTrack = true;
    const { gridWidth, gridHeight, frames } = motionTrack;

    // Recompute exact 3D centroids matching active depthScale & invertDepth so trajectory never drifts if user adjusts relief!
    const rawPts: THREE.Vector3[] = [];
    for (let fi = 0; fi < frames.length; fi++) {
      const f = frames[fi];
      let sx = 0;
      let sy = 0;
      let sz = 0;
      let cnt = 0;
      for (let i = 0; i < f.fgMask.length; i += 2) {
        if (f.fgMask[i] === 0) continue;
        const x = i % gridWidth;
        const y = (i - x) / gridWidth;
        const [wx, wy, wz] = projectPixelToScene3D(
          x,
          y,
          f.calibratedDepth[i],
          gridWidth,
          gridHeight,
          settings.depthScale,
          settings.invertDepth
        );
        sx += wx;
        sy += wy;
        sz += wz;
        cnt++;
      }
      if (cnt > 0) {
        rawPts.push(new THREE.Vector3(sx / cnt, sy / cnt, sz / cnt));
      } else if (rawPts.length > 0) {
        rawPts.push(rawPts[rawPts.length - 1].clone());
      } else {
        rawPts.push(new THREE.Vector3(...f.centroid3D));
      }
    }

    // 3-tap smooth matching finalizeMotionTrackData
    const smoothed = rawPts.map((v) => v.clone());
    if (rawPts.length >= 3) {
      for (let i = 1; i < rawPts.length - 1; i++) {
        smoothed[i].set(
          rawPts[i - 1].x * 0.22 + rawPts[i].x * 0.56 + rawPts[i + 1].x * 0.22,
          rawPts[i - 1].y * 0.22 + rawPts[i].y * 0.56 + rawPts[i + 1].y * 0.22,
          rawPts[i - 1].z * 0.22 + rawPts[i].z * 0.56 + rawPts[i + 1].z * 0.22
        );
      }
    }
    eng.motionCentroids = smoothed;

    // Build smooth gradient 3D TubeGeometry (cyan start -> amber finish)
    if (smoothed.length >= 2) {
      const curve = new THREE.CatmullRomCurve3(smoothed, false, 'centripetal', 0.5);
      const tubularSegments = Math.min(240, Math.max(24, smoothed.length * 6));
      const tubeGeo = new THREE.TubeGeometry(curve, tubularSegments, 0.014, 8, false);
      const posAttr = tubeGeo.getAttribute('position');
      const uvAttr = tubeGeo.getAttribute('uv');
      const vCols = new Float32Array(posAttr.count * 3);
      const cStart = new THREE.Color(0x22d3ee);
      const cMid = new THREE.Color(0x38bdf8);
      const cEnd = new THREE.Color(0xfbbf24);
      const cTmp = new THREE.Color();

      for (let i = 0; i < posAttr.count; i++) {
        const t = uvAttr ? Math.max(0, Math.min(1, uvAttr.getX(i))) : i / Math.max(1, posAttr.count - 1);
        if (t < 0.5) {
          cTmp.copy(cStart).lerp(cMid, t * 2);
        } else {
          cTmp.copy(cMid).lerp(cEnd, (t - 0.5) * 2);
        }
        vCols[i * 3] = cTmp.r;
        vCols[i * 3 + 1] = cTmp.g;
        vCols[i * 3 + 2] = cTmp.b;
      }
      tubeGeo.setAttribute('color', new THREE.BufferAttribute(vCols, 3));
      const tubeMesh = new THREE.Mesh(tubeGeo, eng.motionPathMat);
      eng.motionPathMesh = tubeMesh;
      eng.motionOverlayGroup.add(tubeMesh);
    }

    // Build InstancedMesh 10 FPS waypoint markers
    const inst = new THREE.InstancedMesh(eng.motionWaypointGeo, eng.motionWaypointMat, smoothed.length);
    const dummy = new THREE.Object3D();
    const wpColor = new THREE.Color();
    for (let i = 0; i < smoothed.length; i++) {
      dummy.position.copy(smoothed[i]);
      dummy.scale.setScalar(1);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
      const t = smoothed.length > 1 ? i / (smoothed.length - 1) : 0;
      wpColor.setRGB(0.14 + t * 0.85, 0.82 - t * 0.08, 0.93 - t * 0.78);
      inst.setColorAt(i, wpColor);
    }
    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    eng.motionWaypoints = inst;
    eng.motionOverlayGroup.add(inst);

    eng.requestRender();
  }, [motionTrack, settings.depthScale, settings.invertDepth]);

  // Effect 4: Ultra-fast (<1ms) 10 FPS Moving 3D Object & Active Tracking Telemetry Overlay Update
  useEffect(() => {
    const eng = engineRef.current;
    if (!eng) return;

    if (!motionTrack || motionTrack.frames.length === 0) {
      eng.motionObjMesh.visible = false;
      eng.motionObjPoints.visible = false;
      eng.motionObjWireframe.visible = false;
      eng.motionOverlayGroup.visible = false;
      eng.requestRender();
      return;
    }

    const clampedIdx = Math.max(0, Math.min(motionTrack.frames.length - 1, activeFrameIndex));
    const mFrame = motionTrack.frames[clampedIdx];
    const built = buildMotionObjectGeometry(
      mFrame,
      motionTrack.gridWidth,
      motionTrack.gridHeight,
      {
        depthScale: settings.depthScale,
        edgeThreshold: settings.edgeThreshold,
        invertDepth: settings.invertDepth,
        autoBackside: settings.autoBackside,
        backsideDepth: settings.backsideDepth,
      },
      true
    );

    const { motionObjGeometry } = eng;
    if (built.pointCount > 0) {
      const colArray = settings.viewMode === 'depth' ? built.depthColors : built.colors;
      motionObjGeometry.setAttribute('position', new THREE.BufferAttribute(built.positions, 3));
      motionObjGeometry.setAttribute('normal', new THREE.BufferAttribute(built.normals, 3));
      motionObjGeometry.setAttribute('color', new THREE.BufferAttribute(colArray, 3));
      motionObjGeometry.setIndex(new THREE.BufferAttribute(built.indices, 1));
      motionObjGeometry.computeBoundingSphere();

      eng.motionObjMesh.visible =
        settings.viewMode === 'mesh' ||
        settings.viewMode === 'depth' ||
        settings.viewMode === 'wireframe';
      eng.motionObjPoints.visible = settings.viewMode === 'points';
      eng.motionObjWireframe.visible = settings.viewMode === 'wireframe';
    } else {
      eng.motionObjMesh.visible = false;
      eng.motionObjPoints.visible = false;
      eng.motionObjWireframe.visible = false;
    }

    eng.motionOverlayGroup.visible = Boolean(showMotionOverlay);

    if (showMotionOverlay) {
      // 1. Update 3D wireframe bounding box cage around the active moving object
      const [minX, minY, minZ] = built.bboxMin3D;
      const [maxX, maxY, maxZ] = built.bboxMax3D;
      const boxPos = eng.motionBBoxLines.geometry.getAttribute('position') as THREE.BufferAttribute;
      const arr = boxPos.array as Float32Array;
      const pad = 0.03;
      const x0 = minX - pad;
      const y0 = minY - pad;
      const z0 = minZ - pad;
      const x1 = maxX + pad;
      const y1 = maxY + pad;
      const z1 = maxZ + pad;

      const edges: number[] = [
        // Bottom face
        x0, y0, z0, x1, y0, z0,
        x1, y0, z0, x1, y0, z1,
        x1, y0, z1, x0, y0, z1,
        x0, y0, z1, x0, y0, z0,
        // Top face
        x0, y1, z0, x1, y1, z0,
        x1, y1, z0, x1, y1, z1,
        x1, y1, z1, x0, y1, z1,
        x0, y1, z1, x0, y1, z0,
        // Vertical pillars
        x0, y0, z0, x0, y1, z0,
        x1, y0, z0, x1, y1, z0,
        x1, y0, z1, x1, y1, z1,
        x0, y0, z1, x0, y1, z1,
      ];
      arr.set(edges);
      boxPos.needsUpdate = true;
      eng.motionBBoxLines.visible = built.pointCount > 0;

      // 2. Vertical ground drop-line & floor projection ring
      const centroid =
        eng.motionCentroids[clampedIdx] ??
        new THREE.Vector3(...built.centroid3D);
      const floorY = -1.5;
      const dropPos = eng.motionDropLine.geometry.getAttribute('position') as THREE.BufferAttribute;
      const dArr = dropPos.array as Float32Array;
      dArr[0] = centroid.x;
      dArr[1] = centroid.y;
      dArr[2] = centroid.z;
      dArr[3] = centroid.x;
      dArr[4] = floorY;
      dArr[5] = centroid.z;
      dropPos.needsUpdate = true;
      eng.motionGroundRing.position.set(centroid.x, floorY + 0.005, centroid.z);

      // 3. 3D Velocity Vector Arrow
      if (eng.motionCentroids.length >= 2) {
        const pIdx = Math.max(0, clampedIdx - 1);
        const nIdx = Math.min(eng.motionCentroids.length - 1, clampedIdx + 1);
        const dt = Math.max(
          0.05,
          motionTrack.frames[nIdx].timestamp - motionTrack.frames[pIdx].timestamp
        );
        const vel = eng.motionCentroids[nIdx].clone().sub(eng.motionCentroids[pIdx]).divideScalar(dt);
        const spd = vel.length();
        if (spd > 0.06) {
          eng.motionVelocityArrow.position.copy(centroid);
          eng.motionVelocityArrow.setDirection(vel.normalize());
          const arrowLen = Math.max(0.18, Math.min(0.75, spd * 0.24));
          eng.motionVelocityArrow.setLength(arrowLen, arrowLen * 0.28, arrowLen * 0.16);
          eng.motionVelocityArrow.visible = true;
        } else {
          eng.motionVelocityArrow.visible = false;
        }
      } else {
        eng.motionVelocityArrow.visible = false;
      }

      // 4. Highlight active 10 FPS waypoint sphere
      if (eng.motionWaypoints && eng.motionCentroids.length > 0) {
        const dummy = new THREE.Object3D();
        for (let i = 0; i < eng.motionCentroids.length; i++) {
          dummy.position.copy(eng.motionCentroids[i]);
          dummy.scale.setScalar(i === clampedIdx ? 1.85 : 0.9);
          dummy.updateMatrix();
          eng.motionWaypoints.setMatrixAt(i, dummy.matrix);
        }
        eng.motionWaypoints.instanceMatrix.needsUpdate = true;
      }
    }

    eng.requestRender();
  }, [
    motionTrack,
    activeFrameIndex,
    showMotionOverlay,
    settings.viewMode,
    settings.shadingFinish,
    settings.depthScale,
    settings.edgeThreshold,
    settings.invertDepth,
    settings.autoBackside,
    settings.backsideDepth,
    settings.pointSize,
  ]);

  return (
    <div className="relative h-full w-full touch-none select-none bg-[#090B0F]">
      {/* Dedicated isolated WebGL mount */}
      <div ref={mountRef} className="h-full w-full touch-none select-none" aria-label="Interactive 3D Point Cloud and Mesh Viewport" />

      {contextLost && (
        <div className="absolute inset-0 z-20 flex items-center justify-center bg-[#090B0F]/95 p-6 text-center">
          <div className="max-w-sm rounded-2xl border border-white/10 bg-[#12161E] p-6">
            <h2 className="text-base font-semibold text-slate-100">3D Graphics Context Paused</h2>
            <p className="mt-2 text-sm text-slate-400">
              WebGL was temporarily suspended by your device GPU. Tap below to restore the 3D viewport.
            </p>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="mt-4 min-h-[44px] w-full rounded-xl bg-cyan-400 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-300"
            >
              Restore Viewport
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
