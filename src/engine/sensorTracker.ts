import * as THREE from 'three';

export interface SensorTelemetry {
  hasOrientation: boolean;
  hasGyro: boolean;
  hasAccel: boolean;
  permissionState: 'idle' | 'granted' | 'denied' | 'unsupported';
  /** Current camera orientation quaternion relative to locked scan origin */
  quaternion: THREE.Quaternion;
  /** Delta rotation quaternion since the last accepted keyframe */
  deltaFromKeyframeQuat: THREE.Quaternion;
  /** Current estimated world translation from IMU dead-reckoning (motion trigger only) */
  position: THREE.Vector3;
  /** Angular rotation (deg) since last captured keyframe */
  angleSinceKeyframeDeg: number;
  /** Estimated linear travel (m) since last captured keyframe */
  distanceSinceKeyframe: number;
  /** Current angular velocity (deg/s) for motion-blur rejection */
  angularSpeedDegPerSec: number;
  /** Compass-like direction the camera faces, level with the floor. Null without an orientation sensor */
  headingDeg: number | null;
}

const _zee = new THREE.Vector3(0, 0, 1);
const _euler = new THREE.Euler();
const _q0 = new THREE.Quaternion();
const _q1 = new THREE.Quaternion(-Math.sqrt(0.5), 0, 0, Math.sqrt(0.5)); // -PI/2 around X for rear camera

/**
 * Converts W3C DeviceOrientation Euler angles (alpha, beta, gamma) + screen orientation
 * into a standard Three.js camera-to-world quaternion (rear camera looking along -Z).
 */
function deviceEulerToQuaternion(
  alphaDeg: number,
  betaDeg: number,
  gammaDeg: number,
  screenAngleDeg: number,
  out: THREE.Quaternion
): THREE.Quaternion {
  const alpha = THREE.MathUtils.degToRad(alphaDeg);
  const beta = THREE.MathUtils.degToRad(betaDeg);
  const gamma = THREE.MathUtils.degToRad(gammaDeg);
  const orient = THREE.MathUtils.degToRad(screenAngleDeg);

  _euler.set(beta, alpha, -gamma, 'YXZ');
  out.setFromEuler(_euler);
  out.multiply(_q1);
  out.multiply(_q0.setFromAxisAngle(_zee, -orient));
  return out.normalize();
}

/**
 * Multi-sensor phone IMU tracker fusing DeviceOrientation (single consistent stream — never
 * mixing relative and absolute compass alpha!), Gyroscope rotationRate (blur detection +
 * gyro fallback), and Gravity-removed Linear Acceleration (motion trigger).
 */
export class PhoneSensorTracker {
  private active = false;
  private hasOrientation = false;
  private hasGyro = false;
  private hasAccel = false;
  private permissionState: 'idle' | 'granted' | 'denied' | 'unsupported' = 'idle';

  // Stream lock prevents Android Chrome from ping-ponging between relative and absolute alpha!
  private lockedOrientationSource: 'relative' | 'absolute' | null = null;

  private originQuatInv: THREE.Quaternion | null = null;
  private rawQuat = new THREE.Quaternion();
  private relQuat = new THREE.Quaternion();
  private smoothedQuat = new THREE.Quaternion();
  private prevSampleQuat = new THREE.Quaternion();
  private lastOrientMs = 0;

  private position = new THREE.Vector3(0, 0, 0);
  private velocity = new THREE.Vector3(0, 0, 0);
  private gravityEstimate = new THREE.Vector3(0, -9.81, 0);
  private lastMotionMs = 0;
  private angularSpeedDegPerSec = 0;

  private lastKeyframeQuat = new THREE.Quaternion();
  private lastKeyframePos = new THREE.Vector3(0, 0, 0);
  private scratchAcc = new THREE.Vector3();
  private lastEmitMs = 0;

  private relativeOrientHandler: ((e: DeviceOrientationEvent) => void) | null = null;
  private absoluteOrientHandler: ((e: DeviceOrientationEvent) => void) | null = null;
  private motionHandler: ((e: DeviceMotionEvent) => void) | null = null;
  private onUpdate?: (telemetry: SensorTelemetry) => void;

  constructor(onUpdate?: (telemetry: SensorTelemetry) => void) {
    this.onUpdate = onUpdate;
  }

  async start(): Promise<SensorTelemetry> {
    if (this.active) return this.getTelemetry();

    if (typeof window === 'undefined') {
      this.permissionState = 'unsupported';
      return this.getTelemetry();
    }

    // Request iOS 13+ explicit motion/orientation permission inside user gesture
    try {
      const DOE = DeviceOrientationEvent as unknown as {
        requestPermission?: () => Promise<'granted' | 'denied'>;
      };
      const DME = DeviceMotionEvent as unknown as {
        requestPermission?: () => Promise<'granted' | 'denied'>;
      };

      if (typeof DOE?.requestPermission === 'function') {
        const res = await DOE.requestPermission();
        if (res !== 'granted') {
          this.permissionState = 'denied';
          return this.getTelemetry();
        }
      }
      if (typeof DME?.requestPermission === 'function') {
        await DME.requestPermission().catch(() => undefined);
      }
      this.permissionState = 'granted';
    } catch {
      this.permissionState = 'granted';
    }

    this.active = true;
    this.lockedOrientationSource = null;
    this.resetOrigin();

    const processOrientationEvent = (e: DeviceOrientationEvent, source: 'relative' | 'absolute') => {
      if (e.alpha === null || e.beta === null || e.gamma === null) return;

      // Lock permanently to the first valid stream; prefer 'relative' (smooth gyro game-rotation
      // vector on Android without magnetometer indoor jumps) over 'absolute'.
      if (this.lockedOrientationSource === null) {
        this.lockedOrientationSource = source;
      } else if (this.lockedOrientationSource === 'absolute' && source === 'relative') {
        // Upgrade once to smooth relative stream before any keyframes are captured
        if (!this.originQuatInv) {
          this.lockedOrientationSource = 'relative';
        } else {
          return;
        }
      } else if (this.lockedOrientationSource !== source) {
        return;
      }

      const now = performance.now();
      const dt = this.lastOrientMs > 0 ? Math.max(0.004, (now - this.lastOrientMs) / 1000) : 0.016;
      this.lastOrientMs = now;

      this.hasOrientation = true;

      const screenAngle =
        typeof window.screen?.orientation?.angle === 'number'
          ? window.screen.orientation.angle
          : 0;

      deviceEulerToQuaternion(e.alpha, e.beta, e.gamma, screenAngle, this.rawQuat);

      if (!this.originQuatInv) {
        this.originQuatInv = this.rawQuat.clone().invert();
        this.relQuat.identity();
        this.smoothedQuat.identity();
        this.prevSampleQuat.identity();
        this.lastKeyframeQuat.identity();
      } else {
        this.relQuat.copy(this.originQuatInv).multiply(this.rawQuat).normalize();
        // Keep quaternion in the same hemisphere to avoid wrap flips
        if (this.smoothedQuat.dot(this.relQuat) < 0) {
          this.relQuat.set(-this.relQuat.x, -this.relQuat.y, -this.relQuat.z, -this.relQuat.w);
        }

        const stepDeg = THREE.MathUtils.radToDeg(this.prevSampleQuat.angleTo(this.relQuat));
        const instSpeed = stepDeg / dt;
        this.angularSpeedDegPerSec = this.angularSpeedDegPerSec * 0.65 + instSpeed * 0.35;
        this.prevSampleQuat.copy(this.relQuat);

        // Responsive low-pass geodesic slerp (suppresses hand tremor without lag)
        this.smoothedQuat.slerp(this.relQuat, 0.55).normalize();
      }

      this.emit();
    };

    this.relativeOrientHandler = (e: DeviceOrientationEvent) => processOrientationEvent(e, 'relative');
    this.absoluteOrientHandler = (e: DeviceOrientationEvent) => processOrientationEvent(e, 'absolute');

    this.motionHandler = (e: DeviceMotionEvent) => {
      const now = performance.now();
      const dt =
        this.lastMotionMs > 0
          ? Math.min(0.08, Math.max(0.004, (now - this.lastMotionMs) / 1000))
          : 0.016;
      this.lastMotionMs = now;

      if (
        e.rotationRate &&
        (e.rotationRate.alpha !== null ||
          e.rotationRate.beta !== null ||
          e.rotationRate.gamma !== null)
      ) {
        this.hasGyro = true;
        const rateMag = Math.hypot(
          e.rotationRate.alpha ?? 0,
          e.rotationRate.beta ?? 0,
          e.rotationRate.gamma ?? 0
        );
        this.angularSpeedDegPerSec = this.angularSpeedDegPerSec * 0.55 + rateMag * 0.45;

        // If orientation event is absent, integrate gyro rate directly (zero allocation)
        if (!this.hasOrientation) {
          const rx = THREE.MathUtils.degToRad((e.rotationRate.beta ?? 0) * dt);
          const ry = THREE.MathUtils.degToRad((e.rotationRate.alpha ?? 0) * dt);
          const rz = THREE.MathUtils.degToRad((e.rotationRate.gamma ?? 0) * dt);
          _euler.set(rx, ry, rz, 'YXZ');
          _q0.setFromEuler(_euler);
          this.smoothedQuat.multiply(_q0).normalize();
        }
      }

      // Linear acceleration with gravity removal + Zero-Velocity Update (ZUPT)
      const lin = e.acceleration;
      const inc = e.accelerationIncludingGravity;
      let ax = 0,
        ay = 0,
        az = 0;

      if (lin && lin.x !== null && lin.y !== null && lin.z !== null) {
        this.hasAccel = true;
        ax = lin.x;
        ay = lin.y;
        az = lin.z;
      } else if (inc && inc.x !== null && inc.y !== null && inc.z !== null) {
        this.hasAccel = true;
        const alpha = 0.85;
        this.gravityEstimate.set(
          alpha * this.gravityEstimate.x + (1 - alpha) * inc.x,
          alpha * this.gravityEstimate.y + (1 - alpha) * inc.y,
          alpha * this.gravityEstimate.z + (1 - alpha) * inc.z
        );
        ax = inc.x - this.gravityEstimate.x;
        ay = inc.y - this.gravityEstimate.y;
        az = inc.z - this.gravityEstimate.z;
      }

      if (this.hasAccel) {
        const mag = Math.hypot(ax, ay, az);
        if (mag < 0.25) {
          this.velocity.multiplyScalar(0.72);
        } else {
          this.scratchAcc.set(ax, ay, az).applyQuaternion(this.smoothedQuat);
          this.velocity.addScaledVector(this.scratchAcc, dt * 0.5);
          this.velocity.multiplyScalar(0.9);
          if (this.velocity.length() > 1.5) {
            this.velocity.setLength(1.5);
          }
          this.position.addScaledVector(this.velocity, dt);
        }
      }

      this.emit();
    };

    window.addEventListener('deviceorientation', this.relativeOrientHandler, true);
    window.addEventListener(
      'deviceorientationabsolute',
      this.absoluteOrientHandler as EventListener,
      true
    );
    window.addEventListener('devicemotion', this.motionHandler, true);

    return this.getTelemetry();
  }

  /**
   * Explicitly locks the IMU zero-origin to the exact current orientation (called when keyframe 0 is snapped).
   */
  lockOriginNow(): void {
    if (this.hasOrientation) {
      this.originQuatInv = this.rawQuat.clone().invert();
    } else {
      this.originQuatInv = null;
    }
    this.relQuat.identity();
    this.smoothedQuat.identity();
    this.prevSampleQuat.identity();
    this.lastKeyframeQuat.identity();
    this.position.set(0, 0, 0);
    this.velocity.set(0, 0, 0);
    this.lastKeyframePos.set(0, 0, 0);
  }

  resetOrigin(): void {
    this.originQuatInv = null;
    this.relQuat.identity();
    this.smoothedQuat.identity();
    this.prevSampleQuat.identity();
    this.position.set(0, 0, 0);
    this.velocity.set(0, 0, 0);
    this.lastKeyframeQuat.identity();
    this.lastKeyframePos.set(0, 0, 0);
    this.lastMotionMs = 0;
    this.lastOrientMs = 0;
    this.angularSpeedDegPerSec = 0;
  }

  markKeyframeCaptured(fusedWorldPos?: THREE.Vector3, capturedSensorQuat?: THREE.Quaternion): void {
    this.lastKeyframeQuat.copy(capturedSensorQuat ?? this.smoothedQuat).normalize();
    if (fusedWorldPos) {
      this.position.copy(fusedWorldPos);
      this.velocity.set(0, 0, 0);
    }
    this.lastKeyframePos.copy(this.position);
  }

  /** Forward plus screen-up stays well defined whether the phone looks ahead or straight down. */
  private heading(): number {
    const v = new THREE.Vector3(0, 1, -1).applyQuaternion(this.rawQuat);
    return THREE.MathUtils.radToDeg(Math.atan2(v.x, v.z));
  }

  getTelemetry(): SensorTelemetry {
    const angleRad = this.smoothedQuat.angleTo(this.lastKeyframeQuat);
    const angleSinceKeyframeDeg = THREE.MathUtils.radToDeg(angleRad);
    const distanceSinceKeyframe = this.position.distanceTo(this.lastKeyframePos);
    const deltaFromKeyframeQuat = this.lastKeyframeQuat
      .clone()
      .invert()
      .multiply(this.smoothedQuat)
      .normalize();

    return {
      hasOrientation: this.hasOrientation,
      hasGyro: this.hasGyro,
      hasAccel: this.hasAccel,
      permissionState: this.permissionState,
      quaternion: this.smoothedQuat.clone(),
      deltaFromKeyframeQuat,
      position: this.position.clone(),
      angleSinceKeyframeDeg,
      distanceSinceKeyframe,
      angularSpeedDegPerSec: this.angularSpeedDegPerSec,
      headingDeg: this.hasOrientation ? this.heading() : null,
    };
  }

  /**
   * Zero-allocation live orientation readout for 60 FPS WebGL viewport camera/frustum tracking.
   */
  copyLiveOrientation(outQuat: THREE.Quaternion): boolean {
    if (!this.hasOrientation && !this.hasGyro) return false;
    outQuat.copy(this.smoothedQuat);
    return true;
  }

  private emit(): void {
    if (!this.onUpdate) return;
    const now = performance.now();
    if (now - this.lastEmitMs < 120) return;
    this.lastEmitMs = now;
    this.onUpdate(this.getTelemetry());
  }

  stop(): void {
    this.active = false;
    if (this.relativeOrientHandler) {
      window.removeEventListener('deviceorientation', this.relativeOrientHandler, true);
      this.relativeOrientHandler = null;
    }
    if (this.absoluteOrientHandler) {
      window.removeEventListener(
        'deviceorientationabsolute',
        this.absoluteOrientHandler as EventListener,
        true
      );
      this.absoluteOrientHandler = null;
    }
    if (this.motionHandler) {
      window.removeEventListener('devicemotion', this.motionHandler, true);
      this.motionHandler = null;
    }
  }
}
