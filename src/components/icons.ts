/**
 * The few icons this app uses, drawn from Lucide (lucide.dev), ISC license:
 * Copyright (c) for portions of Lucide are held by Cole Bemis 2013-2022 as part of Feather (MIT).
 * All other copyright (c) for Lucide are held by Lucide Contributors 2022.
 * Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is
 * hereby granted, provided that the above copyright notice and this permission notice appear in all copies.
 * Kept in the app so the 44 MB icon package needn't be installed.
 */
import { createElement, forwardRef, type SVGProps } from 'react';

type Node = [string, Record<string, string>][];
export interface IconProps extends SVGProps<SVGSVGElement> {
  size?: number | string;
  strokeWidth?: number | string;
}

const icon = (name: string, nodes: Node) => {
  const Icon = forwardRef<SVGSVGElement, IconProps>(({ size = 24, strokeWidth = 2, color = 'currentColor', className = '', children, ...rest }, ref) =>
    createElement(
      'svg',
      {
        ref,
        xmlns: 'http://www.w3.org/2000/svg',
        width: size,
        height: size,
        viewBox: '0 0 24 24',
        fill: 'none',
        stroke: color,
        strokeWidth,
        strokeLinecap: 'round',
        strokeLinejoin: 'round',
        className: `lucide lucide-${name} ${className}`.trim(),
        ...(!children && !Object.keys(rest).some((k) => k.startsWith('aria-') || k === 'role') ? { 'aria-hidden': 'true' } : {}),
        ...rest,
      },
      ...nodes.map(([tag, attrs], i) => createElement(tag, { ...attrs, key: i })),
      children
    )
  );
  Icon.displayName = name;
  return Icon;
};

export const Activity = icon('activity', [["path", {"d": "M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2"}]]);
export const ArrowDown = icon('arrow-down', [["path", {"d": "M12 5v14"}], ["path", {"d": "m19 12-7 7-7-7"}]]);
export const ArrowLeft = icon('arrow-left', [["path", {"d": "m12 19-7-7 7-7"}], ["path", {"d": "M19 12H5"}]]);
export const ArrowLeftRight = icon('arrow-left-right', [["path", {"d": "M8 3 4 7l4 4"}], ["path", {"d": "M4 7h16"}], ["path", {"d": "m16 21 4-4-4-4"}], ["path", {"d": "M20 17H4"}]]);
export const ArrowRight = icon('arrow-right', [["path", {"d": "M5 12h14"}], ["path", {"d": "m12 5 7 7-7 7"}]]);
export const ArrowUp = icon('arrow-up', [["path", {"d": "m5 12 7-7 7 7"}], ["path", {"d": "M12 19V5"}]]);
export const Box = icon('box', [["path", {"d": "M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"}], ["path", {"d": "m3.3 7 8.7 5 8.7-5"}], ["path", {"d": "M12 22V12"}]]);
export const Camera = icon('camera', [["path", {"d": "M13.997 4a2 2 0 0 1 1.76 1.05l.486.9A2 2 0 0 0 18.003 7H20a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2h1.997a2 2 0 0 0 1.759-1.048l.489-.904A2 2 0 0 1 10.004 4z"}], ["circle", {"cx": "12", "cy": "13", "r": "3"}]]);
export const Check = icon('check', [["path", {"d": "M20 6 9 17l-5-5"}]]);
export const ChevronDown = icon('chevron-down', [["path", {"d": "m6 9 6 6 6-6"}]]);
export const ChevronLeft = icon('chevron-left', [["path", {"d": "m15 18-6-6 6-6"}]]);
export const ChevronRight = icon('chevron-right', [["path", {"d": "m9 18 6-6-6-6"}]]);
export const ChevronUp = icon('chevron-up', [["path", {"d": "m18 15-6-6-6 6"}]]);
export const Compass = icon('compass', [["path", {"d": "m16.24 7.76-1.804 5.411a2 2 0 0 1-1.265 1.265L7.76 16.24l1.804-5.411a2 2 0 0 1 1.265-1.265z"}], ["circle", {"cx": "12", "cy": "12", "r": "10"}]]);
export const Crosshair = icon('crosshair', [["circle", {"cx": "12", "cy": "12", "r": "10"}], ["line", {"x1": "22", "x2": "18", "y1": "12", "y2": "12"}], ["line", {"x1": "6", "x2": "2", "y1": "12", "y2": "12"}], ["line", {"x1": "12", "x2": "12", "y1": "6", "y2": "2"}], ["line", {"x1": "12", "x2": "12", "y1": "22", "y2": "18"}]]);
export const Download = icon('download', [["path", {"d": "M12 15V3"}], ["path", {"d": "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"}], ["path", {"d": "m7 10 5 5 5-5"}]]);
export const Eye = icon('eye', [["path", {"d": "M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0"}], ["circle", {"cx": "12", "cy": "12", "r": "3"}]]);
export const Film = icon('film', [["rect", {"width": "18", "height": "18", "x": "3", "y": "3", "rx": "2"}], ["path", {"d": "M7 3v18"}], ["path", {"d": "M3 7.5h4"}], ["path", {"d": "M3 12h18"}], ["path", {"d": "M3 16.5h4"}], ["path", {"d": "M17 3v18"}], ["path", {"d": "M17 7.5h4"}], ["path", {"d": "M17 16.5h4"}]]);
export const Zap = icon('zap', [["path", {"d": "M4 14a1 1 0 0 1-.78-1.63l9.9-10.2a.5.5 0 0 1 .86.46l-1.92 6.02A1 1 0 0 0 13 10h7a1 1 0 0 1 .78 1.63l-9.9 10.2a.5.5 0 0 1-.86-.46l1.92-6.02A1 1 0 0 0 11 14z"}]]);
export const Footprints = icon('footprints', [["path", {"d": "M4 16v-2.38C4 11.5 2.97 10.5 3 8c.03-2.72 1.49-6 4.5-6C9.37 2 10 3.8 10 5.5c0 3.11-2 5.66-2 8.68V16a2 2 0 1 1-4 0Z"}], ["path", {"d": "M20 20v-2.38c0-2.12 1.03-3.12 1-5.62-.03-2.72-1.49-6-4.5-6C14.63 6 14 7.8 14 9.5c0 3.11 2 5.66 2 8.68V20a2 2 0 1 0 4 0Z"}], ["path", {"d": "M16 17h4"}], ["path", {"d": "M4 13h4"}]]);
export const Grid3x3 = icon('grid-3x3', [["rect", {"width": "18", "height": "18", "x": "3", "y": "3", "rx": "2"}], ["path", {"d": "M3 9h18"}], ["path", {"d": "M3 15h18"}], ["path", {"d": "M9 3v18"}], ["path", {"d": "M15 3v18"}]]);
export const Hand = icon('hand', [["path", {"d": "M18 11V6a2 2 0 0 0-2-2a2 2 0 0 0-2 2"}], ["path", {"d": "M14 10V4a2 2 0 0 0-2-2a2 2 0 0 0-2 2v2"}], ["path", {"d": "M10 10.5V6a2 2 0 0 0-2-2a2 2 0 0 0-2 2v8"}], ["path", {"d": "M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"}]]);
export const Image = icon('image', [["rect", {"width": "18", "height": "18", "x": "3", "y": "3", "rx": "2", "ry": "2"}], ["circle", {"cx": "9", "cy": "9", "r": "2"}], ["path", {"d": "m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"}]]);
export const Images = icon('images', [["path", {"d": "m22 11-1.296-1.296a2.4 2.4 0 0 0-3.408 0L11 16"}], ["path", {"d": "M4 8a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2"}], ["circle", {"cx": "13", "cy": "7", "r": "1", "fill": "currentColor"}], ["rect", {"x": "8", "y": "2", "width": "14", "height": "14", "rx": "2"}]]);
export const Layers = icon('layers', [["path", {"d": "M12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83z"}], ["path", {"d": "M2 12a1 1 0 0 0 .58.91l8.6 3.91a2 2 0 0 0 1.65 0l8.58-3.9A1 1 0 0 0 22 12"}], ["path", {"d": "M2 17a1 1 0 0 0 .58.91l8.6 3.91a2 2 0 0 0 1.65 0l8.58-3.9A1 1 0 0 0 22 17"}]]);
export const Maximize2 = icon('maximize-2', [["path", {"d": "M15 3h6v6"}], ["path", {"d": "m21 3-7 7"}], ["path", {"d": "m3 21 7-7"}], ["path", {"d": "M9 21H3v-6"}]]);
export const Minimize2 = icon('minimize-2', [["path", {"d": "m14 10 7-7"}], ["path", {"d": "M20 10h-6V4"}], ["path", {"d": "m3 21 7-7"}], ["path", {"d": "M4 14h6v6"}]]);
export const Pause = icon('pause', [["rect", {"x": "14", "y": "3", "width": "5", "height": "18", "rx": "1"}], ["rect", {"x": "5", "y": "3", "width": "5", "height": "18", "rx": "1"}]]);
export const Play = icon('play', [["path", {"d": "M5 5a2 2 0 0 1 3.008-1.728l11.997 6.998a2 2 0 0 1 .003 3.458l-12 7A2 2 0 0 1 5 19z"}]]);
export const Plus = icon('plus', [["path", {"d": "M5 12h14"}], ["path", {"d": "M12 5v14"}]]);
export const RefreshCw = icon('refresh-cw', [["path", {"d": "M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"}], ["path", {"d": "M21 3v5h-5"}], ["path", {"d": "M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"}], ["path", {"d": "M8 16H3v5"}]]);
export const Repeat = icon('repeat', [["path", {"d": "m17 2 4 4-4 4"}], ["path", {"d": "M3 11v-1a4 4 0 0 1 4-4h14"}], ["path", {"d": "m7 22-4-4 4-4"}], ["path", {"d": "M21 13v1a4 4 0 0 1-4 4H3"}]]);
export const Rotate3d = icon('rotate-3d', [["path", {"d": "M16.466 7.5C15.643 4.237 13.952 2 12 2 9.239 2 7 6.477 7 12s2.239 10 5 10c.342 0 .677-.069 1-.2"}], ["path", {"d": "m15.194 13.707 3.814 1.86-1.86 3.814"}], ["path", {"d": "M19 15.57c-1.804.885-4.274 1.43-7 1.43-5.523 0-10-2.239-10-5s4.477-5 10-5c4.838 0 8.873 1.718 9.8 4"}]]);
export const RotateCcw = icon('rotate-ccw', [["path", {"d": "M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"}], ["path", {"d": "M3 3v5h5"}]]);
export const Ruler = icon('ruler', [["path", {"d": "M21.3 15.3a2.4 2.4 0 0 1 0 3.4l-2.6 2.6a2.4 2.4 0 0 1-3.4 0L2.7 8.7a2.41 2.41 0 0 1 0-3.4l2.6-2.6a2.41 2.41 0 0 1 3.4 0Z"}], ["path", {"d": "m14.5 12.5 2-2"}], ["path", {"d": "m11.5 9.5 2-2"}], ["path", {"d": "m8.5 6.5 2-2"}], ["path", {"d": "m17.5 15.5 2-2"}]]);
export const Scan = icon('scan', [["path", {"d": "M3 7V5a2 2 0 0 1 2-2h2"}], ["path", {"d": "M17 3h2a2 2 0 0 1 2 2v2"}], ["path", {"d": "M21 17v2a2 2 0 0 1-2 2h-2"}], ["path", {"d": "M7 21H5a2 2 0 0 1-2-2v-2"}]]);
export const Search = icon('search', [["path", {"d": "m21 21-4.34-4.34"}], ["circle", {"cx": "11", "cy": "11", "r": "8"}]]);
export const ShieldCheck = icon('shield-check', [["path", {"d": "M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"}], ["path", {"d": "m9 12 2 2 4-4"}]]);
export const SkipBack = icon('skip-back', [["path", {"d": "M17.971 4.285A2 2 0 0 1 21 6v12a2 2 0 0 1-3.029 1.715l-9.997-5.998a2 2 0 0 1-.003-3.432z"}], ["path", {"d": "M3 20V4"}]]);
export const SkipForward = icon('skip-forward', [["path", {"d": "M21 4v16"}], ["path", {"d": "M6.029 4.285A2 2 0 0 0 3 6v12a2 2 0 0 0 3.029 1.715l9.997-5.998a2 2 0 0 0 .003-3.432z"}]]);
export const Sliders = icon('sliders-vertical', [["path", {"d": "M10 8h4"}], ["path", {"d": "M12 21v-9"}], ["path", {"d": "M12 8V3"}], ["path", {"d": "M17 16h4"}], ["path", {"d": "M19 12V3"}], ["path", {"d": "M19 21v-5"}], ["path", {"d": "M3 14h4"}], ["path", {"d": "M5 10V3"}], ["path", {"d": "M5 21v-7"}]]);
export const Smartphone = icon('smartphone', [["rect", {"width": "14", "height": "20", "x": "5", "y": "2", "rx": "2", "ry": "2"}], ["path", {"d": "M12 18h.01"}]]);
export const Sparkles = icon('sparkles', [["path", {"d": "M11.017 2.814a1 1 0 0 1 1.966 0l1.051 5.558a2 2 0 0 0 1.594 1.594l5.558 1.051a1 1 0 0 1 0 1.966l-5.558 1.051a2 2 0 0 0-1.594 1.594l-1.051 5.558a1 1 0 0 1-1.966 0l-1.051-5.558a2 2 0 0 0-1.594-1.594l-5.558-1.051a1 1 0 0 1 0-1.966l5.558-1.051a2 2 0 0 0 1.594-1.594z"}], ["path", {"d": "M20 2v4"}], ["path", {"d": "M22 4h-4"}], ["circle", {"cx": "4", "cy": "20", "r": "2"}]]);
export const Square = icon('square', [["rect", {"width": "18", "height": "18", "x": "3", "y": "3", "rx": "2"}]]);
export const Video = icon('video', [["path", {"d": "m16 13 5.223 3.482a.5.5 0 0 0 .777-.416V7.87a.5.5 0 0 0-.752-.432L16 10.5"}], ["rect", {"x": "2", "y": "6", "width": "14", "height": "12", "rx": "2"}]]);
export const Wand2 = icon('wand-sparkles', [["path", {"d": "m21.64 3.64-1.28-1.28a1.21 1.21 0 0 0-1.72 0L2.36 18.64a1.21 1.21 0 0 0 0 1.72l1.28 1.28a1.2 1.2 0 0 0 1.72 0L21.64 5.36a1.2 1.2 0 0 0 0-1.72"}], ["path", {"d": "m14 7 3 3"}], ["path", {"d": "M5 6v4"}], ["path", {"d": "M19 14v4"}], ["path", {"d": "M10 2v2"}], ["path", {"d": "M7 8H3"}], ["path", {"d": "M21 16h-4"}], ["path", {"d": "M11 3H9"}]]);
export const WifiOff = icon('wifi-off', [["path", {"d": "M12 20h.01"}], ["path", {"d": "M8.5 16.429a5 5 0 0 1 7 0"}], ["path", {"d": "M5 12.859a10 10 0 0 1 5.17-2.69"}], ["path", {"d": "M19 12.859a10 10 0 0 0-2.007-1.523"}], ["path", {"d": "M2 8.82a15 15 0 0 1 4.177-2.643"}], ["path", {"d": "M22 8.82a15 15 0 0 0-11.288-3.764"}], ["path", {"d": "m2 2 20 20"}]]);
export const X = icon('x', [["path", {"d": "M18 6 6 18"}], ["path", {"d": "m6 6 12 12"}]]);
export const ZoomIn = icon('zoom-in', [["circle", {"cx": "11", "cy": "11", "r": "8"}], ["line", {"x1": "21", "x2": "16.65", "y1": "21", "y2": "16.65"}], ["line", {"x1": "11", "x2": "11", "y1": "8", "y2": "14"}], ["line", {"x1": "8", "x2": "14", "y1": "11", "y2": "11"}]]);
export const ZoomOut = icon('zoom-out', [["circle", {"cx": "11", "cy": "11", "r": "8"}], ["line", {"x1": "21", "x2": "16.65", "y1": "21", "y2": "16.65"}], ["line", {"x1": "8", "x2": "14", "y1": "11", "y2": "11"}]]);
export const Info = icon('info', [
  ['circle', { cx: '12', cy: '12', r: '10' }],
  ['path', { d: 'M12 16v-4' }],
  ['path', { d: 'M12 8h.01' }],
]);
