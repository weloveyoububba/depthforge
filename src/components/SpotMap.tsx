import React, { useId } from 'react';
import { MAIN, SPOTS } from '../engine/photoSides';

/** Center of a spot on the map. The front of the item faces down, toward you. */
const place = (turn: number, r: number, c = 110): [number, number] => {
  const a = (turn * Math.PI) / 180;
  return [c + r * Math.sin(a), c + r * Math.cos(a)];
};

/** Tiny map for a button: where to stand for one photo */
export const SpotMark: React.FC<{ turn: number; lit: boolean }> = ({ turn, lit }) => {
  const [x, y] = place(turn, 15, 20);
  return (
    <svg viewBox="0 0 40 40" className="h-full w-full" aria-hidden="true">
      <circle cx="20" cy="20" r="15" fill="none" stroke="#334155" strokeWidth="1.2" strokeDasharray="2.5 3" />
      <rect x="14" y="15" width="12" height="10" rx="2" fill="#1C2534" stroke="#64748b" strokeWidth="1.2" />
      <path d="M 17 25 h 6" stroke="#e2e8f0" strokeWidth="1.8" strokeLinecap="round" />
      <circle cx={x} cy={y} r="4.2" fill={lit ? '#22d3ee' : '#94a3b8'} />
    </svg>
  );
};

interface SpotMapProps {
  /** Which spot to stand on, by its place in SPOTS */
  at: number;
  /** The spots to visit, in walking order */
  order: number[];
  /** Photos taken so far, shown where they were taken from */
  previews: (string | null)[];
}

/** Map seen from above: the item in the middle, you walk around it */
export const SpotMap: React.FC<SpotMapProps> = ({ at, order, previews }) => {
  const id = useId();
  const { turn, name } = SPOTS[at];
  const eight = order.length > MAIN;
  const [x, y] = place(turn, 78);
  // What the phone sees from there
  const [ax, ay] = place(turn - 22, 34);
  const [bx, by] = place(turn + 22, 34);
  // The way to walk from the photo before this one
  const [fx, fy] = place(turn - (eight ? 45 : 90) + (eight ? 14 : 17), 78);
  const [tx, ty] = place(turn - 17, 78);
  const tip = (turn * Math.PI) / 180 - 0.3;
  return (
    <svg
      viewBox="0 0 220 220"
      className="min-h-[120px] w-full max-w-[280px] flex-1"
      style={{ maxHeight: 280 }}
      role="img"
      aria-label={`Seen from above: stand at the ${name.toLowerCase()} of the item`}
    >
      <circle cx="110" cy="110" r="78" fill="none" stroke="#2A3344" strokeWidth="2" strokeDasharray="5 6" />
      {at > 0 && (
        <>
          <path d={`M ${fx} ${fy} A 78 78 0 0 0 ${tx} ${ty}`} fill="none" stroke="#67e8f9" strokeWidth="2.5" />
          <path
            d="M -7 -5 L 0 0 L -7 5"
            transform={`translate(${tx} ${ty}) rotate(${(-tip * 180) / Math.PI})`}
            fill="none"
            stroke="#67e8f9"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </>
      )}
      <path d={`M ${x} ${y} L ${ax} ${ay} L ${bx} ${by} Z`} fill="#22d3ee" opacity="0.16" />
      <rect x="84" y="92" width="52" height="36" rx="7" fill="#1C2534" stroke="#475569" strokeWidth="2" />
      <text x="110" y="122" textAnchor="middle" fontSize="11" fill="#cbd5e1">
        front
      </text>
      {SPOTS.map((s, i) => {
        const step = order.indexOf(i);
        if (step < 0) return null;
        const [cx, cy] = place(s.turn, 78);
        const here = i === at;
        const r = here ? 17 : eight ? 14 : 17;
        return (
          <g key={s.turn}>
            <circle cx={cx} cy={cy} r={r} fill={here ? '#22d3ee' : '#131822'} stroke={here || previews[i] ? '#22d3ee' : '#475569'} strokeWidth="2" />
            {here ? (
              <g fill="none" stroke="#0b1220" strokeWidth="2" strokeLinejoin="round">
                <path d={`M ${cx - 9} ${cy - 4} h 4 l 2 -3 h 6 l 2 3 h 4 v 10 h -18 z`} />
                <circle cx={cx} cy={cy + 1} r="2.6" />
              </g>
            ) : previews[i] ? (
              <>
                <clipPath id={`${id}-${i}`}>
                  <circle cx={cx} cy={cy} r={r - 1} />
                </clipPath>
                <image href={previews[i]!} x={cx - r} y={cy - r} width={r * 2} height={r * 2} preserveAspectRatio="xMidYMid slice" clipPath={`url(#${id}-${i})`} />
              </>
            ) : (
              (
                <text x={cx} y={cy + 4.5} textAnchor="middle" fontSize="13" fontWeight="600" fill="#cbd5e1">
                  {step + 1}
                </text>
              )
            )}
          </g>
        );
      })}
    </svg>
  );
};
