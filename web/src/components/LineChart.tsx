import * as d3 from 'd3'

export interface Line { name: string; color: string; x0: number; values: (number | null)[]; dashed?: boolean }
export interface Mark { from: number; to: number; color: string }

interface Props { lines: Line[]; ariaLabel: string; marks?: Mark[]; height?: number; xLabel?: (i: number) => string }

export default function LineChart({ lines, ariaLabel, marks = [], height = 320, xLabel }: Props) {
  const W = 1000
  const m = { t: 12, r: 12, b: 28, l: 48 }
  const pts: { x: number; y: number }[] = []
  lines.forEach(l => l.values.forEach((v, i) => { if (v !== null) pts.push({ x: l.x0 + i, y: v }) }))
  if (pts.length === 0) return <p className='label'>No data</p>
  const xe = d3.extent(pts, p => p.x) as [number, number]
  const ye = d3.extent(pts, p => p.y) as [number, number]
  const x = d3.scaleLinear().domain(xe).range([m.l, W - m.r])
  const y = d3.scaleLinear().domain([Math.min(0, ye[0]), ye[1] * 1.05]).range([height - m.b, m.t])
  const draw = (l: Line) => {
    const gen = d3.line<number | null>().defined(v => v !== null).x((_, i) => x(l.x0 + i)).y(v => y(v as number))
    return gen(l.values) || ''
  }
  return (
    <svg viewBox={'0 0 ' + W + ' ' + height} className='chart' role='img' aria-label={ariaLabel}>
      {marks.map((mk, i) => (
        <rect key={i} x={x(mk.from)} y={m.t} width={Math.max(2, x(mk.to) - x(mk.from))} height={height - m.b - m.t} fill={mk.color} opacity={0.2} />
      ))}
      {y.ticks(4).map(t => (
        <g key={t}>
          <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} stroke='#1A2A40' />
          <text x={m.l - 8} y={y(t) + 4} textAnchor='end' className='tick'>{t}</text>
        </g>
      ))}
      {x.ticks(6).map(t => (
        <text key={t} x={x(t)} y={height - 8} textAnchor='middle' className='tick'>{xLabel ? xLabel(t) : t}</text>
      ))}
      {lines.map(l => (
        <path key={l.name} d={draw(l)} fill='none' stroke={l.color} strokeWidth={1.6} strokeDasharray={l.dashed ? '5 4' : undefined} />
      ))}
    </svg>
  )
}