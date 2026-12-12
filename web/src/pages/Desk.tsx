import { useMemo, useState } from 'react'
import LineChart from '../components/LineChart'
import { labelAt } from '../lib/time'
import { useJSON, type Building, type EvidenceEvent, type Forecast } from '../lib/data'

const rank = { high: 0, medium: 1, low: 2 }

export default function Desk() {
  const { data: buildings } = useJSON<Building[]>('buildings.json')
  const [sel, setSel] = useState<string | null>(null)
  const [ei, setEi] = useState(0)
  const sorted = useMemo(() => (buildings ? [...buildings].sort((a, b) => b.n_high - a.n_high) : []), [buildings])
  const id = sel ?? (sorted.length ? sorted[0].id : null)
  const { data: fc } = useJSON<Forecast>(id ? 'forecasts/' + id + '.json' : null)
  const { data: raw } = useJSON<EvidenceEvent[]>(id ? 'evidence/' + id + '.json' : null)
  const events = useMemo(
    () => (raw ? [...raw].sort((a, b) => rank[a.severity] - rank[b.severity] || b.n_agree - a.n_agree) : []),
    [raw],
  )
  const ev = events[ei] ?? null

  let chart = null
  if (fc && ev) {
    const from = Math.max(0, ev.start_idx - 168)
    const to = Math.min(fc.series.length, ev.end_idx + 169)
    chart = (
      <LineChart
        lines={[{ name: 'actual', color: '#E8EEF8', x0: from, values: fc.series.slice(from, to) }]}
        ariaLabel='Hourly kWh for the selected building. The red band marks the flagged event.'
        marks={[{ from: ev.start_idx, to: ev.end_idx, color: '#FF4D5E' }]}
        xLabel={i => labelAt(fc.start, i)}
      />
    )
  }

  return (
    <div className='wrap'>
      <p className='label'>01 / Investigation desk</p>
      <h2 className='big' style={{ fontSize: 'clamp(32px, 5vw, 64px)' }}>Where to look first</h2>
      <div className='rule' />
      <div className='grid2'>
        <div className='frame'>
          <p className='label' style={{ marginBottom: 8 }}>Buildings, most high-severity alerts first</p>
          {sorted.map(b => (
            <button key={b.id} className={'item' + (b.id === id ? ' on' : '')} onClick={() => { setSel(b.id); setEi(0) }}>
              Building {b.id} / {b.n_high} high / {b.n_events} events
            </button>
          ))}
        </div>
        <div>
          {events.length === 0 && <p className='label'>No flagged events for this building.</p>}
          {ev && (
            <>
              <div className='frame'>
                <span className={'tag ' + ev.severity}>{ev.severity}</span>{' '}
                <span className='label'>{ev.start} to {ev.end} / {ev.hours} h</span>
                <p style={{ margin: '12px 0' }}>{ev.summary}</p>
                <p className='label'>Detectors that flagged it: {ev.detectors_fired.join(', ')}</p>
                {ev.matches_dataset_label && <p className='label' style={{ color: 'var(--teal)' }}>Overlaps a human-labelled anomaly in the dataset</p>}
                <p className='label' style={{ marginTop: 12 }}>Worth checking (we do not know the cause)</p>
                <ul style={{ marginLeft: 20 }}>{ev.suggested_checks.map(c => <li key={c}>{c}</li>)}</ul>
              </div>
              <div className='frame' style={{ marginTop: 16 }}>
                <p className='label'>Hourly kWh, one week either side. Red band = flagged period.</p>
                {chart}
              </div>
              <p className='label' style={{ marginTop: 16 }}>Events for this building ({events.length})</p>
              {events.slice(0, 12).map((e, i) => (
                <button key={e.start} className={'item' + (i === ei ? ' on' : '')} onClick={() => setEi(i)}>
                  {e.severity.toUpperCase()} / {e.start} / {e.pattern}
                </button>
              ))}
            </>
          )}
        </div>
      </div>
    </div>
  )
}