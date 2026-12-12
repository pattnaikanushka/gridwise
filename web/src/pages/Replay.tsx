import { useState } from 'react'
import LineChart from '../components/LineChart'
import { hoursBetween, labelAt } from '../lib/time'
import { useJSON, type Building, type Forecast } from '../lib/data'

const methods = ['ttm', 'naive168', 'xgb', 'naive24'] as const
const colors: Record<string, string> = { ttm: '#2FE6C8', naive168: '#3D7BFF', xgb: '#FFB020', naive24: '#7B8BA5' }
const names: Record<string, string> = { ttm: 'Energy-TTM', naive168: 'Same as last week', xgb: 'XGBoost', naive24: 'Same as yesterday' }

function mae(a: number[], b: number[]) {
  return a.reduce((s, v, i) => s + Math.abs(v - b[i]), 0) / a.length
}

export default function Replay() {
  const { data: buildings } = useJSON<Building[]>('buildings.json')
  const [sel, setSel] = useState<string | null>(null)
  const [k, setK] = useState(0)
  const id = sel ?? (buildings && buildings.length ? buildings[0].id : null)
  const { data: fc, error } = useJSON<Forecast>(id ? 'forecasts/' + id + '.json' : null)

  if (error) return <div className='wrap'><p className='label'>{error}</p></div>
  if (!fc || !buildings) return <div className='wrap'><p className='label'>Loading</p></div>

  const kk = Math.min(k, fc.origins.length - 1)
  const idx = hoursBetween(fc.start, fc.origins[kk])
  const actual = fc.actual[kk]

  return (
    <div className='wrap'>
      <p className='label'>02 / Replay</p>
      <h2 className='big' style={{ fontSize: 'clamp(32px, 5vw, 64px)' }}>Forecast made then, truth since</h2>
      <p className='label' style={{ margin: '12px 0' }}>Replay of held-out data. At each moment a forecast uses only the 168 hours before it.</p>
      <select value={id ?? ''} onChange={e => { setSel(e.target.value); setK(0) }}>
        {buildings.map(b => <option key={b.id} value={b.id}>Building {b.id}</option>)}
      </select>
      <div className='frame' style={{ marginTop: 16 }}>
        <p className='label'>Forecast moment: {fc.origins[kk].replace('T', ' ')}</p>
        <input type='range' min={0} max={fc.origins.length - 1} value={kk} onChange={e => setK(Number(e.target.value))} />
        <div className='legend label'>
          <span><i style={{ background: '#E8EEF8' }} />Actual</span>
          {methods.map(m => <span key={m}><i style={{ background: colors[m] }} />{names[m]}</span>)}
        </div>
        <LineChart
          ariaLabel={`Actual and forecast hourly kWh for building ${fc.building_id} at ${fc.origins[kk]}.`}
          lines={[
            { name: 'history', color: '#7B8BA5', x0: idx - 168, values: fc.series.slice(idx - 168, idx + 1) },
            { name: 'actual', color: '#E8EEF8', x0: idx, values: actual },
            ...methods.map(m => ({ name: m, color: colors[m], x0: idx, values: fc[m][kk], dashed: m !== 'ttm' })),
          ]}
          marks={[{ from: idx, to: idx + 23, color: '#2FE6C8' }]}
          xLabel={i => labelAt(fc.start, i)}
        />
      </div>
      <div className='frame' style={{ marginTop: 16 }}>
        <p className='label'>Average error for this one forecast (kWh, lower is better)</p>
        <div className='table-scroll compact' role='region' aria-label='Average forecast error table' tabIndex={0}>
          <table>
            <tbody>
              {methods.map(m => <tr key={m}><td>{names[m]}</td><td>{mae(actual, fc[m][kk]).toFixed(2)}</td></tr>)}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}