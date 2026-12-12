import { useState } from 'react'
import LineChart from '../components/LineChart'
import { labelAt } from '../lib/time'
import { useJSON, type Building, type Forecast } from '../lib/data'

const HOURS_IN_FOURTEEN_DAYS = 14 * 24
const MAX_BUILDINGS = 6

function BuildingCard({ building }: { building: Building }) {
  const { data: forecast, error } = useJSON<Forecast>('forecasts/' + building.id + '.json')

  if (error) return <div className='frame'><p className='label'>{error}</p></div>
  if (!forecast) return <div className='frame'><p className='label'>Loading building {building.id}</p></div>

  const from = Math.max(0, forecast.series.length - HOURS_IN_FOURTEEN_DAYS)
  const recent = forecast.series.slice(from)

  return (
    <article className='frame' style={{ minWidth: 0 }}>
      <LineChart
        lines={[{ name: 'hourly kWh', color: '#2FE6C8', x0: from, values: recent }]}
        ariaLabel={`Hourly kWh for building ${building.id} over the latest 14 days.`}
        height={190}
        xLabel={i => labelAt(forecast.start, i)}
      />
      <p className='label' style={{ marginTop: 12 }}>Building {building.id}</p>
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1fr)', gap: 12, marginTop: 8 }}>
        <div>
          <p className='label'>High-severity events</p>
          <p>{building.n_high}</p>
        </div>
        <div style={{ minWidth: 0 }}>
          <p className='label'>Energy-TTM vs last-week MAE</p>
          <p style={{ overflowWrap: 'anywhere' }}>
            TTM {building.mae_ttm.toFixed(2)} / last week {building.mae_naive168.toFixed(2)} kWh
          </p>
        </div>
      </div>
    </article>
  )
}

export default function Fleet() {
  const { data: buildings, error } = useJSON<Building[]>('buildings.json')
  const [selected, setSelected] = useState<string[]>([])

  function toggleBuilding(id: string, checked: boolean) {
    setSelected(current => {
      if (!checked) return current.filter(selectedId => selectedId !== id)
      if (current.length >= MAX_BUILDINGS || current.includes(id)) return current
      return [...current, id]
    })
  }

  if (error) return <div className='wrap'><p className='label'>{error}</p></div>
  if (!buildings) return <div className='wrap'><p className='label'>Loading buildings</p></div>

  const selectedBuildings = selected
    .map(id => buildings.find(building => building.id === id))
    .filter((building): building is Building => building !== undefined)

  return (
    <div className='wrap'>
      <p className='label'>03 / Fleet</p>
      <h2 className='big' style={{ fontSize: 'clamp(32px, 5vw, 64px)' }}>Building fleet</h2>
      <p className='label' style={{ margin: '12px 0' }}>
        Select up to six buildings to compare their latest 14 days of hourly energy use.
      </p>

      <section className='frame' aria-label='Choose buildings'>
        <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12, marginBottom: 8 }}>
          <p className='label'>Buildings</p>
          <p className='label'>{selected.length} / {MAX_BUILDINGS} selected</p>
        </div>
        {buildings.map(building => {
          const checked = selected.includes(building.id)
          const disabled = !checked && selected.length >= MAX_BUILDINGS
          return (
            <label
              key={building.id}
              className={'item' + (checked ? ' on' : '')}
              style={{ display: 'flex', alignItems: 'center', gap: 10, cursor: disabled ? 'not-allowed' : 'pointer' }}
            >
              <input
                type='checkbox'
                checked={checked}
                disabled={disabled}
                onChange={event => toggleBuilding(building.id, event.target.checked)}
                style={{ accentColor: 'var(--teal)', flexShrink: 0 }}
              />
              <span>Building {building.id}</span>
              <span className='label' style={{ marginLeft: 'auto', textAlign: 'right' }}>{building.n_high} high</span>
            </label>
          )
        })}
      </section>

      {selectedBuildings.length > 0
        ? <section className='grid3' aria-label='Selected building charts' style={{ marginTop: 16 }}>
            {selectedBuildings.map(building => <BuildingCard key={building.id} building={building} />)}
          </section>
        : <p className='label' style={{ marginTop: 16 }}>Choose one or more buildings to see their charts.</p>}
    </div>
  )
}
