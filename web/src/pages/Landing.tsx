import { useEffect, useMemo, useRef } from 'react'
import { Link } from 'react-router-dom'
import gsap from 'gsap'
import { useJSON, type Building, type Forecast, type Metrics } from '../lib/data'

function Ribbon({ values }: { values: number[] }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current
    if (!canvas || values.length < 10) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const dpr = window.devicePixelRatio || 1
    const max = Math.max(...values) || 1
    let raf = 0
    let t = 0
    const draw = () => {
      const w = (canvas.width = canvas.clientWidth * dpr)
      const h = (canvas.height = canvas.clientHeight * dpr)
      ctx.clearRect(0, 0, w, h)
      for (let k = 0; k < 5; k++) {
        ctx.beginPath()
        for (let i = 0; i < values.length; i++) {
          const px = (i / (values.length - 1)) * w
          const wave = Math.sin(i / 9 + t + k) * 4 * dpr
          const py = h * 0.85 - (values[i] / max) * h * 0.6 - k * 10 * dpr + wave
          if (i === 0) ctx.moveTo(px, py)
          else ctx.lineTo(px, py)
        }
        ctx.strokeStyle = k === 0 ? '#2FE6C8' : 'rgba(61,123,255,' + (0.5 - k * 0.09) + ')'
        ctx.lineWidth = dpr
        ctx.stroke()
      }
      t += 0.01
      if (!reduce) raf = requestAnimationFrame(draw)
    }
    draw()
    return () => cancelAnimationFrame(raf)
  }, [values])
  return <canvas ref={ref} className='ribbon' role='img' aria-label='Recent hourly energy use for a showcase building' />
}

const pct = (x: number) => (x * 100).toFixed(0) + '%'

export default function Landing() {
  const { data: metrics } = useJSON<Metrics>('metrics.json')
  const { data: buildings } = useJSON<Building[]>('buildings.json')
  const first = buildings && buildings.length ? buildings[0].id : null
  const { data: fc } = useJSON<Forecast>(first ? 'forecasts/' + first + '.json' : null)
  const values = useMemo(() => (fc ? (fc.series.slice(0, 336).filter(v => v !== null) as number[]) : []), [fc])

  useEffect(() => {
    const ctx = gsap.context(() => {
      gsap.from('.reveal', { y: 40, opacity: 0, duration: 0.9, stagger: 0.08, ease: 'power3.out' })
    })
    return () => ctx.revert()
  }, [])

  const ttm = metrics?.forecast.results.all?.ttm
  const best = metrics ? Object.entries(metrics.anomaly.methods).sort((a, b) => b[1].f1 - a[1].f1)[0] : null

  return (
    <>
      <div className='wrap'>
        <p className='label reveal'>Energy intelligence for buildings / ML Empowerment Build Challenge 4.0</p>
        <h1 className='big reveal'>Predict energy.<br />Detect <em>anomalies.</em><br />Understand it.</h1>
      </div>
      <Ribbon values={values} />
      <div className='wrap'>
        <div className='grid3 reveal'>
          <div className='frame stat'>
            <span className='label'>Unseen test buildings</span>
            <b>{metrics ? metrics.forecast.n_test_buildings : '...'}</b>
          </div>
          <div className='frame stat'>
            <span className='label'>Energy-TTM beat same-as-last-week on</span>
            <b>{ttm ? pct(ttm.win_rate_vs_naive168) : '...'}</b>
            <span className='label'>of buildings, by MAE</span>
          </div>
          <div className='frame stat'>
            <span className='label'>Best anomaly F1 ({best ? best[0] : '...'})</span>
            <b>{best ? best[1].f1.toFixed(2) : '...'}</b>
            <span className='label'>on held-out buildings</span>
          </div>
        </div>
        <p className='label' style={{ marginTop: 16 }}>All numbers come from results/metrics.json. This is a replay of held-out data, not a live system.</p>
        <div className='rule' />
        <div className='landing-actions'>
          <Link className='btn' to='/desk'>Open the investigation desk</Link>
          <Link className='btn' to='/lab'>See the experiments</Link>
        </div>
      </div>
    </>
  )
}