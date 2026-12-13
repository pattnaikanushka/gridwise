import { useEffect, useRef } from 'react'
import * as echarts from 'echarts/core'
import { LineChart as EChartsLine } from 'echarts/charts'
import { DataZoomComponent, GridComponent, MarkAreaComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

echarts.use([EChartsLine, DataZoomComponent, GridComponent, MarkAreaComponent, TooltipComponent, CanvasRenderer])

export interface Line { name: string; color: string; x0: number; values: (number | null)[]; dashed?: boolean }
export interface Mark { from: number; to: number; color: string }

interface Props { lines: Line[]; ariaLabel: string; marks?: Mark[]; height?: number; xLabel?: (i: number) => string }

type Option = Parameters<echarts.ECharts['setOption']>[0]
interface TipRow { seriesName: string; color: string; value: [number, number | null] }

const MONO = 'JetBrains Mono, ui-monospace, monospace'
const LINE = '#1A2A40'
const MUTED = '#7B8BA5'

export default function LineChart({ lines, ariaLabel, marks = [], height = 320, xLabel }: Props) {
  const box = useRef<HTMLDivElement>(null)
  const chart = useRef<echarts.ECharts | null>(null)
  const hasData = lines.some(l => l.values.some(v => v !== null))

  useEffect(() => {
    if (!box.current || !hasData) return
    const c = echarts.init(box.current)
    chart.current = c
    const ro = new ResizeObserver(() => c.resize())
    ro.observe(box.current)
    return () => {
      ro.disconnect()
      c.dispose()
      chart.current = null
    }
  }, [hasData])

  useEffect(() => {
    const c = chart.current
    if (!c) return
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const label = (x: number) => (xLabel ? xLabel(x) : String(x))
    const axisText = { color: MUTED, fontFamily: MONO, fontSize: 10 }
    const option: Record<string, unknown> = {
      animation: !reduce,
      animationDuration: 300,
      backgroundColor: 'transparent',
      grid: { left: 52, right: 14, top: 14, bottom: 54 },
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0A1220',
        borderColor: LINE,
        textStyle: { color: '#E8EEF8', fontFamily: MONO, fontSize: 11 },
        formatter: (raw: unknown): string => {
          const rows = (Array.isArray(raw) ? raw : [raw]) as TipRow[]
          const first = rows.find(r => r && Array.isArray(r.value))
          if (!first) return ''
          const x = first.value[0]
          // every building series starts at midnight, so the hour of day is the index modulo 24
          const hour = String(((x % 24) + 24) % 24).padStart(2, '0') + ':00'
          const body = rows
            .filter(r => r && Array.isArray(r.value) && r.value[1] !== null && r.value[1] !== undefined)
            .map(r => '<span style="color:' + r.color + '">&#9679;</span> ' + r.seriesName + ': ' + Number(r.value[1]).toFixed(2))
            .join('<br/>')
          return label(x) + ' ' + hour + '<br/>' + body
        },
      },
      xAxis: {
        type: 'value',
        min: 'dataMin',
        max: 'dataMax',
        axisLine: { lineStyle: { color: LINE } },
        axisLabel: { ...axisText, formatter: (v: number | string) => label(Number(v)) },
        splitLine: { show: false },
      },
      yAxis: {
        type: 'value',
        axisLabel: axisText,
        splitLine: { lineStyle: { color: LINE } },
      },
      dataZoom: [{
        type: 'slider',
        height: 16,
        bottom: 6,
        borderColor: LINE,
        backgroundColor: 'transparent',
        fillerColor: 'rgba(47,230,200,0.15)',
        textStyle: axisText,
        labelFormatter: (v: number | string) => label(Number(v)),
      }],
      series: lines.map((l, k) => ({
        name: l.name,
        type: 'line',
        showSymbol: false,
        connectNulls: false,
        lineStyle: { color: l.color, width: 1.6, type: l.dashed ? 'dashed' : 'solid' },
        itemStyle: { color: l.color },
        data: l.values.map((v, i) => [l.x0 + i, v]),
        markArea: k === 0 && marks.length
          ? {
              silent: true,
              data: marks.map(mk => [
                { xAxis: mk.from, itemStyle: { color: mk.color, opacity: 0.2 } },
                { xAxis: Math.max(mk.to, mk.from + 0.5) },
              ]),
            }
          : undefined,
      })),
    }
    c.setOption(option as unknown as Option, true)
  }, [lines, marks, xLabel, hasData])

  if (!hasData) return <p className='label'>No data</p>
  return <div ref={box} role='img' aria-label={ariaLabel} className='chart' style={{ height }} />
}