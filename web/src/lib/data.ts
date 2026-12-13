import { useEffect, useState } from 'react'

export interface Building { id: string; n_events: number; n_high: number; mae_naive168: number; mae_ttm: number; ttm_gain_vs_naive168: number }

export interface EvidenceEvent {
  start: string; end: string; start_idx: number; end_idx: number; hours: number
  observed_mean_kwh: number; expected_mean_kwh: number | null; ratio_to_expected: number | null
  detectors_fired: string[]; n_agree: number; severity: 'high' | 'medium' | 'low'
  pattern: string; matches_dataset_label: boolean; cause_status: string
  summary: string; suggested_checks: string[]
}

export interface Forecast {
  building_id: string; start: string; series: (number | null)[]; origins: string[]
  actual: number[][]; naive24: number[][]; naive168: number[][]; xgb: number[][]; ttm: number[][]
  band_note: string; band_q10: number[]; band_q90: number[]
}

interface ForecastStat { n_buildings: number; mae_median: number; mae_q25: number; mae_q75: number; rmse_median: number; nrmse_median: number; win_rate_vs_naive168: number }
interface AnomalyStat { threshold: number; precision: number; recall: number; f1: number; auprc: number; event_recall: number | null; n_events: number; flag_rate: number }

interface BlockStat { threshold: number; precision: number; recall: number; f1: number; auprc: number }

export interface Metrics {
  forecast: {
    n_test_buildings: number; n_train_buildings: number; n_test_buildings_in_split: number
    windows_per_building: { min: number; median: number; max: number; total: number }
    results: Record<string, Record<string, ForecastStat>>
  }
  anomaly: {
    n_test_buildings: number; test_anomaly_rate: number
    n_scored_hours: number; n_anomalous_scored_hours: number
    methods: Record<string, AnomalyStat>
  }
  anomaly_blocks: {
    block_hours: number; n_test_blocks: number; n_anomalous_test_blocks: number; note: string
    methods: Record<string, BlockStat>
  }
}

export async function loadJSON<T>(path: string): Promise<T> {
  const res = await fetch(import.meta.env.BASE_URL + 'data/' + path)
  if (!res.ok) throw new Error('Could not load ' + path)
  return res.json() as Promise<T>
}

export function useJSON<T>(path: string | null) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    if (!path) return
    let alive = true
    setData(null)
    setError(null)
    loadJSON<T>(path).then(d => { if (alive) setData(d) }).catch(e => { if (alive) setError(String(e)) })
    return () => { alive = false }
  }, [path])
  return { data, error }
}