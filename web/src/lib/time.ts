export const toMs = (s: string) => Date.parse(s.replace(' ', 'T') + 'Z')

export const hoursBetween = (a: string, b: string) => Math.round((toMs(b) - toMs(a)) / 3600000)

export function labelAt(start: string, i: number) {
  const d = new Date(toMs(start) + i * 3600000)
  return (d.getUTCMonth() + 1) + '/' + d.getUTCDate()
}