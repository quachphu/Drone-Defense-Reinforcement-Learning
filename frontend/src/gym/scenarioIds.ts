/** Canonical scenario ids shared with swarm/scenarios.py normalize_scenario_id(). */
export function normalizeScenarioId(id: string): string {
  return id === 'hunt-and-seek' ? 'track-and-intercept' : id
}

export function sameScenarioId(a?: string, b?: string): boolean {
  if (!a || !b) return true
  return normalizeScenarioId(a) === normalizeScenarioId(b)
}
