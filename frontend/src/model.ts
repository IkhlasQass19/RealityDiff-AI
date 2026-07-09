export type Box = [number, number, number, number];
export interface Change {
  id: string;
  kind: string;
  label: string;
  relevance: string;
  confidence: number;
  reason: string;
  rule_reason?: string;
  before_id?: string | null;
  after_id?: string | null;
  before_box: Box | null;
  after_box: Box | null;
}
export interface Comparison {
  id: string;
  environment: string;
  created_at: string;
  profile: string;
  analysis_status?: 'compared' | 'insufficient_quality' | 'unaligned';
  domain?: string;
  width: number;
  height: number;
  alignment: {
    reliable: boolean;
    method?: string;
    overlap?: number;
    median_error_px?: number | null;
  };
  pixels?: { raw_fraction: number; corrected_fraction: number | null };
  alerts?: string[];
  detections?: Record<
    'before' | 'after',
    { id: string; label: string; box: Box }[]
  >;
  assets: Record<
    'before' | 'after' | 'change_mask' | 'before_overlay' | 'after_overlay',
    string
  >;
  changes: Change[];
  warnings: string[];
  summary: string;
}
export interface Answer {
  answer: string;
  evidence_ids: string[];
}
export const percent = (n: number) => `${Math.round(n * 100)}%`;
export const title = (s: string) =>
  s.replace(/_/g, ' ').replace(/^./, (first) => first.toUpperCase());
export const date = (s: string) =>
  new Intl.DateTimeFormat(undefined, {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  }).format(new Date(s));
export const visibleChanges = (c: Comparison) =>
  c.changes.filter((ch) => ch.kind !== 'unchanged');

export async function json<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  const data = response.headers
    .get('content-type')
    ?.includes('application/json')
    ? await response.json()
    : null;
  if (!response.ok || data === null) {
    const detail =
      typeof data?.detail === 'string'
        ? data.detail
        : `Request failed (HTTP ${response.status}).`;
    throw new Error(detail);
  }
  return data as T;
}

export function demoAnswer(c: Comparison, question: string): Answer {
  const q = question.trim().toLowerCase();
  const all = visibleChanges(c);
  if (/\b(why|cause|who|responsible|safe|danger|stolen|damage[d]?)\b/.test(q)) {
    return {
      answer:
        'The available evidence describes visible differences. It does not establish a cause, an actor or a safety judgment.',
      evidence_ids: [],
    };
  }
  const aliases: Record<string, string[]> = {
    relocated: ['moved', 'relocation'],
    modified: ['modification', 'altered'],
    added: ['new', 'addition'],
    removed: ['missing', 'removal'],
    ambiguous: ['uncertain'],
  };
  const requestedKind = Object.entries(aliases)
    .filter(([kind, words]) => [kind, ...words].some((x) => q.includes(x)))
    .map(([kind]) => kind);
  const targeted = all.filter(
    (ch) =>
      q.includes(ch.id.toLowerCase()) ||
      q.includes(ch.label.toLowerCase()) ||
      requestedKind.includes(ch.kind) ||
      q.includes(ch.relevance.toLowerCase())
  );
  const overview =
    /^(what (changed|changes)|which objects changed|summari[sz]e|list (all |the )?(changes|evidence)|show (all |the )?changes)/.test(
      q
    );
  const rows = targeted.length > 0 ? targeted : overview ? all : [];
  if (!rows.length)
    return {
      answer: requestedKind.length
        ? 'No matching change is recorded in this example.'
        : overview
          ? c.summary
          : 'The example can look up a recorded object, change type or evidence ID. Try “What changed?” for an overview.',
      evidence_ids: [],
    };
  return {
    answer: rows
      .map(
        (ch) =>
          `${ch.id} · ${title(ch.label)} — ${title(ch.kind)}. ${ch.reason}`
      )
      .join('\n'),
    evidence_ids: rows.map((ch) => ch.id),
  };
}
