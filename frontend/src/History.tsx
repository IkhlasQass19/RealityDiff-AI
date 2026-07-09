import { useEffect, useState, type FormEvent } from 'react';
import { Archive, ArrowUpRight, Clock3, Images, ListFilter, Search } from 'lucide-react';
import { date, json, title, visibleChanges, type Comparison } from './model';
import './secondary.css';

interface Query {
  q: string;
  environment: string;
}
export function History({
  open,
  demo,
}: {
  open: (c: Comparison) => void;
  demo: Comparison | null;
}) {
  const [q, setQ] = useState('');
  const [environment, setEnvironment] = useState('');
  const [query, setQuery] = useState<Query>({ q: '', environment: '' });
  const [rows, setRows] = useState<Comparison[]>([]);
  const [busy, setBusy] = useState(true);
  const [offset, setOffset] = useState(0);
  const [more, setMore] = useState(false);
  const [error, setError] = useState('');
  const [timeline, setTimeline] = useState(false);
  const [object, setObject] = useState('all');
  useEffect(() => {
    const ctrl = new AbortController();
    setBusy(true);
    setError('');
    const params = new URLSearchParams({ limit: '50', offset: String(offset) });
    if (query.q) params.set('q', query.q);
    if (query.environment) params.set('environment', query.environment);
    json<{ items: Comparison[] }>(`/api/comparisons?${params}`, {
      signal: ctrl.signal,
    })
      .then((r) => {
        if (ctrl.signal.aborted) return;
        setRows((old) =>
          offset
            ? [
                ...old,
                ...r.items.filter((c) => !old.some((prev) => prev.id === c.id)),
              ]
            : r.items
        );
        setMore(r.items.length === 50);
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) {
          setError(e instanceof Error ? e.message : 'Could not load history.');
          if (!offset) setRows([]);
          setMore(false);
        }
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setBusy(false);
      });
    return () => ctrl.abort();
  }, [query, offset]);
  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setOffset(0);
    setObject('all');
    setQuery({ q: q.trim(), environment: environment.trim() });
  }
  const events = rows
    .flatMap((c) => visibleChanges(c).map((ch) => ({ c, ch })))
    .sort((a, b) => Date.parse(b.c.created_at) - Date.parse(a.c.created_at));
  const labels = [...new Set(events.map((r) => r.ch.label))].sort();
  const visible = events.filter(
    (r) => object === 'all' || object === r.ch.label
  );
  return (
    <div className="history-page">
      <div className="archive-intro">
        <div>
          <h1>Visual history</h1>
          <p>Search comparisons or follow an object class across captures.</p>
        </div>
      </div>
      <section className="panel history-search">
        <form onSubmit={submit}>
          <label>
            Search historical changes
            <span className="input-icon">
              <Search size={16} />
              <input
                placeholder="e.g. relocated equipment"
                maxLength={512}
                value={q}
                onChange={(e) => setQ(e.target.value)}
              />
            </span>
          </label>
          <label>
            Environment
            <input
              placeholder="All environments"
              maxLength={96}
              value={environment}
              onChange={(e) => setEnvironment(e.target.value)}
            />
          </label>
          <button className="primary-btn" type="submit">
            Search
          </button>
        </form>
      </section>
      <section className="panel history-results">
        <div className="panel-head">
          <div className="tool-switches">
            <button aria-pressed={!timeline} onClick={() => setTimeline(false)}>
              <Images />
              Comparisons
            </button>
            <button aria-pressed={timeline} onClick={() => setTimeline(true)}>
              <Clock3 />
              Object timeline
            </button>
          </div>
          {timeline && (
            <label className="timeline-filter">
              <ListFilter size={15} />
              <select
                aria-label="Object class filter"
                value={object}
                onChange={(e) => setObject(e.target.value)}
              >
                <option value="all">All objects</option>
                {labels.map((l) => (
                  <option key={l}>{l}</option>
                ))}
              </select>
            </label>
          )}
        </div>
        {busy && !offset ? (
          <p className="empty-small" role="status">
            Loading history…
          </p>
        ) : error ? (
          <p className="empty-small" role="alert">
            History unavailable. {error}
          </p>
        ) : !rows.length ? (
          <div className="archive-empty">
            <Archive size={24} aria-hidden="true" />
            <p>
              {query.q || query.environment
                ? 'No comparisons match this search.'
                : 'Your completed comparisons will appear here.'}
            </p>
          </div>
        ) : timeline ? (
          <div>
            {!visible.length && (
              <p className="empty-small">
                No object changes in the selected comparisons.
              </p>
            )}
            {visible.map(({ c, ch }) => (
              <button
                className="timeline-row"
                key={`${c.id}-${ch.id}`}
                onClick={() => open(c)}
              >
                <span className={`kind-tag kind-${ch.kind}`}>
                  <i />
                  {title(ch.kind)}
                </span>
                <span>
                  <strong>{title(ch.label)}</strong>
                  <small>
                    {c.environment} · {ch.id}
                  </small>
                </span>
                <time>{date(c.created_at)}</time>
                <ArrowUpRight size={15} />
              </button>
            ))}
          </div>
        ) : (
          <div>
            {rows.map((c) => (
              <button
                className="history-row"
                key={c.id}
                onClick={() => open(c)}
              >
                <img src={c.assets.after} alt="" loading="lazy" />
                <span>
                  <strong>{c.environment}</strong>
                  <small>{date(c.created_at)}</small>
                </span>
                <span className="history-count">
                  {visibleChanges(c).length} changes
                </span>
                <ArrowUpRight size={16} />
              </button>
            ))}
          </div>
        )}
        {more && (
          <div className="load-history">
            <button
              className="secondary-btn"
              disabled={busy}
              onClick={() => setOffset((x) => x + 50)}
            >
              {busy ? 'Loading…' : 'Load more comparisons'}
            </button>
          </div>
        )}
      </section>
      {demo && (
        <button className="archive-example" onClick={() => open(demo)}>
          <span className="archive-example-pair" aria-hidden="true">
            <img src={demo.assets.before} alt="" />
            <img src={demo.assets.after} alt="" />
          </span>
          <span>
            <strong>{demo.environment}</strong>
            <small>Open bundled example</small>
          </span>
          <ArrowUpRight size={18} aria-hidden="true" />
        </button>
      )}
    </div>
  );
}
