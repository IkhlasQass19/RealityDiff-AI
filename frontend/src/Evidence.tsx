import { useState, type FormEvent } from 'react';
import {
  ArrowUp,
  ChevronDown,
  ChevronRight,
  MessageSquare,
  ListFilter,
  LoaderCircle,
  ScanLine,
} from 'lucide-react';
import {
  demoAnswer,
  json,
  percent,
  title,
  visibleChanges,
  type Answer,
  type Comparison,
  type Change,
} from './model';
import './evidence.css';

function ObjectThumbnail({ c, change }: { c: Comparison; change: Change }) {
  const box = change.after_box ?? change.before_box;
  if (!box || !c.width || !c.height) {
    return <span className="object-thumbnail" aria-hidden="true"><ScanLine size={20} /></span>;
  }
  const [left, top, right, bottom] = box;
  // Clip a square from the aligned capture, allowing a little context around the object.
  const side = Math.max(1, Math.max(right - left, bottom - top) * 1.55);
  const cropX = (left + right - side) / 2;
  const cropY = (top + bottom - side) / 2;
  return (
    <span className="object-thumbnail" aria-hidden="true">
      <img
        alt=""
        loading="lazy"
        src={change.after_box ? c.assets.after : c.assets.before}
        style={{
          width: `${(100 * c.width) / side}%`,
          height: `${(100 * c.height) / side}%`,
          left: `${(-100 * cropX) / side}%`,
          top: `${(-100 * cropY) / side}%`,
        }}
      />
    </span>
  );
}

export function Evidence({
  c,
  selected,
  select,
}: {
  c: Comparison;
  selected: string | null;
  select: (id: string | null) => void;
}) {
  const [filter, setFilter] = useState('all');
  const changes = visibleChanges(c);
  const kinds = [...new Set(changes.map((ch) => ch.kind))];
  const shown = changes.filter((ch) => filter === 'all' || ch.kind === filter);
  return (
    <section className="panel evidence" aria-labelledby="evidence-title">
      <div className="panel-head findings-head">
        <div className="heading">
          <h2 id="evidence-title">Change evidence</h2>
          <span className="findings-count" aria-label={`${changes.length} findings`}>{changes.length}</span>
        </div>
        <label className="finding-filter">
          <ListFilter size={14} aria-hidden="true" />
          <select
            id="change-filter"
            aria-label="Filter by change type"
            value={filter}
            onChange={(e) => {
              setFilter(e.target.value);
              select(null);
            }}
          >
            <option value="all">All types</option>
            {kinds.map((k) => (
              <option key={k} value={k}>{title(k)}</option>
            ))}
          </select>
        </label>
      </div>
      <div className="evidence-list">
        {shown.map((ch) => {
          const open = ch.id === selected;
          return (
            <article
              className={`evidence-row ${open ? 'open' : ''}`}
              key={ch.id}
            >
              <button
                aria-expanded={open}
                className="evidence-button"
                onClick={() => select(open ? null : ch.id)}
              >
                <ObjectThumbnail c={c} change={ch} />
                <span className="finding-content">
                  <span className="finding-tags">
                    <span className="evidence-id">{ch.id}</span>
                    <span className={`kind-tag kind-${ch.kind}`}>{title(ch.kind)}</span>
                  </span>
                  <strong className="finding-label">{title(ch.label)}</strong>
                  <span className="finding-meta">
                    <span>{title(ch.relevance)}</span>
                    <span>{percent(ch.confidence)} confidence</span>
                  </span>
                </span>
                {open ? (
                  <ChevronDown className="finding-chevron" size={16} />
                ) : (
                  <ChevronRight className="finding-chevron" size={16} />
                )}
              </button>
              {open && (
                <div className="evidence-reason">
                  <p>{ch.reason}</p>
                  {ch.rule_reason && (
                    <p>
                      <b>Relevance</b> · {ch.rule_reason}
                    </p>
                  )}
                </div>
              )}
            </article>
          );
        })}
        {!shown.length && (
          <p className="empty-small">
            {c.analysis_status === 'insufficient_quality'
              ? 'Image quality limits this comparison. Object changes are undetermined.'
              : c.alignment.reliable
                ? 'No object changes were recorded for this comparison.'
                : 'Review the alignment warning before interpreting this pair.'}
          </p>
        )}
      </div>
    </section>
  );
}

export function Questions({ c }: { c: Comparison }) {
  const [q, setQ] = useState('');
  const [result, setResult] = useState<Answer | null>(null);
  const [asked, setAsked] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  async function ask(question: string) {
    if (!question || busy) return;
    setBusy(true);
    setError('');
    setResult(null);
    setAsked(question);
    try {
      const ans =
        c.id === 'demo'
          ? demoAnswer(c, question)
          : await json<Answer>(
              `/api/comparisons/${encodeURIComponent(c.id)}/questions`,
              {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question }),
              }
            );
      setResult(ans);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Question failed.');
    } finally {
      setBusy(false);
    }
  }
  return (
    <section className="panel questions" aria-labelledby="questions-title">
      <div className="heading">
        <span className="question-icon"><MessageSquare size={16} aria-hidden="true" /></span>
        <h2 id="questions-title">Ask about this comparison</h2>
      </div>
      <form
        className="ask-form"
        onSubmit={(e: FormEvent<HTMLFormElement>) => {
          e.preventDefault();
          void ask(q.trim());
        }}
      >
        <input
          aria-label="Question about this comparison"
          value={q}
          maxLength={1000}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Which objects changed?"
          required
        />
        <button
          className="send-btn"
          aria-label="Ask question"
          disabled={busy || !q.trim()}
        >
          {busy ? (
            <LoaderCircle className="spin" size={17} />
          ) : (
            <ArrowUp size={18} />
          )}
        </button>
      </form>
      <div className="question-prompts" aria-label="Suggested questions">
        {['What moved?', 'What was added?'].map((prompt) => (
          <button
            type="button"
            disabled={busy}
            key={prompt}
            onClick={() => {
              setQ(prompt);
              void ask(prompt);
            }}
          >
            {prompt}
          </button>
        ))}
      </div>
      {error && (
        <p className="form-error" role="alert">
          {error}
        </p>
      )}
      {result && (
        <div className="answer" aria-live="polite">
          <strong>{asked}</strong>
          <p>{result.answer}</p>
          {result.evidence_ids.length > 0 && (
            <p className="evidence-ref">
              Evidence · {result.evidence_ids.join(' · ')}
            </p>
          )}
        </div>
      )}
    </section>
  );
}
