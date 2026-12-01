import { useEffect, useState } from 'react';
import {
  Aperture,
  ArrowDownUp,
  BellRing,
  CalendarClock,
  CircleDot,
  Focus,
  FileText,
  FlaskConical,
  History as HistoryIcon,
  Layers3,
  MapPin,
  Plus,
  ScanLine,
  TriangleAlert,
} from 'lucide-react';
import { Viewer } from './Viewer';
import { ChangeMap } from './ChangeMap';
import { Evidence, Questions } from './Evidence';
import { History } from './History';
import { Upload } from './Upload';
import { Report } from './Report';
import { date, json, title, visibleChanges, type Comparison } from './model';

function Workspace({ c }: { c: Comparison }) {
  const [selected, setSelected] = useState<string | null>(null);
  const changes = visibleChanges(c);
  const alertCount =
    c.alerts?.length ??
    changes.filter((ch) => ch.relevance === 'operational').length;
  const abstained =
    !c.alignment.reliable || c.analysis_status === 'insufficient_quality';
  const disputed = changes.filter((ch) => ch.kind === 'ambiguous').length;
  return (
    <>
      <div className="inspection-overview">
        <div className="inspection-heading">
          <div>
            <div className="eyebrow">
              <Focus size={14} aria-hidden="true" />
              Comparison workspace
            </div>
            <h1>{c.environment}</h1>
            <div className="intro-meta">
              <span>
                <CalendarClock size={14} />
                {date(c.created_at)}
              </span>
              <i />
              <span>
                {c.id === 'demo' ? (
                  <FlaskConical size={14} />
                ) : (
                  <MapPin size={14} />
                )}{' '}
                {c.id === 'demo'
                  ? 'Bundled example'
                  : title(c.domain || 'general') + ' rule set'}
              </span>
            </div>
            <Report c={c} />
          </div>
          <ChangeMap c={c} selected={selected} />
        </div>
        <div className="stats">
          <div>
            <span className="stat-icon">
              <ArrowDownUp />
            </span>
            <div>
              <small>Object changes</small>
              <strong>{abstained ? '—' : changes.length}</strong>
            </div>
          </div>
          <div>
            <span className="stat-icon">
              <BellRing />
            </span>
            <div>
              <small>Operational alerts</small>
              <strong>{abstained ? '—' : alertCount}</strong>
            </div>
          </div>
          <div>
            <span className="stat-icon">
              <CircleDot />
            </span>
            <div>
              <small>Ambiguous events</small>
              <strong>{abstained ? '—' : disputed}</strong>
            </div>
          </div>
          <div>
            <span className="stat-icon">
              <Layers3 />
            </span>
            <div>
              <small>Model profile</small>
              <strong className="text-stat">{title(c.profile)}</strong>
            </div>
          </div>
        </div>
      </div>
      <div className="workspace-grid">
        <div className="main-column">
          <Viewer c={c} selected={selected} />
          <section className="panel summary">
            <div className="heading">
              <FileText size={18} />
              <h2>Comparison summary</h2>
            </div>
            <p>{c.summary}</p>
          </section>
          {c.warnings.length > 0 && (
            <section className="warnings" aria-label="Review notes">
              <div className="heading">
                <TriangleAlert size={17} />
                <h3>Review notes</h3>
              </div>
              <ul>
                {c.warnings.map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            </section>
          )}
        </div>
        <div className="side-column">
          <Evidence c={c} selected={selected} select={setSelected} />
          <Questions c={c} />
        </div>
      </div>
    </>
  );
}
export default function App() {
  const [page, setPage] = useState<'workspace' | 'history'>('workspace');
  const [current, setCurrent] = useState<Comparison | null>(null);
  const [demo, setDemo] = useState<Comparison | null>(null);
  const [upload, setUpload] = useState(false);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState('');
  const [apiStatus, setApiStatus] = useState<
    'checking' | 'ready' | 'unavailable'
  >('checking');
  useEffect(() => {
    const controller = new AbortController();
    const options = { signal: controller.signal };
    json<Comparison>('/demo/comparison.json', options)
      .then((d) => {
        setDemo(d);
        setCurrent((c) => c ?? d);
      })
      .catch(() => {
        if (!controller.signal.aborted)
          setLoadError(
            'The bundled example could not be loaded. Start a comparison to inspect your own captures.'
          );
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    json('/api/health', options)
      .then(() => setApiStatus('ready'))
      .catch(() => {
        if (!controller.signal.aborted) setApiStatus('unavailable');
      });
    return () => controller.abort();
  }, []);
  function open(c: Comparison) {
    setCurrent(c);
    setPage('workspace');
    setUpload(false);
    window.scrollTo({ top: 0 });
  }
  function navigate(to: 'workspace' | 'history') {
    setPage(to);
    window.scrollTo({ top: 0 });
  }
  return (
    <>
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header>
        <div className="header-inner">
          <button
            className="brand"
            onClick={() => navigate('workspace')}
            aria-label="RealityDiff AI workspace"
          >
            <span className="brand-mark">
              <Aperture size={25} strokeWidth={2} aria-hidden="true" />
            </span>
            <strong>
              RealityDiff<span> AI</span>
            </strong>
          </button>
          <nav aria-label="Main navigation">
            <button
              aria-current={page === 'workspace' ? 'page' : undefined}
              onClick={() => navigate('workspace')}
            >
              <ScanLine size={16} />
              Workspace
            </button>
            <button
              aria-current={page === 'history' ? 'page' : undefined}
              onClick={() => navigate('history')}
            >
              <HistoryIcon size={16} />
              History
            </button>
          </nav>
          <span className={`connection ${apiStatus}`}>
            <i />
            {apiStatus === 'ready'
              ? 'API connected'
              : apiStatus === 'checking'
                ? 'Connecting'
                : 'API unavailable'}
          </span>
          <button className="new-btn" onClick={() => setUpload(true)}>
            <Plus size={16} />
            <span>New comparison</span>
          </button>
        </div>
      </header>
      <main id="main">
        {page === 'history' ? (
          <History open={open} demo={demo} />
        ) : current ? (
          <Workspace key={current.id} c={current} />
        ) : (
          <div className="initial">
            <h1>Comparison workspace</h1>
            <p role="status">
              {loading ? 'Loading example captures…' : loadError}
            </p>
          </div>
        )}
      </main>
      <footer>
        <div>
          <Aperture size={14} />
          <span>RealityDiff AI</span>
        </div>
      </footer>
      {upload && (
        <Upload
          initialEnvironment={
            current && current.id !== 'demo' ? current.environment : ''
          }
          onClose={() => setUpload(false)}
          onSaved={(c) => {
            open(c);
            setApiStatus('ready');
          }}
        />
      )}
    </>
  );
}
