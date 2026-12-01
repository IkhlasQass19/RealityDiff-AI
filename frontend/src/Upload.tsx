import { useEffect, useRef, useState, type FormEvent } from 'react';
import {
  Archive,
  ArrowUpRight,
  ImagePlus,
  LoaderCircle,
  ScanLine,
  X,
} from 'lucide-react';
import { date, json, type Comparison } from './model';

function FileInput({ side }: { side: 'before' | 'after' }) {
  const [file, setFile] = useState<File>();
  const [preview, setPreview] = useState('');
  useEffect(() => {
    if (!file) {
      setPreview('');
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  return (
    <label className="file-input">
      <strong>{side === 'before' ? 'Before' : 'After'} capture</strong>
      <span className="file-tile">
        {preview ? (
          <img src={preview} alt={`${side} preview`} />
        ) : (
          <ImagePlus size={27} />
        )}
        <span>{file?.name || 'Choose an image'}</span>
        <input
          type="file"
          accept="image/jpeg,image/png,image/webp"
          name={side}
          required
          onChange={(e) => {
            const selected = e.target.files?.[0];
            e.target.setCustomValidity(
              selected && selected.size > 10 * 1024 * 1024
                ? 'Maximum file size is 10 MiB.'
                : ''
            );
            e.target.reportValidity();
            setFile(selected);
          }}
        />
      </span>
    </label>
  );
}
interface Capture {
  id: string;
  asset: string;
  created_at: string;
  width: number;
  height: number;
}
function SavedCapture({
  side,
  captures,
}: {
  side: 'before' | 'after';
  captures: Capture[];
}) {
  const [picked, setPicked] = useState('');
  const fallback =
    side === 'before' && captures.length > 1 ? captures[1] : captures[0];
  const selected = captures.find((c) => c.id === picked) ?? fallback;
  return (
    <label className="archive-choice">
      {side === 'before' ? 'Before' : 'After'} capture
      <select
        name={side + '_id'}
        value={selected?.id ?? ''}
        onChange={(e) => setPicked(e.target.value)}
        required
      >
        {!selected && <option value="">No captures</option>}
        {captures.map((c) => (
          <option value={c.id} key={c.id}>
            {date(c.created_at)} · {c.id.slice(0, 6)}
          </option>
        ))}
      </select>
      {selected && (
        <img src={selected.asset} alt={side + ' archived capture'} />
      )}
    </label>
  );
}
function SavedPair({ environment }: { environment: string }) {
  const [captures, setCaptures] = useState<Capture[]>([]);
  const [status, setStatus] = useState('');
  const [offset, setOffset] = useState(0);
  const [more, setMore] = useState(false);
  useEffect(() => {
    const ctrl = new AbortController();
    if (!environment.trim()) {
      setStatus('Enter the environment name to find its captures.');
      return;
    }
    setStatus('Finding captures…');
    const timer = window.setTimeout(() => {
      json<{ items: Capture[] }>(
        `/api/environments/${encodeURIComponent(environment.trim())}/captures?limit=50&offset=${offset}`,
        { signal: ctrl.signal }
      )
        .then(({ items }) => {
          if (ctrl.signal.aborted) return;
          setCaptures((old) =>
            offset
              ? [
                  ...old,
                  ...items.filter((c) => !old.some((prev) => prev.id === c.id)),
                ]
              : items
          );
          setMore(items.length === 50);
          setStatus(
            items.length || offset
              ? ''
              : 'No captures recorded for this environment.'
          );
        })
        .catch((e) => {
          if (!ctrl.signal.aborted)
            setStatus(
              e instanceof Error ? e.message : 'Capture lookup failed.'
            );
        });
    }, 250);
    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [environment, offset]);
  return (
    <div>
      {status && (
        <p className="hint" aria-live="polite">
          {status}
        </p>
      )}
      <div className="form-row files">
        <SavedCapture side="before" captures={captures} />
        <SavedCapture side="after" captures={captures} />
      </div>
      {more && (
        <button
          type="button"
          className="text-btn"
          onClick={() => {
            setMore(false);
            setOffset((o) => o + 50);
          }}
        >
          Load older captures
        </button>
      )}
    </div>
  );
}
export function Upload({
  onClose,
  onSaved,
  initialEnvironment = '',
}: {
  onClose: () => void;
  onSaved: (c: Comparison) => void;
  initialEnvironment?: string;
}) {
  const [saved, setSaved] = useState(false);
  const [environment, setEnvironment] = useState(initialEnvironment);
  const modal = useRef<HTMLDialogElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  useEffect(() => {
    const d = modal.current;
    d?.showModal();
    return () => {
      d?.close();
    };
  }, []);
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    data.set('environment', String(data.get('environment') || '').trim());
    if (!data.get('environment')) {
      setError('Enter an environment name.');
      return;
    }
    setBusy(true);
    setError('');
    try {
      const endpoint = saved
        ? '/api/comparisons/from-captures'
        : '/api/comparisons';
      const request = saved
        ? {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(Object.fromEntries(data)),
          }
        : { method: 'POST', body: data };
      onSaved(await json<Comparison>(endpoint, request));
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Upload failed.');
      setBusy(false);
    }
  }
  return (
    <dialog
      ref={modal}
      className="modal capture-dialog"
      aria-labelledby="upload-heading"
      onCancel={(e) => {
        e.preventDefault();
        if (!busy) onClose();
      }}
    >
      <div className="modal-heading">
        <div className="capture-title">
          <span className="capture-mark" aria-hidden="true"><ScanLine size={22} /></span>
          <h2 id="upload-heading">New comparison</h2>
        </div>
        <button
          className="icon-btn"
          aria-label="Close"
          disabled={busy}
          onClick={onClose}
        >
          <X size={20} />
        </button>
      </div>
      <form onSubmit={submit}>
        <fieldset disabled={busy}>
          <div className="tool-switches upload-mode" role="group" aria-label="Capture source">
            <button
              type="button"
              aria-pressed={!saved}
              onClick={() => {
                setSaved(false);
                setError('');
              }}
            >
              <ImagePlus />
              Upload files
            </button>
            <button
              type="button"
              aria-pressed={saved}
              onClick={() => {
                setSaved(true);
                setError('');
              }}
            >
              <Archive />
              Saved captures
            </button>
          </div>
          <div className="form-row">
            <label>
              Environment
              <input
                autoFocus
                name="environment"
                required
                maxLength={96}
                value={environment}
                onChange={(e) => setEnvironment(e.target.value)}
                placeholder="e.g. Loading bay 3"
              />
            </label>
            <label>
              Rule set
              <select name="domain" defaultValue="general">
                <option value="general">General</option>
                <option value="operations">Operations</option>
              </select>
            </label>
          </div>
          {saved ? (
            <SavedPair
              key={environment.trim()}
              environment={environment.trim()}
            />
          ) : (
            <div className="form-row files">
              <FileInput side="before" />
              <FileInput side="after" />
            </div>
          )}
        </fieldset>
        {!saved && (
          <p className="hint">
            Single-frame JPEG, PNG or WebP. Up to 10 MiB and 12 megapixels per
            image, with sides from 32 to 8192 pixels.
          </p>
        )}
        {error && (
          <p className="form-error" role="alert">
            {error}
          </p>
        )}
        <div className="modal-bottom">
          <button
            type="button"
            className="secondary-btn"
            onClick={onClose}
            disabled={busy}
          >
            Cancel
          </button>
          <button type="submit" className="primary-btn" disabled={busy}>
            {busy ? (
              <>
                <LoaderCircle className="spin" size={16} />
                Analyzing captures…
              </>
            ) : (
              <>
                Run comparison
                <ArrowUpRight size={16} />
              </>
            )}
          </button>
        </div>
      </form>
    </dialog>
  );
}
