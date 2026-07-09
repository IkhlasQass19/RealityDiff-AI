import { useState } from 'react';
import {
  Blend,
  Check,
  ChevronsLeftRight,
  Frame,
  Layers3,
  Scan,
  TriangleAlert,
} from 'lucide-react';
import {
  percent,
  title,
  visibleChanges,
  type Box,
  type Change,
  type Comparison,
} from './model';

function Bounds({
  box,
  change,
  c,
  selected,
}: {
  box: Box;
  change: Pick<Change, 'id' | 'kind'>;
  c: Comparison;
  selected: boolean;
}) {
  const [x1, y1, x2, y2] = box;
  return (
    <span
      className={`bounds kind-${change.kind} ${selected ? 'selected' : ''}`}
      style={{
        left: `${(100 * x1) / c.width}%`,
        top: `${(100 * y1) / c.height}%`,
        width: `${(100 * (x2 - x1)) / c.width}%`,
        height: `${(100 * (y2 - y1)) / c.height}%`,
      }}
    >
      <b>{change.id}</b>
    </span>
  );
}

export function Viewer({
  c,
  selected,
}: {
  c: Comparison;
  selected: string | null;
}) {
  const [split, setSplit] = useState(50);
  const [boxes, setBoxes] = useState(true);
  const [masks, setMasks] = useState(false);
  const [pixels, setPixels] = useState(false);
  const changes = visibleChanges(c);
  function scene(side: 'before' | 'after') {
    const linked = new Set(
      changes.map((ch) => ch[side === 'before' ? 'before_id' : 'after_id'])
    );
    return (
      <>
        <img
          className="scene-img"
          src={c.assets[side]}
          alt={`${title(side)} view of ${c.environment}`}
          draggable={false}
        />
        {masks && c.assets[`${side}_overlay`] && (
          <img
            className="scene-img"
            src={c.assets[`${side}_overlay`]}
            alt=""
            draggable={false}
          />
        )}
        {pixels && c.assets.change_mask && (
          <img
            className="scene-img pixel-mask"
            src={c.assets.change_mask}
            alt=""
            draggable={false}
          />
        )}
        {boxes &&
          c.detections?.[side]
            ?.filter((obj) => !linked.has(obj.id))
            .map((obj) => (
              <Bounds
                key={obj.id}
                box={obj.box}
                c={c}
                selected={false}
                change={{ id: obj.id, kind: 'unchanged' }}
              />
            ))}
        {boxes &&
          changes.map((ch) => {
            const box = ch[`${side}_box`];
            return (
              box && (
                <Bounds
                  key={ch.id}
                  box={box}
                  c={c}
                  change={ch}
                  selected={selected === ch.id}
                />
              )
            );
          })}
      </>
    );
  }
  return (
    <section className="panel viewer" aria-labelledby="viewer-heading">
      <div className="panel-head">
        <div className="heading">
          <Scan size={19} />
          <h2 id="viewer-heading">Capture viewer</h2>
        </div>
        <span
          className={`status-pill ${c.alignment.reliable ? 'pass' : 'warn'}`}
        >
          {c.alignment.reliable ? (
            <Check size={13} />
          ) : (
            <TriangleAlert size={13} />
          )}
          {c.alignment.reliable ? 'Aligned' : 'Alignment uncertain'}
        </span>
      </div>
      {c.alignment.reliable ? (
        <div className="viewport">
          <div
            className="image-field"
            style={{
              aspectRatio: `${c.width} / ${c.height}`,
              width: `min(100%, calc(var(--view-height) * ${c.width / c.height}))`,
            }}
          >
            <div className="image-layer">{scene('after')}</div>
            <div
              className="image-layer"
              style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
            >
              {scene('before')}
            </div>
            <div className="divider" style={{ left: `${split}%` }}>
              <span>
                <ChevronsLeftRight size={17} />
              </span>
            </div>
            <input
              className="split-range"
              type="range"
              min="0"
              max="100"
              value={split}
              aria-label="Before and after divider"
              aria-valuetext={`${split}% before`}
              onChange={(e) => setSplit(Number(e.target.value))}
            />
          </div>
          <div className="capture-tag tag-before">Before</div>
          <div className="capture-tag tag-after">After</div>
        </div>
      ) : (
        <div className="unregistered">
          {(['before', 'after'] as const).map((side) => (
            <figure key={side}>
              <img src={c.assets[side]} alt={`${side} capture`} />
              <figcaption>{title(side)}</figcaption>
            </figure>
          ))}
        </div>
      )}
      {c.alignment.reliable && (
        <div className="viewer-toolbar">
          <div className="tool-switches">
            <span className="layer-label">Overlays</span>
            <button
              type="button"
              aria-pressed={boxes}
              onClick={() => setBoxes(!boxes)}
            >
              <Frame />
              Boxes
            </button>
            <button
              type="button"
              aria-pressed={masks}
              onClick={() => setMasks(!masks)}
            >
              <Layers3 />
              Masks
            </button>
            <button
              type="button"
              aria-pressed={pixels}
              onClick={() => setPixels(!pixels)}
            >
              <Blend />
              Pixel difference
            </button>
          </div>
          <span className="dimensions">
            {c.width} × {c.height} px
          </span>
        </div>
      )}
      {c.pixels && (
        <details className="diagnostics">
          <summary>Pixel and alignment diagnostics</summary>
          <dl>
            <div>
              <dt>Raw pixels changed</dt>
              <dd>{percent(c.pixels.raw_fraction)}</dd>
            </div>
            <div>
              <dt>After alignment and exposure correction</dt>
              <dd>
                {c.pixels.corrected_fraction === null
                  ? 'Undetermined'
                  : percent(c.pixels.corrected_fraction)}
              </dd>
            </div>
            {c.alignment.method && (
              <div>
                <dt>Registration</dt>
                <dd>{c.alignment.method}</dd>
              </div>
            )}
            {c.alignment.reliable &&
              typeof c.alignment.overlap === 'number' && (
                <div>
                  <dt>Shared field of view</dt>
                  <dd>{percent(c.alignment.overlap)}</dd>
                </div>
              )}
          </dl>
        </details>
      )}
      {!c.alignment.reliable && (
        <p className="viewer-note">
          Captures shown side by side. Geometry could not be verified for a
          common view.
        </p>
      )}
    </section>
  );
}
