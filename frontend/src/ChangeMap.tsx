import { visibleChanges, type Comparison, type Box } from './model';

function center([left, top, right, bottom]: Box) {
  return { x: (left + right) / 2, y: (top + bottom) / 2 };
}

/** A spatial index of the findings in the registered image coordinate system. */
export function ChangeMap({ c, selected }: { c: Comparison; selected: string | null }) {
  const changes = visibleChanges(c);
  if (!c.alignment.reliable || !changes.length) return null;

  return (
    <figure className="change-map">
      <figcaption>Change map</figcaption>
      <svg
        viewBox={`0 0 ${c.width} ${c.height}`}
        role="img"
        aria-label="Positions of recorded findings in the aligned captures"
      >
        {changes.map((change) => {
          const box = change.after_box ?? change.before_box;
          if (!box) return null;
          const point = center(box);
          const previous = change.before_box && center(change.before_box);
          const unit = Math.min(c.width, c.height) / 250;
          const nearRight = point.x > c.width * 0.75;
          return (
            <g key={change.id} className={`map-finding kind-${change.kind}`}
               opacity={selected && selected !== change.id ? 0.5 : 1}>
              {previous && change.kind === 'relocated' && (
                <>
                  <line x1={previous.x} y1={previous.y} x2={point.x} y2={point.y}
                    strokeDasharray="4 3" />
                  <circle cx={previous.x} cy={previous.y} r={4 * unit} fill="none" />
                </>
              )}
              <rect x={box[0]} y={box[1]} width={box[2] - box[0]}
                height={box[3] - box[1]} rx={2 * unit} fill="currentColor" fillOpacity=".14" />
              <circle cx={point.x} cy={point.y} r={3 * unit} fill="currentColor" />
              <text x={nearRight ? box[2] : box[0]} y={box[1] < 16 * unit ? box[3] + 13 * unit : box[1] - 5 * unit}
                textAnchor={nearRight ? 'end' : 'start'} fontSize={12 * unit}>
                {change.id}
              </text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}
