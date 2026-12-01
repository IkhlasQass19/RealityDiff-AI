import { useState } from 'react';
import { Download, LoaderCircle } from 'lucide-react';
import { date, percent, title, visibleChanges, type Comparison } from './model';

async function dataImage(url: string): Promise<string> {
  const response = await fetch(url);
  if (!response.ok) throw new Error('Unable to read example capture.');
  const blob = await response.blob();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () =>
      reject(new Error('Unable to embed example capture.'));
    reader.readAsDataURL(blob);
  });
}

async function downloadExample(c: Comparison) {
  const doc = document.implementation.createHTMLDocument(
    'RealityDiff AI · Visual comparison report'
  );
  const add = (
    tag: string,
    content: string,
    parent: HTMLElement = doc.body
  ) => {
    const el = doc.createElement(tag);
    el.textContent = content;
    parent.append(el);
    return el;
  };
  const meta = doc.createElement('meta');
  meta.setAttribute('charset', 'utf-8');
  doc.head.prepend(meta);
  add(
    'style',
    'body{max-width:960px;margin:4em auto;padding:0 2em;font:16px/1.6 system-ui;color:#182421}section{display:flex;gap:1em}figure{margin:0;flex:1;min-width:0}img{width:100%}article{border-top:1px solid #aaa}h1,h2{line-height:1.1}',
    doc.head
  );
  add('h1', c.environment);
  add(
    'p',
    `RealityDiff AI · Bundled example · ${date(c.created_at)} · ${c.profile} profile`
  );
  add('p', c.summary);
  const section = add('section', '');
  const sides = ['before', 'after'] as const;
  const images = await Promise.all(
    sides.map((side) => dataImage(c.assets[side]))
  );
  sides.forEach((side, i) => {
    const figure = add('figure', '', section);
    const img = doc.createElement('img');
    img.alt = side;
    img.src = images[i];
    figure.append(img);
    add('figcaption', title(side), figure);
  });
  add('h2', 'Evidence');
  for (const ch of visibleChanges(c)) {
    const article = add('article', '');
    add('h3', `${ch.id} · ${title(ch.label)} · ${title(ch.kind)}`, article);
    add(
      'p',
      `${title(ch.relevance)} · ${percent(ch.confidence)} confidence. ${ch.reason}`,
      article
    );
  }
  if (c.warnings.length) {
    add('h2', 'Review notes');
    c.warnings.forEach((w) => add('p', w));
  }
  const blob = new Blob(['<!doctype html>\n', doc.documentElement.outerHTML], {
    type: 'text/html',
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'realitydiff-example.html';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
export function Report({ c }: { c: Comparison }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  if (c.id !== 'demo')
    return (
      <a
        className="secondary-btn"
        href={`/api/comparisons/${encodeURIComponent(c.id)}/report`}
        download
      >
        <Download size={15} />
        Export report
      </a>
    );
  return (
    <div>
      <button
        className="secondary-btn"
        disabled={busy}
        onClick={async () => {
          setBusy(true);
          setError('');
          try {
            await downloadExample(c);
          } catch (e) {
            setError(e instanceof Error ? e.message : 'Export failed.');
          } finally {
            setBusy(false);
          }
        }}
      >
        {busy ? (
          <LoaderCircle className="spin" size={15} />
        ) : (
          <Download size={15} />
        )}
        Export report
      </button>
      {error && <small role="alert">{error}</small>}
    </div>
  );
}
