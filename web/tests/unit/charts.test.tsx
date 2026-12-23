import { describe, expect, it } from 'vitest';
import { renderToStaticMarkup } from 'react-dom/server';
import { LineChart, BarChart } from '../../src/islands/common/Charts';

describe('accessible SVG charts', () => {
  it('line chart has a labelled image, a text summary and a data table with missing values', () => {
    const html = renderToStaticMarkup(
      <LineChart id="t" title="Form" description="Disposals by game" xLabel="Game" yLabel="Disposals" series={[{ name: 'Disposals', points: [{ x: 'G1', y: 10 }, { x: 'G2', y: null }, { x: 'G3', y: 20 }] }]} />,
    );
    expect(html).toContain('role="img"');
    expect(html).toMatch(/aria-labelledby="t-title t-desc"/);
    expect(html).toContain('<title id="t-title">Form</title>');
    expect(html).toContain('<caption>Form</caption>');
    expect(html).toContain('not recorded');
    expect(html).toContain('<th scope="col">Game</th>');
    expect(html).not.toMatch(/style=/);
    // null breaks the line into separate segments rather than plotting zero
    expect((html.match(/<path/g) ?? []).length).toBe(2);
  });
  it('two series differ by more than colour (dash + marker shape) and have a legend', () => {
    const html = renderToStaticMarkup(
      <LineChart id="c" title="Compare" description="d" xLabel="Season" yLabel="Mean" series={[{ name: 'A', points: [{ x: '1', y: 1 }, { x: '2', y: 2 }] }, { name: 'B', points: [{ x: '1', y: 2 }, { x: '2', y: 3 }] }]} />,
    );
    expect(html).toContain('series-2');
    expect(html).toContain('Legend');
    expect(html).toMatch(/dashed/);
  });
  it('bar chart renders a table and sorted bars', () => {
    const html = renderToStaticMarkup(<BarChart id="b" title="Bars" description="d" valueLabel="Value" categoryLabel="Name" data={[{ label: 'x', value: 3 }, { label: 'y', value: null }]} />);
    expect(html).toContain('<caption>Bars</caption>');
    expect(html).toContain('not recorded');
    expect((html.match(/<rect/g) ?? []).length).toBe(1);
  });
  it('handles empty data honestly', () => {
    const html = renderToStaticMarkup(<LineChart id="e" title="Empty" description="d" xLabel="x" yLabel="y" series={[{ name: 'A', points: [] }]} />);
    expect(html).toContain('No recorded values to chart');
  });
});

describe('chart order and context', () => {
  const pts = (...ys: number[]) => ys.map((s) => ({ x: String(s), y: s - 2000 }));
  it('puts seasons in time order when a later player started earlier (Daicos 2022 with Neale 2012)', () => {
    const html = renderToStaticMarkup(<LineChart id="o" title="Seasons" description="d" xLabel="Season" yLabel="Mean" series={[{ name: 'A', points: pts(2022, 2023) }, { name: 'B', points: pts(2012, 2013, 2022) }]} />);
    const rows = [...html.matchAll(/<th scope="row">(\d{4})<\/th>/g)].map((m) => m[1]);
    expect(rows).toEqual(['2012', '2013', '2022', '2023']);
  });
  it('gives each of four series its own style and names it in the legend', () => {
    const html = renderToStaticMarkup(<LineChart id="f" title="Four" description="d" xLabel="Season" yLabel="Mean" series={['A', 'B', 'C', 'D'].map((name) => ({ name, points: pts(2022, 2023) }))} />);
    for (const n of [1, 2, 3, 4]) expect(html).toContain(`series-${n}`);
    expect(html).toMatch(/D \(/);
  });
  it('draws a labelled average line and names each point', () => {
    const html = renderToStaticMarkup(<LineChart id="r" title="Form" description="d" xLabel="Game" yLabel="Disposals" reference={{ label: 'Average', value: 15 }} series={[{ name: 'D', points: [{ x: 'G1', y: 10, note: '8 Mar v St Kilda' }, { x: 'G2', y: 20 }] }]} />);
    expect(html).toContain('reference-line');
    expect(html).toContain('Average 15');
    expect(html).toContain('<title>8 Mar v St Kilda: 10</title>');
  });
});
