// W02: player search, disambiguation, lazy index, keyboard selection, pagination.
import { test, expect, expectClean } from './helpers';

test.describe('player directory', () => {
  test('index is only fetched on interaction', async ({ page }) => {
    const requests: string[] = [];
    page.on('request', (r) => requests.push(r.url()));
    await page.goto('players/');
    await page.waitForLoadState('networkidle');
    expect(requests.some((u) => u.includes('/players/index.json'))).toBe(false);
    await page.getByLabel('Search all players').focus();
    await page.waitForResponse((r) => r.url().includes('/players/index.json'));
  });

  test('diacritic-insensitive search with live result count and keyboard selection', async ({ page, problems }) => {
    await page.goto('players/');
    const box = page.getByLabel('Search all players');
    await box.fill('zoe arger');
    await expect(page.getByRole('status').filter({ hasText: /1 player found/ })).toBeVisible();
    await expect(page).toHaveURL(/q=zoe/);
    await box.press('ArrowDown');
    await expect(page.getByRole('option', { name: /Demo Zoë Ärger/ })).toHaveAttribute('aria-selected', 'true');
    await box.press('Enter');
    await expect(page).toHaveURL(/player\/\?id=k.bGVnYWN5OmRlbW9fem9lX2FyZ2Vy/);
    await expect(page.locator('h1')).toContainText('Demo Zoë Ärger');
    expectClean(problems);
  });

  test('same-name players are disambiguated by clubs and era', async ({ page }) => {
    await page.goto('players/?q=same+name');
    const opts = page.getByRole('listbox').getByRole('option', { name: /Demo Same Name/ });
    await expect(opts).toHaveCount(2);
    await expect(opts.nth(0)).toContainText(/Demo Club A, Demo Club C, 2025–2026|Demo Club Old \(historical\), 1994/);
    const texts = await opts.allTextContents();
    expect(new Set(texts).size).toBe(2);
  });

  test('filters and pagination 25/50/100 with page reset on filter change', async ({ page }) => {
    await page.goto('players/?q=demo');
    await expect(page.getByRole('status').filter({ hasText: /66 players found/ })).toBeVisible();
    await expect(page.getByRole('listbox').getByRole('option')).toHaveCount(25);
    await page.getByRole('button', { name: 'Next' }).click();
    await expect(page).toHaveURL(/page=2/);
    await page.getByLabel('Rows per page').selectOption('50');
    await expect(page).not.toHaveURL(/page=2/);
    await expect(page.getByRole('listbox').getByRole('option')).toHaveCount(50);
    await page.getByLabel('Status').selectOption('retired');
    await expect(page.getByRole('status').filter({ hasText: /2 players found/ })).toBeVisible();
  });

  test('unknown player id shows a helpful not-found state', async ({ page }) => {
    await page.goto('player/?id=k.bGVnYWN5Om5vYm9keV9oZXJl');
    await expect(page.getByRole('heading', { name: /player not found/i })).toBeVisible();
    await expect(page.getByRole('link', { name: /search all players/i })).toBeVisible();
    await page.goto('player/?id=..%2F..%2Fetc');
    await expect(page.getByText(/not a valid player ID/i)).toBeVisible();
  });

  test('player detail: null coverage is not zero; one season log fetched at a time', async ({ page }) => {
    const logs: string[] = [];
    page.on('request', (r) => { if (r.url().includes('/player-games/')) logs.push(r.url()); });
    await page.goto('player/?id=k.bGVnYWN5OmRlbW9fcGxheWVyX3NwYXJzZQ');
    await expect(page.locator('h1')).toContainText('Demo Player Sparse');
    await expect(page.getByRole('table', { name: /career/i })).toContainText('not recorded');
    await page.goto('player/?id=k.bGVnYWN5OmRlbW9fcGxheWVyX2Ex');
    await expect(page.getByRole('table', { name: /game log/i })).toBeVisible();
    const a1 = 'k.bGVnYWN5OmRlbW9fcGxheWVyX2Ex';
    expect(logs.filter((u) => u.includes(a1))).toHaveLength(1);
    await page.getByLabel('Season', { exact: true }).selectOption('2025');
    await expect(page.getByRole('table', { name: /2025 game log/i })).toBeVisible();
    expect(logs.filter((u) => u.includes(a1))).toHaveLength(2);
    await expect(page.getByRole('img', { name: /form/i })).toBeVisible();
    await expect(page.getByTestId('player-forecast')).toContainText(/predicted/i);
  });
});

test.describe('compare two games', () => {
  const player = 'player/?id=k.bGVnYWN5OmRlbW9fZmlsbGVyXzQ0';

  test('two games chosen by keyboard are compared, shared by URL and cleared', async ({ page, problems }) => {
    await page.goto(player);
    const boxes = page.getByRole('checkbox', { name: /Compare the game on/ });
    await expect(boxes).toHaveCount(4);
    await boxes.nth(0).focus();
    await page.keyboard.press('Space');
    await expect(page.getByTestId('game-compare')).toContainText('One game chosen');
    await boxes.nth(2).focus();
    await page.keyboard.press('Space');
    await expect(boxes.nth(1)).toBeDisabled();
    await expect(page).toHaveURL(/season=2026/);
    expect(new URL(page.url()).searchParams.get('compare')).toBe('demo:2026:r01:a-b~demo:2026:r02:a-c');
    const table = page.getByRole('table', { name: /Two 2026 games compared/ });
    await expect(table.getByRole('row', { name: /Disposals/ })).toContainText('-1');
    await expect(table.getByRole('row', { name: /Clearances/ })).toContainText('not recorded in this season');
    await expect(table.getByRole('row', { name: /Time on ground/ })).toContainText('not recorded in this season');
    await expect(table.getByRole('link', { name: /2026/ })).toHaveCount(2);
    await expect(table.getByRole('link', { name: 'Clearances' })).toHaveAttribute('href', /methodology\/#def-clearances$/);
    await expect(page.getByTestId('compare-fact')).toContainText('Disposals 15 to 14 (-1)');
    await expect(page.getByTestId('compare-limitation')).toContainText('cannot prove a midfield role');
    await expect(page.getByTestId('compare-limitation')).toContainText('SuperCoach scores are not in this release');
    await expect(page.getByTestId('compare-follow-up')).toContainText('?');

    await page.reload();
    await expect(page.getByRole('table', { name: /Two 2026 games compared/ })).toBeVisible();

    await page.getByRole('button', { name: 'Clear comparison' }).click();
    await expect(page).not.toHaveURL(/compare=/);
    await expect(page.getByRole('table', { name: /Two 2026 games compared/ })).toHaveCount(0);
    expectClean(problems);
  });

  test('a bad compare parameter is ignored', async ({ page, problems }) => {
    await page.goto(`${player}&compare=%3Cscript%3E~x`);
    await expect(page.getByTestId('game-compare')).toContainText('Tick two games');
    expectClean(problems);
  });
});
