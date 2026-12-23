// Reader cases from docs/ui-quality-cases.md. Each test name starts with its case ID.
import { test, expect, expectClean, noHorizontalOverflow } from './helpers';

const A1 = 'k.bGVnYWN5OmRlbW9fcGxheWVyX2Ex';
const B1 = 'k.bGVnYWN5OmRlbW9fcGxheWVyX2Ix';

test('Q12 historical sides preserve the match record when a fan swaps players', async ({ page }) => {
  await page.goto('');
  await page.locator('.finals-link').click();
  const sheet = page.locator('#team-sheet');
  const choices = sheet.getByLabel('Choose a team');
  await expect(choices.locator('option')).toHaveCount(6);
  for (const width of [320, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    for (const index of [1, 2, 3, 4, 5, 0]) {
      await choices.selectOption({ index });
      await expect(sheet.locator('.oval button')).toHaveCount(18);
      await expect(sheet.locator('.bench button')).toHaveCount(5);
      expect(await noHorizontalOverflow(page)).toBe(true);
    }
  }
  const slot = sheet.locator('.oval button').filter({ hasText: 'N. Daicos' });
  await slot.click();
  await expect(sheet.locator('.player-readout')).toContainText('29');
  await expect(sheet.locator('.baseline')).toContainText('653 / 21');
  const total = sheet.locator('[data-total]');
  const original = Number(await total.textContent());
  const reserve = sheet.locator('.bench button').first();
  const incoming = Number(await reserve.locator('b').textContent());
  await sheet.getByRole('button', { name: 'Swap position' }).click();
  await reserve.click();
  await expect(total).toHaveText(String(original - 29 + incoming));
  await expect(sheet.locator('.bench')).toContainText('N. Daicos');
  await expect(sheet.locator('.final-score')).toContainText('90');
  await sheet.getByRole('button', { name: 'Reset team' }).click();
  await expect(total).toHaveText(String(original));
  await expect(slot).toHaveCount(1);
});

test('Q01 a name typed on the home page offers players and the keyboard opens one', async ({ page, problems }) => {
  await page.goto('');
  const box = page.getByRole('combobox', { name: 'Find a player' });
  await box.fill('demo player a');
  const list = page.getByRole('listbox', { name: 'Suggested players' });
  await expect(list.getByRole('option').first()).toContainText('Demo Player A1');
  await box.press('ArrowDown');
  await expect(box).toHaveAttribute('aria-activedescendant', /-0$/);
  await box.press('Enter');
  await expect(page).toHaveURL(new RegExp(`player/\\?id=${A1}`));
  await expect(page.getByRole('heading', { level: 1, name: 'Demo Player A1' })).toBeVisible();
  expectClean(problems);
});

test('Q02 season leaders are ranked by average and say who qualifies', async ({ page }) => {
  await page.goto('');
  const board = page.getByTestId('boards').getByRole('table', { name: 'Disposals', exact: true });
  const values = (await board.locator('td').allTextContents()).map(Number);
  expect(values.length).toBeGreaterThan(1);
  expect(values).toEqual([...values].sort((a, b) => b - a));
  await expect(page.getByText(/Players need at least \d+ games/)).toBeVisible();
});

test('Q11 switch one season table in place and open the selected statistic', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('');
  const boards = page.getByTestId('boards');
  await expect(boards.getByRole('table')).toHaveCount(1, { timeout: 1500 });
  await boards.getByRole('radio', { name: 'Disposals' }).press('ArrowRight');
  await expect(boards.getByRole('table', { name: 'Goals' })).toBeVisible();
  await expect(boards.getByRole('table')).toHaveCount(1);
  expect(await noHorizontalOverflow(page)).toBe(true);
  await boards.getByRole('link').first().click();
  await expect(page).toHaveURL(/stat=goals/);
  await expect(page.getByRole('button', { name: /^Goals/ })).toHaveAttribute('aria-pressed', 'true');
});

test('Q03 choosing a statistic changes the chart, the counts, the game log and the link', async ({ page }) => {
  await page.goto(`player/?id=${A1}`);
  await expect(page.getByRole('img', { name: /form: disposals by game/i })).toBeVisible();
  await page.getByRole('button', { name: /^Tackles/ }).click();
  await expect(page.getByRole('img', { name: /form: tackles by game/i })).toBeVisible();
  await expect(page.getByTestId('how-often')).toContainText(/tackles in \d+ of \d+ games/);
  await expect(page.getByTestId('how-often')).toContainText('not a forecast');
  await expect(page.getByRole('table', { name: /game log/ }).locator('thead th').nth(2)).toHaveText('Tackles');
  await expect(page).toHaveURL(/stat=tackles/);
  await page.reload();
  await expect(page.getByRole('button', { name: /^Tackles/ })).toHaveAttribute('aria-pressed', 'true');
});

test('Q04 a player can be added on the Compare page', async ({ page }) => {
  await page.goto('compare/');
  for (const name of ['Demo Player A1', 'Demo Player B1']) {
    await page.getByRole('combobox', { name: /a player$/ }).fill(name);
    await page.getByRole('listbox', { name: 'Suggested players' }).getByRole('option', { name: new RegExp(name) }).click();
    await expect(page.getByRole('button', { name: `Remove ${name}` })).toBeVisible();
  }
  await expect(page).toHaveURL(new RegExp(`players=${A1}(,|%2C)${B1}`));
});

test('Q05 the better average is marked with a symbol and text, not only colour', async ({ page }) => {
  await page.goto(`compare/?players=${A1},${B1}`);
  const row = page.getByRole('table', { name: /2026 season comparison/i }).getByRole('row', { name: /^Disposals/ });
  await expect(row.locator('td').first()).toHaveText(/Best: /);
  await expect(row.locator('td').last()).not.toHaveText(/Best: /);
  await page.getByRole('button', { name: 'Career', exact: true }).click();
  await expect(page).toHaveURL(/scope=career/);
  await expect(page.getByRole('table', { name: /career comparison/i })).toBeVisible();
});

test('Q06 the scroll hint shows only when a table is wider than its box', async ({ page }) => {
  await page.goto(`player/?id=${A1}`);
  const hint = page.locator('#log-scroll-hint');
  await page.setViewportSize({ width: 1440, height: 900 });
  await expect(hint).toBeHidden();
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(hint).toBeVisible();
});

for (const [name, path] of [['home', ''], ['player', `player/?id=${A1}`], ['compare', `compare/?players=${A1},${B1}`], ['matches', 'matches/'], ['accuracy', 'accuracy/']] as const) {
  test(`Q07 ${name} shows no file names, checksums or code words, and fits a phone`, async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(path);
    await expect(page.locator('main table').first()).toBeAttached();
    const text = await page.locator('main').innerText();
    expect(text.match(/\b[a-z0-9]+(?:_[a-z0-9]+)+\b|\b[\w./-]+\.(?:csv|json)\b|sha256:\w+/g) ?? []).toEqual([]);
    expect(await noHorizontalOverflow(page)).toBe(true);
  });
}

test('Q03 on a phone the chosen statistic is visible in the game log without scrolling', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`player/?id=${A1}`);
  const region = page.getByRole('region', { name: /game log/ });
  const box = (await region.boundingBox())!;
  const chosen = (await region.getByRole('columnheader', { name: 'Disposals' }).boundingBox())!;
  expect(chosen.x + chosen.width).toBeLessThanOrEqual(box.x + box.width);
});

test('Q05 a player without season records still compares on career', async ({ page, problems }) => {
  await page.route(`**/players/${B1}.json`, async (route) => {
    const body = await (await route.fetch()).json();
    await route.fulfill({ json: { ...body, seasons: [] } });
  });
  await page.goto(`compare/?players=${A1},${B1}`);
  await expect(page.getByRole('table', { name: /career comparison/i })).toContainText('Demo Player B1');
  await expect(page.locator('main')).not.toContainText('Infinity');
  expectClean(problems);
});
