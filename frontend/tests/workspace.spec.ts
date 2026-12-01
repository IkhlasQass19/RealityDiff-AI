import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { expect, test } from '@playwright/test';

test('reviews the example, uploads captures and reuses their evidence from history', async ({
  page,
}) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto('/');
  await expect(page.getByText('API connected')).toBeVisible();
  const slider = page.getByRole('slider');
  await slider.focus();
  await slider.press('ArrowRight');
  await expect(slider).toHaveValue('51');
  for (const name of ['Masks', 'Pixel difference']) {
    const button = page.getByRole('button', { name, exact: true });
    await button.click();
    await expect(button).toHaveAttribute('aria-pressed', 'true');
  }
  await page.locator('.evidence-button').first().click();
  await expect(page.locator('.evidence-reason')).toBeVisible();
  await page.getByText('Pixel and alignment diagnostics').click();
  await expect(page.getByText('Raw pixels changed')).toBeVisible();
  await page.getByLabel('Question about this comparison').fill('What changed?');
  await page.getByRole('button', { name: 'Ask question', exact: true }).click();
  await expect(page.locator('.answer .evidence-ref')).toBeVisible();
  const sampleDownload = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Export report' }).click();
  const sampleReport = await sampleDownload;
  expect(await readFile((await sampleReport.path())!, 'utf8')).toContain(
    'data:image/'
  );

  await page.getByRole('button', { name: 'New comparison' }).click();
  await page
    .getByLabel('Environment', { exact: true })
    .fill('E2E inspection bay');
  const example = path.resolve('public/demo');
  await page
    .locator('[name=before]')
    .setInputFiles(path.join(example, 'capture_before.png'));
  await page
    .locator('[name=after]')
    .setInputFiles(path.join(example, 'capture_after.png'));
  await page.getByRole('button', { name: 'Run comparison' }).click();
  await expect(
    page.getByRole('heading', { name: 'E2E inspection bay' })
  ).toBeVisible({ timeout: 30000 });
  await page.getByLabel('Question about this comparison').fill('What changed?');
  await page.getByRole('button', { name: 'Ask question', exact: true }).click();
  await expect(page.locator('.answer .evidence-ref')).toBeVisible();
  const liveDownload = page.waitForEvent('download');
  await page.getByRole('link', { name: 'Export report' }).click();
  const report = await liveDownload;
  expect(await readFile((await report.path())!, 'utf8')).toContain(
    'data:image/png;base64,'
  );

  await page.getByRole('button', { name: 'New comparison' }).click();
  await page.getByRole('button', { name: 'Saved captures' }).click();
  await expect(page.locator('[name=before_id] option')).toHaveCount(2);
  const reused = page.waitForResponse(
    (r) => r.url().endsWith('/from-captures') && r.status() === 201
  );
  await page.getByRole('button', { name: 'Run comparison' }).click();
  await reused;
  await page.getByRole('button', { name: 'History', exact: true }).click();
  await page.getByPlaceholder('e.g. relocated equipment').fill('relocated');
  await page.getByRole('button', { name: 'Search', exact: true }).click();
  await expect(page.locator('.history-row')).toHaveCount(2);
  await page.getByRole('button', { name: 'Object timeline' }).click();
  await page.locator('.timeline-row').first().click();
  await expect(
    page.getByRole('heading', { name: 'E2E inspection bay' })
  ).toBeVisible();
  await page.setViewportSize({ width: 375, height: 812 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth
    )
  ).toBe(true);
  await page.getByRole('button', { name: 'New comparison' }).click();
  await page.keyboard.press('Escape');
  await expect(page.locator('dialog')).toHaveCount(0);
  expect(errors).toEqual([]);
});
