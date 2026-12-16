import AxeBuilder from '@axe-core/playwright'
import { expect, test, type Page } from '@playwright/test'
import { goToDone, goToReview, installMocks } from './fixtures'

async function expectNoViolations(page: Page, phase: string) {
  const results = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa'])
    .analyze()
  const summary = results.violations
    .map((violation) => `${violation.id}: ${violation.nodes.map((node) => node.target.join(' ')).join(', ')}`)
    .join('\n')
  expect(results.violations, `${phase} accessibility violations:\n${summary}`).toEqual([])
}

test('home has no WCAG A/AA violations', async ({ page }) => {
  await installMocks(page)
  await page.goto('/')
  await expectNoViolations(page, 'home')
})

test('file review has no WCAG A/AA violations', async ({ page }) => {
  await goToReview(page)
  await expectNoViolations(page, 'file review')
})

test('transcript view has no WCAG A/AA violations', async ({ page }) => {
  await goToDone(page)
  await expectNoViolations(page, 'transcript view')
})

test('ask tab has no WCAG A/AA violations', async ({ page }) => {
  await goToDone(page)
  await page.getByRole('tab', { name: 'Ask' }).click()
  await expectNoViolations(page, 'ask tab')
})

test('result tabs expose selection and support arrow keys', async ({ page }) => {
  await goToDone(page)
  const tabs = page.getByRole('tab')
  const transcriptTab = page.getByRole('tab', { name: 'Transcript' })
  const askTab = page.getByRole('tab', { name: 'Ask' })
  await expect(tabs).toHaveCount(3)
  await expect(transcriptTab).toHaveAttribute('aria-selected', 'true')
  await transcriptTab.focus()
  await page.keyboard.press('ArrowRight')
  await expect(askTab).toHaveAttribute('aria-selected', 'true')
  await expect(page.getByRole('tabpanel', { name: 'Ask' })).toBeVisible()
})
