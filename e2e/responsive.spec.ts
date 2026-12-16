import { expect, test, type Locator, type Page } from '@playwright/test'
import { goToDone, goToReview, installMocks } from './fixtures'

const widths = [320, 375, 640, 768, 1024, 1440]

async function expectInsideViewport(page: Page, locator: Locator, label: string) {
  const box = await locator.boundingBox()
  const viewportWidth = page.viewportSize()?.width ?? 0
  expect(box, `${label} should be rendered`).not.toBeNull()
  expect(box!.x, `${label} starts inside the viewport at ${viewportWidth}px`).toBeGreaterThanOrEqual(0)
  expect(box!.x + box!.width, `${label} ends inside the viewport at ${viewportWidth}px`).toBeLessThanOrEqual(viewportWidth + 1)
}

async function expectNoHorizontalScroll(page: Page) {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - window.innerWidth,
  )
  expect(overflow, 'no horizontal page scroll').toBeLessThanOrEqual(1)
}

for (const width of widths) {
  test(`home layout fits ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 800 })
    await installMocks(page)
    await page.goto('/')
    await expectInsideViewport(page, page.getByRole('heading', { name: /Meet your audio co-pilot/i }), 'headline')
    await expectInsideViewport(page, page.getByText('Transcribe a file'), 'file control')
    await expectInsideViewport(page, page.getByRole('button', { name: /Record audio/ }), 'record control')
    await expectInsideViewport(page, page.getByRole('button', { name: /Start live transcription/ }), 'live control')
    await expectNoHorizontalScroll(page)
  })

  test(`review layout fits ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 800 })
    await goToReview(page)
    await expectInsideViewport(page, page.getByRole('heading', { name: 'Your File' }), 'review heading')
    await expectInsideViewport(page, page.locator('audio'), 'audio preview')
    await expectInsideViewport(page, page.getByRole('button', { name: /Transcribe/i }), 'transcribe button')
    await expectNoHorizontalScroll(page)
  })

  test(`transcript layout fits ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 800 })
    await goToDone(page)
    await expectInsideViewport(page, page.getByRole('heading', { name: /Done/i }), 'done heading')
    for (const name of ['Transcript', 'Ask', 'Voice']) {
      await expectInsideViewport(page, page.getByRole('tab', { name }), `${name} tab`)
    }
    await expectInsideViewport(page, page.getByRole('button', { name: 'SRT' }), 'SRT button')
    await expectInsideViewport(page, page.getByRole('button', { name: 'Copy' }), 'copy button')
    await expectNoHorizontalScroll(page)
  })

  test(`ask layout fits ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 800 })
    await goToDone(page)
    await page.getByRole('tab', { name: 'Ask' }).click()
    await expectInsideViewport(page, page.getByPlaceholder('Ask about your recording…'), 'question input')
    await expectInsideViewport(page, page.locator('form').getByRole('button'), 'send button')
    await expectNoHorizontalScroll(page)
  })
}
