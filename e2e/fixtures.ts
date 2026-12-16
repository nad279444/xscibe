import { expect, type Page } from '@playwright/test'

export const transcript = {
  text: 'Hello world from the test recording. This part was flagged.',
  duration: 4,
  segments: [
    {
      id: 0,
      text: 'Hello world from the test recording.',
      start: 0,
      end: 2,
      words: [
        { text: 'Hello', start: 0, end: 0.4 },
        { text: 'world', start: 0.4, end: 0.8 },
        { text: 'from', start: 0.8, end: 1.1 },
        { text: 'the', start: 1.1, end: 1.3 },
        { text: 'test', start: 1.3, end: 1.6 },
        { text: 'recording.', start: 1.6, end: 2 },
      ],
      flagged: false,
      flagReasons: [],
      confidence: 1,
    },
    {
      id: 1,
      text: 'This part was flagged.',
      start: 2,
      end: 4,
      words: [
        { text: 'This', start: 2, end: 2.3 },
        { text: 'part', start: 2.3, end: 2.6 },
        { text: 'was', start: 2.6, end: 2.8 },
        { text: 'flagged.', start: 2.8, end: 4 },
      ],
      flagged: true,
      flagReasons: ['low-confidence'],
      confidence: 0.4,
    },
  ],
}

export async function installMocks(page: Page) {
  await page.route(
    /cdnjs\.cloudflare\.com|fonts\.googleapis\.com|fonts\.gstatic\.com/,
    (route) => route.abort(),
  )
  await page.route('**/api/transcribe/upload', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        uploadUrl: 'https://storage.mock/upload',
        objectName: 'audio-uploads/test/sample.webm',
      }),
    })
  })
  await page.route('https://storage.mock/upload', async (route) => {
    await route.fulfill({ status: 200, body: '' })
  })
  await page.route('**/api/transcribe', async (route) => {
    if (route.request().url().includes('/api/transcribe/upload')) {
      return route.fallback()
    }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ transcript }),
    })
  })
  await page.route('**/api/chat', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'text/plain; charset=utf-8',
      body: 'This recording says hello world.',
    })
  })
}

export async function uploadSampleFile(page: Page) {
  await page.locator('input[type="file"]').setInputFiles({
    name: 'sample.webm',
    mimeType: 'audio/webm',
    buffer: Buffer.from('fake-audio'),
  })
}

export async function goToReview(page: Page) {
  await installMocks(page)
  await page.goto('/')
  await uploadSampleFile(page)
  await expect(page.getByRole('heading', { name: 'Your File' })).toBeVisible()
}

export async function goToDone(page: Page) {
  await goToReview(page)
  await page.getByRole('button', { name: /Transcribe/i }).click()
  await expect(page.getByRole('heading', { name: /Done/i })).toBeVisible()
}

export async function openAskTab(page: Page) {
  await page.getByRole('tab', { name: 'Ask' }).click()
  await expect(page.getByText('Ask anything about this transcript')).toBeVisible()
}
