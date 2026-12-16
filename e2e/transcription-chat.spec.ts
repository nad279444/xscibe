import { expect, test } from '@playwright/test'

const transcript = {
  text: 'Hello world from the test recording.',
  duration: 2,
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
  ],
}

test('file transcription, export, and transcript chat (mocked)', async ({ page, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write'])

  await page.route('**/api/transcribe/upload', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        uploadUrl: 'https://storage.mock/upload',
        objectName: 'audio-uploads/test/audio.webm',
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
      body: 'This recording says hello world from the test recording.',
    })
  })

  await page.goto('/')

  await page.locator('input[type="file"]').setInputFiles({
    name: 'sample.webm',
    mimeType: 'audio/webm',
    buffer: Buffer.from('fake-audio'),
  })

  await expect(page.getByRole('heading', { name: 'Your File' })).toBeVisible()
  await expect(page.getByText('sample.webm')).toBeVisible()

  await page.getByRole('button', { name: /Transcribe/i }).click()

  await expect(page.getByRole('heading', { name: /Done/i })).toBeVisible()
  await expect(page.getByText('Hello')).toBeVisible()
  await expect(page.getByText('recording.')).toBeVisible()

  const downloadPromise = page.waitForEvent('download')
  await page.getByRole('button', { name: 'SRT' }).click()
  const download = await downloadPromise
  expect(download.suggestedFilename()).toBe('xscribe-transcript.srt')

  await page.getByRole('button', { name: 'Copy' }).click()
  await expect(page.getByRole('button', { name: 'Copied ✓' })).toBeVisible()

  await page.getByRole('button', { name: 'Ask' }).click()
  await page.getByPlaceholder('Ask about your recording…').fill('What does it say?')
  await page.locator('form').getByRole('button').click()

  await expect(page.getByText('What does it say?')).toBeVisible()
  await expect(page.getByText('This recording says hello world from the test recording.')).toBeVisible()
})
