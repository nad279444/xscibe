import { readFile } from 'node:fs/promises'
import { expect, test } from '@playwright/test'
import { goToDone, installMocks, openAskTab } from './fixtures'

test('chat controls expose accessible names', async ({ page }) => {
  await goToDone(page)
  await openAskTab(page)
  await expect(page.getByRole('textbox', { name: /Ask about your recording/i })).toBeVisible()
  await expect(page.getByRole('button', { name: /Send question/i })).toBeVisible()
})

test('word seek works from the keyboard', async ({ page }) => {
  await goToDone(page)
  const word = page.getByRole('button', { name: /Seek to word world/i })
  await expect(word).toBeVisible()
  await word.focus()
  await page.keyboard.press('Enter')
  await expect(page.getByRole('status')).toContainText('Seeking to')
})

test('invalid file error is announced', async ({ page }) => {
  await installMocks(page)
  await page.goto('/')
  await page.locator('input[type="file"]').setInputFiles({
    name: 'notes.txt',
    mimeType: 'text/plain',
    buffer: Buffer.from('not audio'),
  })
  await expect(page.locator('main').getByRole('alert')).toContainText('Unsupported audio type')
})

test('chat failure is announced', async ({ page }) => {
  await goToDone(page)
  await page.route('**/api/chat', async (route) => {
    await route.fulfill({
      status: 500,
      contentType: 'application/json',
      body: JSON.stringify({ error: 'Chat is unavailable' }),
    })
  })
  await openAskTab(page)
  await page.getByPlaceholder('Ask about your recording…').fill('What happened?')
  await page.locator('form').getByRole('button').click()
  await expect(page.locator('main').getByRole('alert')).toContainText('Chat is unavailable')
})

test('caption exports keep their format and content', async ({ page }) => {
  await goToDone(page)
  const cases = [
    ['SRT', 'xscribe-transcript.srt', '00:00:00,000 --> 00:00:02,000'],
    ['VTT', 'xscribe-transcript.vtt', 'WEBVTT'],
    ['JSON', 'xscribe-transcript.json', '"flagged": true'],
    ['TXT', 'xscribe-transcript.txt', 'This part was flagged.'],
  ] as const
  for (const [label, filename, marker] of cases) {
    const downloadPromise = page.waitForEvent('download')
    await page.getByRole('button', { name: label, exact: true }).click()
    const download = await downloadPromise
    expect(download.suggestedFilename()).toBe(filename)
    const path = await download.path()
    expect(path).not.toBeNull()
    expect(await readFile(path!, 'utf8')).toContain(marker)
  }
})

test('flagged segments can be hidden and restored', async ({ page }) => {
  await goToDone(page)
  const flaggedWord = page.getByText('flagged.', { exact: true })
  const toggle = page.getByRole('checkbox', { name: /Hide 1 flagged segment/i })
  await expect(flaggedWord).toBeVisible()
  await toggle.check()
  await expect(flaggedWord).toHaveCount(0)
  await toggle.uncheck()
  await expect(flaggedWord).toBeVisible()
})
