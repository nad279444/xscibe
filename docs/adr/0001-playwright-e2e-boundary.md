# Mocked Playwright E2E Boundary

For the Playwright test suite, we will run deterministic end-to-end tests against the local app with OpenAI/GCS calls mocked at the network boundary and browser media/voice APIs stubbed as needed. We chose this over real-credential E2E because the app's core flows depend on paid, non-deterministic external services and browser-media capabilities, making live tests flaky and costly to run locally.
