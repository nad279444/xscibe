# Accessibility Tests at the Playwright Boundary

We run axe-core scans and semantic/keyboard assertions in Playwright against the rendered app instead of adding jsdom/jest-axe component tests. The accessibility surface spans phase transitions and viewport widths that only exist in a real browser, and this keeps regression, accessibility and responsive coverage behind the single mocked E2E boundary from ADR 0001.

### Considered Options

- jest-axe with Testing Library in Vitest: faster and component-local, but Vitest is configured for a Node environment, would need a jsdom setup, and cannot verify layout or focus across phases.
